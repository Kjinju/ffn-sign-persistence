import unittest

import torch

from ffn_model import (
    BLOCKS, FOLLOWUP_VARIANTS, GROUP_WIDTH, WIDTH, CausalAttention, DecoderLM, FeedForward,
    build_matched_models, preflight, sign_run_totals,
)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_paired_initialization_and_parameter_counts(self):
        models = build_matched_models(11, 22)
        repeat = build_matched_models(11, 22)
        another = build_matched_models(11, 33)
        for variant, model in models.items():
            self.assertEqual(model.ffn_weight_count(), (73728 if variant == "A" else 18432) * BLOCKS)
            for name, value in model.named_parameters():
                torch.testing.assert_close(repeat[variant].state_dict()[name], value, rtol=0, atol=0)
                if variant == "A" and ".ffn." in name:
                    continue
                b_value = dict(models["B"].named_parameters())[name]
                torch.testing.assert_close(b_value, value, rtol=0, atol=0)
                if variant != "B":
                    self.assertNotEqual(value.data_ptr(), b_value.data_ptr())
        self.assertFalse(torch.equal(another["B"].token_embedding.weight, models["B"].token_embedding.weight))
        total = {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}
        self.assertEqual(total["B"], total["C"])
        self.assertEqual(total["A"] - total["C"], 221184)

    def test_suffix_lengths_zero_gradients_and_category_order(self):
        rows = [[5, 4, -6, 1], [4, -6, 5, 1], [-4, 6, -5, -1], [1, -1, 2, 1],
                [1, 1, 1, -5], [2, -1, 2, -3], [-1, 2, 0, 1]]
        x = torch.zeros(1, len(rows), WIDTH)
        x[0, :, ::GROUP_WIDTH] = torch.tensor(rows, dtype=x.dtype)
        x.requires_grad_()
        ffn = FeedForward("C")
        with torch.no_grad():
            ffn.fc1.weight.zero_()
            ffn.fc1.weight[:, ::GROUP_WIDTH] = 1
            ffn.fc2.weight.copy_(torch.eye(WIDTH))
        counts = torch.zeros(5, dtype=torch.long)
        # Exclude the third example from the histogram, but still check its gradient.
        valid = torch.tensor([[True, True, False, True, True, True, True]])
        result = ffn(x, counts, valid)
        expected = torch.tensor([4., 2., -2., 1.5, -0.5, 0., 1.5])
        torch.testing.assert_close(result[0], expected[:, None].expand_as(result[0]), rtol=0, atol=0)
        torch.testing.assert_close(counts, WIDTH * torch.tensor([1, 2, 1, 1, 1]))
        result[..., 0].sum().backward()
        lengths = torch.tensor([4, 2, 2, 2, 1, 0, 3])
        torch.testing.assert_close(x.grad[0, :, ::GROUP_WIDTH], (lengths[:, None] / 4).expand(-1, 4))
        expected_dw = (x.detach()[0] * (lengths[:, None] / 4)).sum(0)
        torch.testing.assert_close(ffn.fc1.weight.grad[0], expected_dw)
        self.assertEqual(ffn.fc1.weight.grad[1:].count_nonzero().item(), 0)

    def test_grouping_uses_corresponding_input_columns(self):
        generator = torch.Generator().manual_seed(53)
        x = torch.randn(2, 5, WIDTH, generator=generator)
        w = torch.randn(WIDTH, WIDTH, generator=generator)
        total, length = sign_run_totals(x, w)
        # Deliberately form the contributions via elementwise products, independently
        # of the four matrix multiplications used in the implementation.
        products = x.unsqueeze(-2) * w
        contributions = products.unflatten(-1, (4, GROUP_WIDTH)).sum(-1)
        partials = contributions.cumsum(-1)
        suffix = partials.sign().eq(partials[..., -1:].sign()).flip(-1)
        expected = suffix.to(torch.int8).cumprod(dim=-1).sum(-1) * partials[..., -1].ne(0)
        torch.testing.assert_close(total, partials[..., -1], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(length.long(), expected)

    def test_padding_is_excluded_as_an_attention_key(self):
        attention = CausalAttention()
        features = torch.randn(1, 5, WIDTH)
        changed = features.clone()
        changed[:, 1] += 100
        allowed = torch.ones(5, 5, dtype=torch.bool).tril()
        allowed[:, 1] = False
        with torch.no_grad():
            actual = attention(features, allowed)
            perturbed = attention(changed, allowed)
        torch.testing.assert_close(actual[:, 2:], perturbed[:, 2:], atol=1e-6, rtol=0)

    def test_each_layer_counts_only_valid_coordinates(self):
        model = DecoderLM("C", 9)
        inputs = torch.tensor([[2, 8, 7, 0], [2, 8, 0, 0]])
        valid = inputs.ne(0)
        counts = torch.zeros(BLOCKS, 5, dtype=torch.long)
        with torch.no_grad():
            for block in model.blocks:
                block.ffn.fc1.weight.zero_()
            model(inputs, scale_counts=counts, valid_mask=valid)
        self.assertEqual(counts[:, :4].count_nonzero().item(), 0)
        torch.testing.assert_close(counts[:, 4], torch.full((BLOCKS,), 5 * WIDTH))

    def test_followup_models_share_b_initialization_independent_of_request_order(self):
        legacy = build_matched_models(13, 33)
        self.assertEqual(tuple(legacy), ("A", "B", "C"))
        only_followups = build_matched_models(13, 33, variants=FOLLOWUP_VARIANTS)
        self.assertEqual(tuple(only_followups), ("depth", "negative"))
        mixed = build_matched_models(13, 33, variants=("negative", "C", "A", "depth"))
        for variant, model in mixed.items():
            reference = legacy["B" if variant in FOLLOWUP_VARIANTS else variant]
            for name, param in model.named_parameters():
                torch.testing.assert_close(param, reference.state_dict()[name], rtol=0, atol=0)
                if variant in FOLLOWUP_VARIANTS:
                    other = only_followups[variant].state_dict()[name]
                    self.assertNotEqual(param.data_ptr(), other.data_ptr())
                    torch.testing.assert_close(param, other, rtol=0, atol=0)
            self.assertEqual(model.ffn_weight_count(), reference.ffn_weight_count())

    def test_followup_depth_detach_and_negative_zero_branch(self):
        # Opposing prefixes of magnitude 2 vs 0.5 with the same L=2, z=-4.
        contributions = [[2, -1.5, -1.5, -3], [0.5, 0, -1.5, -3],
                         [2, -2, 0, 0], [-1, -1, -1, 7], [1, 1, 1, -7]]
        expected_slopes = {
            "depth": [0.75, 0.9375, 0, 0.4375, 0.4375],
            "negative": [0.5, 0.5, 1, 1, 0.25],
        }
        for variant in FOLLOWUP_VARIANTS:
            with self.subTest(variant=variant):
                x = torch.zeros(len(contributions), WIDTH)
                x[:, ::GROUP_WIDTH] = x.new_tensor(contributions)
                x.requires_grad_()
                ffn = FeedForward(variant)
                with torch.no_grad():
                    ffn.fc1.weight.zero_()
                    ffn.fc1.weight[:, ::GROUP_WIDTH] = 1
                    ffn.fc2.weight.copy_(torch.eye(WIDTH))
                actual = ffn(x)
                slope = x.new_tensor(expected_slopes[variant])
                z = x.new_tensor([-4, -4, 0, 4, -4])
                torch.testing.assert_close(actual, (z * slope)[:, None].expand_as(actual), rtol=0, atol=0)
                actual[:, 0].sum().backward()
                torch.testing.assert_close(x.grad[:, ::GROUP_WIDTH], slope[:, None].expand(-1, 4), rtol=0, atol=0)
                torch.testing.assert_close(ffn.fc1.weight.grad[0], (x.detach() * slope[:, None]).sum(0))

    def test_preflight_checks_outputs_causality_and_gradients(self):
        inputs = torch.tensor([[2, 6, 4, 0], [2, 7, 0, 0]])
        targets = torch.tensor([[6, 4, 3, 0], [7, 3, 0, 0]])
        result = preflight(8, (inputs, targets))
        self.assertTrue(result["causality_passed"])
        self.assertTrue(result["linear_control_passed"])
        self.assertEqual(result["fixed_examples"], 6)
        for variant in ("A", "B", "C"):
            self.assertEqual(result["models"][variant]["logits_shape"], [2, 4, 8])
        followups = preflight(8, (inputs, targets), variants=FOLLOWUP_VARIANTS)
        self.assertEqual(followups["fixed_examples_by_model"], {"depth": 7, "negative": 7})
        self.assertEqual(tuple(followups["models"]), FOLLOWUP_VARIANTS)


if __name__ == "__main__":
    unittest.main()
