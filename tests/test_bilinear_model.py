import unittest

import torch

from ffn_model import (
    BILINEAR_VARIANTS, BILINEAR_WIDTH, BLOCKS, WIDTH, FeedForward,
    _redistribute_pairs, _shuffle_lengths, build_matched_models, preflight,
    sign_run_totals,
)


class BilinearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_initial_weights_and_counts_match_across_requested_subsets(self):
        models = build_matched_models(17, 22, variants=("bilinear_shuffled", "B", "A", *BILINEAR_VARIANTS[:2]))
        reference = models["bilinear"].state_dict()
        for variant in BILINEAR_VARIANTS:
            model = models[variant]
            standalone = build_matched_models(17, 22, variants=(variant,))[variant]
            for name, p in model.named_parameters():
                torch.testing.assert_close(p, reference[name], rtol=0, atol=0)
                torch.testing.assert_close(p, standalone.state_dict()[name], rtol=0, atol=0)
                if ".ffn." not in name:
                    torch.testing.assert_close(p, models["B"].state_dict()[name], rtol=0, atol=0)
                if variant != "bilinear":
                    self.assertNotEqual(p.data_ptr(), reference[name].data_ptr())
            branch = model.blocks[0].ffn
            self.assertEqual(tuple(branch.fc1.weight.shape), (BILINEAR_WIDTH, WIDTH))
            self.assertEqual(tuple(branch.value_projection.weight.shape), (BILINEAR_WIDTH, WIDTH))
            self.assertEqual(tuple(branch.fc2.weight.shape), (WIDTH, BILINEAR_WIDTH))
            self.assertEqual(model.ffn_weight_count(), BLOCKS * 18432)
            self.assertEqual(sum(p.numel() for p in model.parameters()),
                             sum(p.numel() for p in models["B"].parameters()))

    def test_pair_sum_signed_exchange_gradient_and_zero_sentinel(self):
        h = torch.tensor([[[4., 1., -4., 1., 9., -2.]]], requires_grad=True)
        lengths = torch.tensor([[[1, 4, 1, 4, 0, 2]]], dtype=torch.int8)
        result = _redistribute_pairs(h, lengths)
        expected = h.new_tensor([[[3.25, 1.75, -3.25, 0.25, 8.75, -1.75]]])
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(result.unflatten(-1, (-1, 2)).sum(-1),
                                   h.unflatten(-1, (-1, 2)).sum(-1))
        result[..., ::2].sum().backward()
        torch.testing.assert_close(h.grad, h.new_tensor([[[13/16, 0, 13/16, 0, 1, 1/8]]]))

    def test_tokenwise_shuffle_and_rng_isolation(self):
        # Distinct token offsets expose accidental reordering between tokens; unique
        # labels reveal the whole permutation, even when true L would have repeats.
        labels = torch.arange(2 * 5 * BILINEAR_WIDTH).reshape(2, 5, BILINEAR_WIDTH)
        generator = torch.Generator().manual_seed(314)
        global_state = torch.get_rng_state().clone()
        shuffled = _shuffle_lengths(labels, generator)
        again = _shuffle_lengths(labels, generator)
        torch.testing.assert_close(shuffled.sort(dim=-1).values, labels)
        permutations = shuffled - labels[..., :1]
        self.assertEqual(len(torch.unique(permutations.reshape(-1, BILINEAR_WIDTH), dim=0)), 10)
        self.assertFalse(torch.equal(shuffled, again))
        torch.testing.assert_close(shuffled, _shuffle_lengths(labels, generator.manual_seed(314)))
        torch.testing.assert_close(torch.get_rng_state(), global_state)

    def test_true_grouped_gate_and_only_labels_shuffled(self):
        gen = torch.Generator().manual_seed(213)
        x = torch.randn(2, 5, WIDTH, generator=gen)
        baseline = FeedForward("bilinear")
        gate, lengths = sign_run_totals(x, baseline.fc1.weight)
        hidden = gate * baseline.value_projection(x)
        torch.testing.assert_close(baseline(x), baseline.fc2(hidden), rtol=0, atol=0)
        for variant in BILINEAR_VARIANTS[1:]:
            branch = FeedForward(variant)
            branch.load_state_dict(baseline.state_dict())
            assigned = lengths
            if variant == "bilinear_shuffled":
                assigned = _shuffle_lengths(lengths, gen.manual_seed(70))
            rate = (4 - assigned.float()) / 16 * assigned.ne(0)
            expected = hidden * (1 - rate)
            expected[..., ::2] += hidden[..., 1::2] * rate[..., 1::2]
            expected[..., 1::2] += hidden[..., ::2] * rate[..., ::2]
            torch.testing.assert_close(branch(x, shuffle_generator=gen.manual_seed(70)), branch.fc2(expected))

    def test_shuffled_preflight_and_standalone_default(self):
        inputs = torch.tensor([[2, 5, 3, 0], [2, 4, 0, 0]])
        targets = torch.tensor([[5, 3, 3, 0], [4, 3, 0, 0]])
        result = preflight(6, (inputs, targets), variants=BILINEAR_VARIANTS)
        self.assertEqual(result["fixed_examples_by_model"], dict.fromkeys(BILINEAR_VARIANTS, 2))
        self.assertEqual(set(result["models"]), set(BILINEAR_VARIANTS))
        model = build_matched_models(6, 11, variants=("bilinear_shuffled",))["bilinear_shuffled"]
        global_state = torch.get_rng_state().clone()
        with torch.no_grad():
            fresh = model(inputs)
            stream = torch.Generator().manual_seed(0)
            torch.testing.assert_close(fresh, model(inputs, shuffle_generator=stream), rtol=0, atol=0)
            self.assertFalse(torch.equal(fresh, model(inputs, shuffle_generator=stream)))
            torch.testing.assert_close(fresh, model(inputs), rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), global_state)


if __name__ == "__main__":
    unittest.main()
