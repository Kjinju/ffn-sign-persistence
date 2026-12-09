"""Decoder models and pre-training checks for the fixed-width FFN experiment."""

import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 96
HEADS = 4
BLOCKS = 4
CONTEXT = 128
GROUP_WIDTH = 24
PAD = 0
VARIANTS = ("A", "B", "C")
FOLLOWUP_VARIANTS = ("depth", "negative")
BILINEAR_VARIANTS = ("bilinear", "bilinear_transfer", "bilinear_shuffled")
BILINEAR_WIDTH = 64
TRANSFER_RATE = 0.25
SCALE_LABELS = ("1/4", "1/2", "3/4", "1", "zero")


def _grouped_partial_sums(x, weight):
    partials = []
    for start in range(0, WIDTH, GROUP_WIDTH):
        stop = start + GROUP_WIDTH
        contribution = F.linear(x[..., start:stop], weight[:, start:stop])
        partials.append(contribution if not partials else partials[-1] + contribution)
    return partials


@torch.no_grad()
def _suffix_length(partials):
    total = partials[-1]
    final_sign = total.sign()
    still_matching = total.ne(0)
    length = still_matching.to(torch.int8)
    for partial in reversed(partials[:-1]):
        still_matching = still_matching & partial.sign().eq(final_sign)
        length = length + still_matching
    return length


def sign_run_totals(x, weight):
    """Return the final grouped sum and its same-sign suffix length (0 at zero)."""
    partials = _grouped_partial_sums(x, weight)
    return partials[-1], _suffix_length(partials)


def _shuffle_lengths(length, generator):
    """Independently permute the 64 raw run labels within each token."""
    if generator is None:
        generator = torch.Generator(device=length.device).manual_seed(0)
    keys = torch.randint(2**62, length.shape, device=length.device, generator=generator)
    return length.gather(-1, keys.argsort(dim=-1, stable=True))


def _redistribute_pairs(hidden, length):
    # A zero-length label is the exact-zero sentinel: it sends nothing, including
    # when shuffled onto a nonzero product. The largest rate is 3/16 (L=1).
    rate = torch.where(length == 0, 0.0, TRANSFER_RATE * (1.0 - length.to(hidden.dtype) / 4))
    outgoing = hidden * rate
    incoming = outgoing.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
    return hidden - outgoing + incoming


@torch.no_grad()
def _depth_multiplier(partials, run_fraction):
    """Use the deepest opposing prefix. At an exactly zero total, use zero slope."""
    total = partials[-1]
    opposite = -total.sign()
    depth = torch.zeros_like(total)
    for prefix in partials[:-1]:
        depth = torch.maximum(depth, opposite * prefix)
    magnitude = total.abs()
    # Cap the numerator before dividing so very small nonzero totals are safe.
    denominator = torch.where(total == 0, 1.0, magnitude)
    relative_depth = torch.minimum(depth, magnitude) / denominator
    return torch.where(total == 0, 0.0, 1.0 - (1.0 - run_fraction) * relative_depth)


class FeedForward(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in (*VARIANTS, *FOLLOWUP_VARIANTS, *BILINEAR_VARIANTS):
            raise ValueError(f"Unknown FFN variant: {variant}")
        self.variant = variant
        hidden = 4 * WIDTH if variant == "A" else WIDTH
        if variant in BILINEAR_VARIANTS:
            hidden = BILINEAR_WIDTH
        self.fc1 = nn.Linear(WIDTH, hidden, bias=False)
        if variant in BILINEAR_VARIANTS:
            self.value_projection = nn.Linear(WIDTH, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, WIDTH, bias=False)

    def forward(self, x, counts=None, valid_mask=None, *, shuffle_generator=None):
        if self.variant in ("A", "B"):
            return self.fc2(F.gelu(self.fc1(x)))

        partials = _grouped_partial_sums(x, self.fc1.weight)
        total = partials[-1]
        if self.variant in BILINEAR_VARIANTS:
            hidden = total * self.value_projection(x)
            if self.variant != "bilinear":
                length = _suffix_length(partials)
                if self.variant == "bilinear_shuffled":
                    length = _shuffle_lengths(length, shuffle_generator)
                hidden = _redistribute_pairs(hidden, length)
            return self.fc2(hidden)

        length = _suffix_length(partials)
        run_fraction = length.to(total.dtype) * 0.25
        if self.variant == "depth":
            hidden = total * _depth_multiplier(partials, run_fraction)
        elif self.variant == "negative":
            # The identity branch includes zero and therefore has unit slope there.
            hidden = torch.where(total >= 0, total, total * run_fraction)
        else:
            hidden = total * run_fraction
            if counts is not None:
                # -1 excludes padding even from the final-sum-zero category.
                observed = length.masked_fill(~valid_mask.unsqueeze(-1), -1)
                counts.add_(torch.stack([observed.eq(n).sum() for n in (1, 2, 3, 4, 0)]))
        return self.fc2(hidden)


class CausalAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.output = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, x, allowed):
        batch_size, steps, _ = x.shape
        qkv = self.qkv(x).reshape(batch_size, steps, 3, HEADS, WIDTH // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0)
        context = context.transpose(1, 2).reshape(batch_size, steps, WIDTH)
        return self.output(context)


class DecoderBlock(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.attn_norm = nn.LayerNorm(WIDTH, eps=1e-5)
        self.attention = CausalAttention()
        self.ffn_norm = nn.LayerNorm(WIDTH, eps=1e-5)
        self.ffn = FeedForward(variant)

    def forward(self, x, allowed, counts, valid_mask, shuffle_generator=None):
        u = x + self.attention(self.attn_norm(x), allowed)
        return u + self.ffn(self.ffn_norm(u), counts, valid_mask, shuffle_generator=shuffle_generator)


class DecoderLM(nn.Module):
    def __init__(self, variant, vocab_size):
        super().__init__()
        if vocab_size < 4:
            raise ValueError("Vocabulary must contain PAD, UNK, BOS and EOS.")
        self.variant = variant
        self.token_embedding = nn.Embedding(vocab_size, WIDTH)
        self.position_embedding = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.ModuleList(DecoderBlock(variant) for _ in range(BLOCKS))
        self.final_norm = nn.LayerNorm(WIDTH, eps=1e-5)
        self.register_buffer("positions", torch.arange(CONTEXT), persistent=False)
        self.register_buffer("causal", torch.ones(CONTEXT, CONTEXT, dtype=torch.bool).tril(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, *, scale_counts=None, valid_mask=None, shuffle_generator=None):
        """Accumulate optional C counts or use a device-local generator for shuffled runs.

        A standalone shuffled-model call without a generator starts a fresh seed-0
        stream, shared across layers. Pass a generator to advance across batches.
        """
        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= CONTEXT:
            raise ValueError(f"Expected [batch, length] with length 1 through {CONTEXT}.")
        if scale_counts is not None:
            if self.variant != "C" or scale_counts.shape != (BLOCKS, 5) or scale_counts.dtype != torch.int64:
                raise ValueError("C scale_counts must be an int64 tensor of shape [4, 5].")
            if valid_mask is None or valid_mask.shape != input_ids.shape or valid_mask.dtype != torch.bool:
                raise ValueError("Pass a boolean valid-target mask matching input_ids with scale_counts.")
        steps = input_ids.size(1)
        allowed = self.causal[:steps, :steps] & input_ids.ne(PAD)[:, None, None, :]
        x = self.token_embedding(input_ids) + self.position_embedding(self.positions[:steps])
        if self.variant == "bilinear_shuffled" and shuffle_generator is None:
            shuffle_generator = torch.Generator(device=input_ids.device).manual_seed(0)
        for index, block in enumerate(self.blocks):
            counts = None if scale_counts is None else scale_counts[index]
            x = block(x, allowed, counts, valid_mask, shuffle_generator)
        return F.linear(self.final_norm(x), self.token_embedding.weight)

    def ffn_weight_count(self):
        return sum(p.numel() for block in self.blocks for p in block.ffn.parameters())


def build_matched_models(vocab_size, seed, *, variants=VARIANTS):
    """Match shared weights to B and all three bilinear FFNs to one seeded reference."""
    variants = tuple(variants)
    supported = VARIANTS + FOLLOWUP_VARIANTS + BILINEAR_VARIANTS
    if not variants or len(set(variants)) != len(variants) or not set(variants) <= set(supported):
        raise ValueError(f"Expected distinct, supported variants; received {variants!r}.")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        b = DecoderLM("B", vocab_size)
        b_state = b.state_dict()
        models = {"B": b}
        if "A" in variants:
            # A must consume the RNG stream directly after B, as in the original protocol.
            a = DecoderLM("A", vocab_size)
            shared = {k: b_state[k] for k, v in a.state_dict().items() if v.shape == b_state[k].shape}
            a.load_state_dict(shared, strict=False)
            models["A"] = a
        if any(v in BILINEAR_VARIANTS for v in variants):
            # Keep this reference independent of which legacy variants were requested.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                bilinear = DecoderLM("bilinear", vocab_size)
            bilinear.load_state_dict({k: v for k, v in b_state.items() if ".ffn." not in k}, strict=False)
            models["bilinear"] = bilinear
        for variant in variants:
            if variant not in models:
                model = DecoderLM(variant, vocab_size)
                reference = models["bilinear"].state_dict() if variant in BILINEAR_VARIANTS else b_state
                model.load_state_dict(reference)
                models[variant] = model
    return {variant: models[variant] for variant in variants}


@torch.no_grad()
def _example_branch(variant, device):
    with torch.random.fork_rng(devices=[]):
        branch = FeedForward(variant).to(device)
    branch.fc1.weight.zero_()
    branch.fc1.weight[:, ::GROUP_WIDTH] = 1
    branch.fc2.weight.copy_(torch.eye(WIDTH, device=device))
    return branch


@torch.no_grad()
def _check_fixed_examples(device):
    rows = [(5, 4, -6, 1), (4, -6, 5, 1), (-4, 6, -5, -1),
            (1, -1, 2, 1), (1, 1, 1, -5), (2, -1, 2, -3)]
    x = torch.zeros(len(rows), WIDTH, device=device)
    x[:, ::GROUP_WIDTH] = x.new_tensor(rows)
    branch = _example_branch("C", device)
    _, lengths = sign_run_totals(x, branch.fc1.weight)
    expected_lengths = lengths.new_tensor([4, 2, 2, 2, 1, 0])[:, None].expand_as(lengths)
    expected_values = x.new_tensor([4, 2, -2, 1.5, -0.5, 0])[:, None].expand_as(x)
    torch.testing.assert_close(lengths, expected_lengths)
    torch.testing.assert_close(branch(x), expected_values, rtol=0, atol=0)
    return len(rows)


def _check_followup_examples(variant, device):
    # Shallow and deep reversals can end with identical z and L.
    prefixes = torch.tensor([[1, 2, 3, 4], [1, -0.1, 3, 4], [1, -4, 3, 4], [-8, -0.25, 3, 4],
                             [8, 0.25, -3, -4], [1, 0, 2, 3], [1, -2, 1, 0]],
                            dtype=torch.float32, device=device)
    slopes = {"depth": [1.0, 3.95 / 4, 0.5, 0.5, 0.5, 1.0, 0.0],
              "negative": [1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0]}
    expected_slope = prefixes.new_tensor(slopes[variant])
    x = torch.zeros(len(prefixes), WIDTH, device=device)
    x[:, ::GROUP_WIDTH] = torch.diff(prefixes, dim=1, prepend=torch.zeros_like(prefixes[:, :1]))
    x.requires_grad_()
    result = _example_branch(variant, device)(x)
    expected_output = (prefixes[:, -1] * expected_slope)[:, None].expand_as(result)
    torch.testing.assert_close(result, expected_output, rtol=0, atol=1e-6)
    (dx,) = torch.autograd.grad(result[:, 0].sum(), x)
    torch.testing.assert_close(dx[:, ::GROUP_WIDTH], expected_slope[:, None].expand(-1, 4), rtol=0, atol=1e-6)
    return len(prefixes)


@torch.no_grad()
def _check_bilinear_examples(variant, device):
    # The first pair has gate totals (4, 1), run lengths (1, 4), and
    # products (4, 1) or (-4, -1) according to the separate value input.
    with torch.random.fork_rng(devices=[]):
        branch = FeedForward(variant).to(device)
    x = torch.zeros(2, WIDTH, device=device)
    x[:, ::GROUP_WIDTH] = 1
    x[:, 1] = x.new_tensor([1, -1])
    branch.fc1.weight.zero_()
    branch.fc1.weight[0, ::GROUP_WIDTH] = x.new_tensor([-1, -1, -1, 7])
    branch.fc1.weight[1, 0] = 1
    branch.value_projection.weight.zero_()
    branch.value_projection.weight[:2, 1] = 1
    branch.fc2.weight.copy_(torch.eye(WIDTH, BILINEAR_WIDTH, device=device))

    expected = torch.zeros_like(x)
    expected[:, :2] = x.new_tensor([[4, 1], [-4, -1]])
    generator = torch.Generator(device=device).manual_seed(19)
    if variant == "bilinear_transfer":
        expected[:, :2] = x.new_tensor([[3.25, 1.75], [-3.25, -1.75]])
    elif variant == "bilinear_shuffled":
        labels = torch.zeros(2, BILINEAR_WIDTH, dtype=torch.int8, device=device)
        labels[:, :2] = labels.new_tensor([1, 4])
        placed = _shuffle_lengths(labels, generator)
        torch.testing.assert_close(placed.sort(dim=-1).values, labels.sort(dim=-1).values)
        # Only label 1 moves anything in this fixture. Both 4 and 0 send nothing.
        sent = expected[:, :2] * (placed[:, :2] == 1) * (3 / 16)
        expected[:, :2] += sent.flip(-1) - sent
        generator.manual_seed(19)
    torch.testing.assert_close(branch(x, shuffle_generator=generator), expected, rtol=0, atol=0)
    return len(x)


def preflight(vocab_size, batch, device="cpu", seed=11, *, variants=VARIANTS):
    """Check the arithmetic, causality and backward pass on throwaway matched models."""
    inputs, targets = (tensor.to(device) for tensor in batch)
    if not targets.ne(PAD).any():
        raise ValueError("The training batch needs at least one non-PAD target.")
    models = build_matched_models(vocab_size, seed, variants=variants)
    example_counts = {}
    if "C" in models:
        example_counts["C"] = _check_fixed_examples(device)
    for variant in FOLLOWUP_VARIANTS:
        if variant in models:
            example_counts[variant] = _check_followup_examples(variant, device)
    for variant in BILINEAR_VARIANTS:
        if variant in models:
            example_counts[variant] = _check_bilinear_examples(variant, device)
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn((2, 7, WIDTH), generator=generator).to(device)
    with torch.no_grad():
        for name, model in models.items():
            ffn = model.blocks[0].ffn.to(device)
            if name in BILINEAR_VARIANTS:
                reference = models.get("bilinear", model)
            else:
                reference = models.get("B", model) if name != "A" else model
            reference_ffn = reference.blocks[0].ffn.to(device)
            total, _ = sign_run_totals(features, ffn.fc1.weight)
            full_projection = reference_ffn.fc1(features)
            torch.testing.assert_close(total, full_projection, rtol=1e-5, atol=1e-6)
            if name in BILINEAR_VARIANTS:
                total = total * ffn.value_projection(features)
                full_projection = full_projection * reference_ffn.value_projection(features)
            torch.testing.assert_close(ffn.fc2(total), reference_ffn.fc2(full_projection), rtol=1e-5, atol=1e-6)

    before = (1 + torch.arange(8, device=device) % (vocab_size - 1)).unsqueeze(0)
    after = before.clone()
    after[:, 4:] = 1 + after[:, 4:] % (vocab_size - 1)
    checks = {}
    for variant, model in models.items():
        model = model.to(device)
        with torch.no_grad():
            for block in model.blocks:
                if block.ffn(features).shape != features.shape:
                    raise AssertionError(f"{variant} FFN must preserve feature shape.")
            # Standalone calls replay the same four-layer shuffle stream for both probes.
            torch.testing.assert_close(model(before)[:, :4], model(after)[:, :4], rtol=0, atol=1e-6)
        logits = model(inputs)
        if logits.shape != (*inputs.shape, vocab_size):
            raise AssertionError(f"Unexpected {variant} output shape: {logits.shape}")
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1), ignore_index=PAD)
        if not loss.isfinite():
            raise FloatingPointError(f"Nonfinite {variant} preflight loss.")
        loss.backward()
        gradients = [p.grad for p in model.parameters()]
        if any(g is None for g in gradients) or not torch.stack([g.isfinite().all() for g in gradients]).all():
            raise FloatingPointError(f"Missing or nonfinite {variant} preflight gradient.")
        checks[variant] = {"loss": loss.item(), "logits_shape": list(logits.shape),
                           "ffn_weights": model.ffn_weight_count()}
        del logits, loss, gradients
        model.zero_grad(set_to_none=True)
    return {"fixed_examples": sum(example_counts.values()), "fixed_examples_by_model": example_counts,
            "linear_control_passed": True, "causality_passed": True, "models": checks}
