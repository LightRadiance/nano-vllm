import torch
import triton
import triton.language as tl


@torch.inference_mode()
def pack_lm_head(weight):
    vocab, _ = weight.shape
    packed = torch.empty(weight.shape, device=weight.device, dtype=torch.int8)
    scales = torch.empty(vocab, device=weight.device, dtype=torch.float32)
    for start in range(0, vocab, 4096):
        end = min(start + 4096, vocab)
        rows = weight[start:end].float()
        amax = rows.abs().amax(dim=1)
        scale = torch.where(amax == 0, 1.0, amax / 127.0)
        packed[start:end] = (rows / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        scales[start:end] = scale
    return packed, scales


@triton.jit
def lm_head_w8a16_kernel(
    X, W, S, Y, BATCH,
    VOCAB: tl.constexpr, HIDDEN: tl.constexpr,
    BLOCK_BATCH: tl.constexpr, BLOCK_VOCAB: tl.constexpr, BLOCK_HIDDEN: tl.constexpr,
):
    batch = tl.program_id(1) * BLOCK_BATCH + tl.arange(0, BLOCK_BATCH)
    token = tl.program_id(0) * BLOCK_VOCAB + tl.arange(0, BLOCK_VOCAB)
    accumulator = tl.full((BLOCK_BATCH, BLOCK_VOCAB), 0, tl.float32)
    for block in range(tl.cdiv(HIDDEN, BLOCK_HIDDEN)):
        k = block * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
        x = tl.load(
            X + batch[:, None] * HIDDEN + k[None, :],
            (batch[:, None] < BATCH) & (k[None, :] < HIDDEN),
            other=0,
        )
        weight = tl.load(
            W + token[:, None] * HIDDEN + k[None, :],
            (token[:, None] < VOCAB) & (k[None, :] < HIDDEN),
            other=0,
        )
        accumulator = tl.dot(x, tl.trans(weight.to(tl.bfloat16)), accumulator)
    scale = tl.load(S + token, token < VOCAB, other=0)
    tl.store(
        Y + batch[:, None] * VOCAB + token[None, :],
        accumulator * scale[None, :],
        (batch[:, None] < BATCH) & (token[None, :] < VOCAB),
    )


def w8a16_lm_head(x, packed, scales, *, block_rows=64, num_warps=4):
    vocab, hidden = packed.shape
    batch = x.size(0)
    logits = torch.empty((batch, vocab), device=x.device, dtype=x.dtype)
    if batch == 0:
        return logits

    # Pad small tiles to the minimum dimensions required by the Tensor Core dot.
    block_batch = min(64, max(16, triton.next_power_of_2(batch)))
    block_vocab, block_hidden = max(16, block_rows), 64
    grid = (triton.cdiv(vocab, block_vocab), triton.cdiv(batch, block_batch))
    lm_head_w8a16_kernel[grid](
        x.contiguous(), packed, scales, logits, batch, vocab, hidden,
        block_batch, block_vocab, block_hidden, num_warps=num_warps,
    )
    return logits
