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
def lm_head_int8_kernel(
    X, W, S, Y, V: tl.constexpr, K: tl.constexpr,
    BLOCK_ROWS: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, BLOCK_K)
    x = tl.load(X + col, mask=col < K, other=0).to(tl.float32)
    w = tl.load(
        W + row[:, None] * K + col[None, :],
        mask=(row[:, None] < V) & (col[None, :] < K),
        other=0,
    ).to(tl.float32)
    scale = tl.load(S + row, mask=row < V, other=0)
    logits = tl.sum(w * x[None, :], axis=1) * scale
    tl.store(Y + row, logits, mask=row < V)


def int8_lm_head(x, packed, scales, *, block_rows=8, num_warps=4):
    vocab, width = packed.shape
    logits = torch.empty((1, vocab), device=x.device, dtype=x.dtype)
    lm_head_int8_kernel[(triton.cdiv(vocab, block_rows),)](
        x, packed, scales, logits, vocab, width,
        block_rows, triton.next_power_of_2(width), num_warps=num_warps,
    )
    return logits
