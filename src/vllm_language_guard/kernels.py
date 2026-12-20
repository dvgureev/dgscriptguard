"""CUDA kernels for per-row penalties and speculative tool boundaries."""

from vllm.triton_utils import tl, triton


@triton.jit
def _suppress(
    logits,
    stride,
    mapping,
    active,
    ids,
    groups,
    exempt,
    row_bytes,
    n,
    vocab,
    PER_ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(mapping + row)
    mode = tl.load(active + row) if PER_ROW else tl.load(active + slot)
    if mode != 0:
        i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        token = tl.load(ids + i, mask=i < n, other=0)
        hit = (i < n) & (token < vocab)
        if mode == 2:
            group = tl.load(groups + token, mask=hit, other=0)
            byte = tl.load(exempt + slot * row_bytes + (group >> 3), mask=hit, other=0).to(tl.int32)
            seen = (group != 0) & (((byte >> (group & 7)) & 1) != 0)
            hit = hit & (~seen)
        ptr = logits + row * stride + token
        value = tl.load(ptr, mask=hit, other=0.0)
        # Keep grammar masks (-inf) intact. A finite penalty also handles CJK-only grammars.
        tl.store(ptr, value - 100.0, mask=hit)


@triton.jit
def _argument(
    rows, mapping, local, inputs, active, history, stride, prompt, total, LOOK: tl.constexpr
):
    row = tl.program_id(0)
    slot = tl.load(mapping + row).to(tl.int64)
    mode = tl.load(active + slot)
    if mode == 3:
        # Draft rows may open or close a call before the next commit.
        # Row zero contains the last committed token, so skip it in the draft.
        n = tl.load(local + row)
        offset = tl.arange(0, LOOK)
        length = tl.load(total + slot)
        begin = tl.load(prompt + slot)
        pos = length - 1 + n - offset
        committed = tl.load(
            history + slot * stride + pos, mask=(offset >= n) & (pos >= begin), other=0
        )
        draft = tl.load(inputs + row - offset, mask=(offset < n) & (offset <= row), other=0)
        tokens = tl.where(offset < n, draft, committed)
        opened = tl.min(tl.where(tokens == 248058, offset, LOOK), axis=0)
        closed = tl.min(tl.where(tokens == 248059, offset, LOOK), axis=0)
        mode = tl.where(opened < closed, 2, 1)
        # A long tool argument may outlive this tile. Walk only committed
        # output, newest first. Never include a marker from the prompt,
        # discarded draft positions, or stale data in a recycled slot.
        cursor = length.to(tl.int64) - 1 + n - LOOK
        pending = (opened == LOOK) & (closed == LOOK)
        while pending & (cursor >= begin):
            back = tl.arange(0, 4096)
            idx = cursor - back
            old = tl.load(
                history + slot * stride + idx, mask=(idx >= begin) & (idx < length), other=0
            )
            start = tl.min(tl.where(old == 248058, back, 4096), axis=0)
            stop = tl.min(tl.where(old == 248059, back, 4096), axis=0)
            mode = tl.where(start < stop, 2, 1)
            pending = (start == 4096) & (stop == 4096)
            cursor -= 4096
    tl.store(rows + row, mode)


def arguments(ctx, req, active):
    import torch

    mapping = ctx.expanded_idx_mapping
    modes = torch.empty(mapping.numel(), device=active.device, dtype=active.dtype)
    history = req.all_token_ids.gpu
    _argument[(mapping.numel(),)](
        modes,
        mapping,
        ctx.expanded_local_pos,
        ctx.input_ids,
        active,
        history,
        history.stride(0),
        req.prompt_len.gpu,
        req.total_len.gpu,
        512,
    )
    return modes


def suppress_cjk(logits, mapping, active, ids, groups, exempt, per_row=False):
    block = 1024
    _suppress[(logits.shape[0], triton.cdiv(ids.numel(), block))](
        logits,
        logits.stride(0),
        mapping,
        active,
        ids,
        groups,
        exempt,
        exempt.stride(0),
        ids.numel(),
        logits.shape[1],
        per_row,
        block,
    )
