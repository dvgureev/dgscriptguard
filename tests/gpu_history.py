"""Confirm CJK exemptions only while a generated tool call is open.

Each replay changes both the history and its committed length. No client data.
"""

import json
from types import SimpleNamespace as NS

import torch

from vllm_language_guard.kernels import arguments

OPEN = 248058
CLOSE = 248059


def run():
    dev = "cuda"
    typ = torch.int32
    limit = 1048576
    width = 6
    count = 9

    def vec(x):
        return torch.tensor(x, device=dev, dtype=typ)

    history = torch.full((count, limit), OPEN, device=dev, dtype=typ)
    order = [3, 8, 2, 7, 5, 0, 6, 1, 4]
    active = vec([0, 1, 2] + [3] * 6)
    mask = vec([i for i in order for _ in range(width)])
    prompt = vec([37] * count)
    total = prompt.clone()
    req = NS(all_token_ids=NS(gpu=history), prompt_len=NS(gpu=prompt), total_len=NS(gpu=total))
    local = vec(list(range(width)) * count)
    tokens = vec([0] * (width * count))
    ctx = NS(expanded_idx_mapping=mask, expanded_local_pos=local, input_ids=tokens)

    def apply():
        return arguments(ctx, req, active)

    apply()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = apply()
    for n in (
        0,
        1,
        506,
        507,
        508,
        510,
        511,
        512,
        513,
        514,
        1023,
        1024,
        1025,
        2049,
        4096,
        8193,
        65538,
        100007,
        limit - 64,
        11,
    ):
        history.fill_(OPEN)
        total.copy_(prompt + n)
        history[:, 37 : 37 + n].fill_(18)
        # Both an uncommitted opening marker and all stale tokens in the
        # prefix are OPEN. Neither can grant an exemption.
        base = {3: (), 4: (OPEN,), 5: (CLOSE,), 6: (OPEN, CLOSE), 7: (CLOSE, OPEN), 8: (OPEN,)}
        for slot, marks in base.items():
            for i, tok in enumerate(marks[:n]):
                history[slot, 37 + i] = tok
        if n > 1:
            history[8, 36 + n] = CLOSE
        proposed = {s: [18, 18, 18, 18, 18] for s in order}
        proposed[3] = [OPEN, 18, CLOSE, 18, OPEN]
        proposed[5] = [18, OPEN, 18, CLOSE, 18]
        proposed[7] = [18, 18, 18, CLOSE, 18]
        proposed[8] = [OPEN, CLOSE, 18, 18, 18]
        tokens.copy_(vec([x for s in order for x in [18, *proposed[s]]]))
        ref = []
        for s in order:
            opened = bool(n and s in (4, 8) or n == 1 and s == 6 or n >= 2 and s == 7)
            if s == 8 and n > 1:
                opened = False
            for j in range(width):
                if j:
                    tok = proposed[s][j - 1]
                    if tok in (OPEN, CLOSE):
                        opened = tok == OPEN
                ref.append(s if s < 3 else 2 if opened else 1)
        graph.replay()
        got = output.tolist()
        assert got == apply().tolist()
        missed = sum(a == 1 and b == 2 for a, b in zip(got, ref, strict=True))
        leak = sum(a == 2 and b == 1 for a, b in zip(got, ref, strict=True))
        diff = sum(a != b for a, b in zip(got, ref, strict=True))
        print(
            json.dumps(
                dict(
                    case="open_call",
                    committed=n,
                    rows=len(ref),
                    missed=missed,
                    leak=leak,
                    diff=diff,
                    ok=not diff,
                )
            ),
            flush=True,
        )
        assert not leak and diff == missed
        assert not diff


if __name__ == "__main__":
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        run()
