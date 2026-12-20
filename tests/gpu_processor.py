"""GPU integration test using a real tokenizer and synthetic V2 request slots."""

import argparse
import json
from types import SimpleNamespace as NS

import numpy as np
import torch

from vllm_language_guard.policy import EOL, IM_END, IM_START, USER
from vllm_language_guard.processor import LanguageGuard, WithScriptGuard


def run(folder, combined):
    implementation = WithScriptGuard if combined else LanguageGuard
    n, size = 8, 248_320
    dev = torch.device("cuda")
    history = torch.zeros((n, 100_100), dtype=torch.int32, device=dev)
    lengths = np.zeros(n, dtype=np.int32)
    states = NS(
        device=dev,
        max_num_reqs=n,
        vocab_size=size,
        all_token_ids=NS(gpu=history),
        prompt_len=NS(np=lengths, gpu=torch.zeros(n, dtype=torch.int32, device=dev)),
        total_len=NS(gpu=torch.zeros(n, dtype=torch.int32, device=dev)),
    )
    guard = implementation(NS(model_config=NS(model=folder, tokenizer=folder)), states)
    ranks = {v: k for k, v in guard.table.tokens.items()}

    def encode(text):
        # Split Russian into code points or bytes to exercise byte reassembly.
        result = []
        for c in text:
            data = c.encode()
            if data in ranks:
                result.append(ranks[data])
            else:
                result.extend(ranks[bytes([b])] for b in data)
        return result

    def admit(slot, text, mode="auto", after=(), long=False):
        prompt = [IM_START, USER, EOL, *encode(text), IM_END, *after]
        if long:
            prompt = [IM_START, USER, EOL] + [10] * 49000 + encode(text) + [10] * 49000 + [IM_END]
        lengths[slot] = len(prompt)
        history[slot, : len(prompt)] = torch.tensor(prompt, device=dev)
        params = NS(extra_args={"language_guard": mode})
        implementation.validate_params(params)
        guard.add_request(slot, params)

    def commit():
        states.prompt_len.gpu.copy_(torch.from_numpy(lengths))
        states.total_len.gpu.copy_(states.prompt_len.gpu)
        guard.apply_staged_writes()

    marked, other = (ranks[s.encode()] for s in ("字", "火"))
    tool = [IM_START, 13766, EOL, marked, IM_END]
    admit(0, "Сделай отчёт.")
    admit(1, "Переведи на японский")
    admit(2, "Верни имя файла", after=tool)
    admit(3, "Сделай отчёт", after=tool)
    admit(4, "OK", "ru")
    admit(5, "Краткое объяснение", "off")
    admit(6, "Hello")
    admit(7, "Ответь на русском", long=True)
    commit()
    expected = [1, 0, 2, 3, 1, 0, 0, 1]
    assert guard.host.tolist() == expected, guard.host.tolist()
    order = [3, 5, 0, 1, 2, 6, 7, 4]
    width = 4

    def vec(x):
        return torch.as_tensor(x, device=dev, dtype=torch.int32)

    rows = len(order) * width
    mapping = np.array(order, dtype=np.int32)
    ctx = NS(
        idx_mapping_np=mapping,
        expanded_idx_mapping=vec(mapping.repeat(width)),
        expanded_local_pos=vec(list(range(width)) * n),
        input_ids=vec([0, 248058, 10, 248059] * n),
    )
    logits = torch.zeros((rows, size + 4), device=dev)[:, :size]
    logits[:, other] = -torch.inf
    guard.apply(logits, ctx)
    for i, slot in enumerate(order):
        for j in range(width):
            row = i * width + j
            suppressed = expected[slot] == 1 or (slot == 3 and j in (0, 3))
            val = logits[row, marked].item()
            assert val <= -100 if suppressed else val == 0, (slot, j, val)
    assert torch.isneginf(logits[:, other]).all()
    assert (logits[:, ranks[b"1"]] == 0).all()
    if not combined:
        # Compare *every* logit including masked tokens, padding and unused slots.
        ref = torch.zeros_like(logits)
        for i, slot in enumerate(order):
            if expected[slot]:
                ref[i * width : (i + 1) * width, guard.ids.long()] = -100.0
            if slot == 2:
                allow = guard.groups[:size] == guard.groups[marked]
                ref[i * width : (i + 1) * width, allow] = 0
            if slot == 3:
                ref[i * width + 1 : i * width + 3, allow_mask(guard, size, marked)] = 0
        ref[:, other] = -torch.inf
        torch.testing.assert_close(logits, ref, rtol=0, atol=0)
    # Reuse a slot that had an exception for 字. The new input includes only 火.
    admit(2, "Верни имя файла", after=[IM_START, 13766, EOL, other, IM_END])
    admit(0, "Напиши сводку", "off")
    commit()
    logits.zero_()
    guard.apply(logits, ctx)
    assert (logits[order.index(0) * width] == 0).all()
    assert logits[order.index(2) * width, marked].item() <= -100
    assert logits[order.index(2) * width, other].item() == 0
    print(
        json.dumps(
            {
                "processor": implementation.__name__,
                "rows": rows,
                "vocab": size,
                "selected": guard.ids.numel(),
                "ok": True,
            }
        )
    )


def allow_mask(guard, size, token):
    return guard.groups[:size] == guard.groups[token]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tokenizer")
    p.add_argument("--with-script-guard", action="store_true")
    args = p.parse_args()
    with torch.inference_mode():
        run(args.tokenizer, args.with_script_guard)
