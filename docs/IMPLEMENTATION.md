# How the guard works

## The decision is per request

Qwen4 uses a byte-level vocabulary. An unwanted character may arrive as a whole token or as several incomplete UTF-8 fragments. During initialization, [vocabulary.py](../src/dgscriptguard/vocabulary.py) parses the local rank file, validates the chat markers, then selects token IDs using [policy.py](../src/dgscriptguard/policy.py). No model weights or tokenizer Python code are needed for this step.

The current validation set contains 248,044 base ranks, 66,312 selected IDs and 64,632 literal groups. The latter merge complete tokens that differ only by case or boundary whitespace. Incomplete byte fragments have separate, byte-exact keys. Group 0 is reserved for unselected IDs. A packed presence mask therefore needs 64,633 bits, rounded up to 8,080 bytes per request slot.

1. At admission the adapter resets the recycled slot. Once vLLM flushes the prompt, it copies the committed prompt IDs for an automatic request to the CPU. The output tail is excluded.
2. It locates the last user turn. A neutral acknowledgement such as `Продолжай` can inherit a previous instruction. The search covers at most eight user turns. A new task supersedes the earlier one.
3. For messages longer than 8,192 tokens, it decodes the first and last 4,096 tokens plus up to six 513-token windows around language hints. The scan for hints still examines the full middle of the message. Matching a language name in a configuration key differs from asking for a translation.
4. Requests for exact quotations, paths or names can retain groups already present in the prompt. When a Russian instruction follows tool output containing CJK, a separate path can limit these exemptions to generated tool calls. The classifier distinguishes instructions from tool data. The literal bitmap itself covers all committed prompt tokens.
5. The GPU changes selected logits before sampling. The effective mode is read by slot or, with speculative decoding, by row. One row can represent a draft position with its own call boundary.

| Decision | Effect |
|---|---|
| Other content | Leave the CJK scores alone |
| Explicit CJK request | Allow multilingual output and switch off the optional companion for this request |
| Russian prose | Subtract 100 from each selected score |
| Literal preservation | Apply the same penalty except to groups present in the prompt |
| Tool-sensitive | Allow matching groups inside open tool calls, apply the full penalty outside |

## What changes on the GPU

The [V2 interface](https://docs.vllm.ai/en/stable/api/vllm/v1/worker/gpu/sample/logits_processor/interface/) supplies a mapping from each row of logits to its persistent request slot. [kernels.py](../src/dgscriptguard/kernels.py) reads that mapping and applies the penalty in-place to selected columns. It accepts a padded row stride with contiguous columns. No per-step dense mask of shape batch × vocabulary is built.

A score of −∞ from a grammar remains −∞. A finite penalty keeps it possible to choose a token if the grammar requires it. This is a soft preference. A sufficiently large bias or stronger downstream constraint can override it.

For tool-sensitive rows, a Triton kernel examines at most 512 recent positions first, including uncommitted draft inputs for that row. If neither opening nor closing marker appears there, it scans older committed output in tiles of 4,096. Prompt markers, stale tokens from the previous request and draft tokens from future rows are excluded. The scan can cost more on unusually long outputs.

## Two integrations

`LanguageGuard` imports the V2 interface and uses its own tables. It does not import the optional checkpoint processor. `WithScriptGuard` composes with the separately provided `script_guard.ScriptGuard`. It forwards the companion's request options via `extra_args`, calls its staged writes, then applies its logits operation before the CJK-specific one. Do not register both processors separately, which would apply the companion twice. The stock companion can also affect Latin and other scripts.

The standalone mode is useful for isolating the CJK penalty. The combined mode is the closer A/B comparison when the starting point already uses ScriptGuard. Neither path requires a custom model runner, edits to vLLM source files, fine-tuning, or a separate HTTP service.

## Boundaries

- The rank fingerprint and expected special tokens are specific to the tested Qwen4 tokenizer. Different chat templates and tokenizers require validation. A matching fingerprint alone cannot establish that the model uses the expected prompt layout.
- The heuristic can mistake names for language requests or miss brief instructions buried in long documents. Cyrillic text in other languages may trigger it. Quoted fragments and partial UTF-8 tokens can produce both missed and unwanted matches.
- The token list includes selected Han, kana, Hangul, Bopomofo and UTF-8 fragment ranges. It does not cover every Unicode character or every possible segmentation. A token containing both scripts is affected as a whole.
- The processor cannot judge factual correctness. Generated code, tool arguments, reasoning and prose share the same sampling path. Review exact literals and translations and use `off` when fidelity to multilingual text matters.
- No response text is post-processed. The adapter does not log prompts or outputs. Model serving software can have its own logging policy.
