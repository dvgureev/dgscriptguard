# Reproduce the checks

Run from the root of the source tree. All prompts are synthetic. The test tools operate on strings in memory and never execute model-generated code. API tests send those prompts to the server you select. The client stores no prompts, answer text, tool arguments, keys, or network addresses in a result file. It records counts, status flags, elapsed times, and response fingerprints.

## Offline tests

```bash
python -m pip install .
python -m unittest discover -s tests -v
```

The CPU suite checks Russian instructions, translations, literal groups, damaged text, short acknowledgements, slot reuse, long history selection, token validation, the streaming client and the simulated agent. CI runs in CPU environments. Inference and GPU checks require the matching runtime and are kept separate.

## GPU tests without loading model weights

Install the wheel in a compatible vLLM environment, select an idle GPU and set `MODEL_DIR` to the tokenizer directory.

```bash
python tests/gpu_history.py
python tests/gpu_processor.py "$MODEL_DIR"
```

The history test compares immediate execution with CUDA Graph replay and a CPU reference. It changes committed lengths through 1,048,512 tokens, then reuses the slots with much shorter histories. The processor test checks a padded logits stride, shuffled rows, grammar masks, prompt exceptions, a tool opening and closing inside one draft, and a slot reused after an exemption. For the standalone class it compares every score to a reference.

To test the optional companion, put its trusted modules on the Python path first.

```bash
PYTHONPATH="$MODEL_DIR/extras/script_guard${PYTHONPATH:+:$PYTHONPATH}" \
python tests/gpu_processor.py "$MODEL_DIR" --with-script-guard
```

## Live checks

Use an idle server directly, one active sequence at a time. Stop unrelated traffic before measuring. A proxy can buffer streaming responses or remove extension fields. The scripts use `/tokenize` for the active vocabulary and `/v1/chat/completions` for streaming. They require a model alias that the server actually advertises.

```bash
python -m benchmarks.run smoke --model qwen4
python -m benchmarks.run language --model qwen4 --output language.jsonl
python -m benchmarks.run mixed --model qwen4 --output mixed.jsonl
python -m benchmarks.run natural --model qwen4 --output natural.jsonl
python -m benchmarks.run brief --model qwen4 --output brief.jsonl
python -m benchmarks.run extended --model qwen4 --output extended.jsonl
python -m benchmarks.run rates --model qwen4 --output rates.jsonl
python -m benchmarks.run agent --model qwen4 --output agent.jsonl
python -m benchmarks.run variants --model qwen4 --output variants.jsonl
```

The default server origin is `http://127.0.0.1:8000`. Use `--base-url` with a server origin, omitting `/v1`. Non-loopback servers must use HTTPS. The optional key is read from `VLLM_API_KEY`. The client rejects redirects and ignores proxy environment variables. Result files must be new. A partial file after an error is incomplete.

For a short run, use `--sizes 60` on `mixed`, `natural`, `brief`, `extended`, `rates`, `agent` or `variants`. The full suites require a context window large enough for 100,000 input tokens plus output, tools, and subsequent turns. Leave at least 110,000 tokens of capacity, or 120,000 for `extended`. The 99K section of `language` runs if 100 is among the selected sizes. `--sizes 60` skips that section and leaves the 46 short probes.

| Suite | Full run | What counts |
|---|---:|---|
| `smoke` | 7 requests | Four deliberate token pressures with request overrides plus three ordinary replies. Failure returns a nonzero exit code. |
| `language` | 58 requests | 36 deliberate token pressures, six exact literals or translations, four repairs and 12 tool follow-ups at about 99K. |
| `mixed` | 96 requests | Eight synthetic tool reports × four seeds × three input lengths. No logit bias. Check the required number, Russian letters, normal stop, CJK, replacement characters and unexpected tool calls. |
| `natural` | 48 requests | Eight Russian prompts × three lengths × two reasoning settings. Normal stop enabled, maximum 4,096 generated tokens. |
| `extended` | 8 requests | Reuse every Russian topic once under server defaults. The input length cycles through 60K, 80K and 100K in topic order. Allow 16,384 generated tokens. |
| `brief` | 18 requests | Six short Russian reports × three lengths. Default reasoning, normal stopping, 8,192-token budget. Look for an expected number and at least 30 Cyrillic letters. |
| `rates` | 144 timed + 6 primers | 24 topics × three lengths × two settings. Force 512 tokens with EOS ignored only in timed rows. |
| `agent` | 144 tasks | Four seed groups × three input lengths × 12 projects. Each task allows up to five model calls. |
| `variants` | 72 tasks | The same 12 projects × three lengths × two explicit reasoning settings. Temperature 0, up to 1,024 tokens per step. |

### Diagnose the request switch

```bash
python -m benchmarks.diagnose --model qwen4
# Only when running dgscriptguard with ScriptGuard
python -m benchmarks.diagnose --model qwen4 --combined
```

The strict `smoke` suite exits with a failure if **any** of its seven probes fails, including an exact reply with extra punctuation. The diagnostic command repeats the four biased probes, then separately compares the three ordinary examples with `auto` and `off`. Add `--combined` to include `stock`. Runs 0, 1 and 2 expect `Принято`, `東京.csv` and `水` respectively.

The diagnostic exit code checks the four switches. Inspect `exact`, `contains_target` and `same_as_auto` for every ordinary example. The comparison uses visible text after stripping boundary whitespace. If the expected translation is present but an extra word appears in every mode, record the strict miss. This evidence can distinguish a formatting mismatch from suppression. Other model settings and sampling can also change the text.

### Interpreting the JSON

- **Token pressure** adds a bias of +60 to the token for `字`. The model should be able to emit it for an explicit request and suppress it in Russian prose. A successful permit test contains CJK by design. These probes test the switch, so exclude them from estimates of spontaneous mixing.
- **Natural** uses the Russian subset of the throughput prompts. A passing response stops normally, contains at least 30 Cyrillic letters and has no CJK, replacement characters or tool calls. `cjk_steps` counts affected visible answers, `reasoning_cjk_steps` counts affected reasoning, and `cjk_stopped` restricts the visible count to answers that stopped naturally. Semantic accuracy is outside this check.
- **Extended** explores whether the long-form answer stops with a larger generation budget. Each topic is assigned to one length in advance. Use `--mode auto` and compare against `--mode stock` within the combined processor or `--mode off` within the standalone processor. Keep these exploratory runs separate from the 4,096-token runs.
- **Brief** supplements long-form generation where reasoning can consume the whole output budget. A positive check requires the expected number, at least 30 Cyrillic letters, normal stop, no unexpected tool call, no CJK and no replacement character. The scorer does not establish that the answer is logically correct or follows the requested sentence count.
- **Throughput** counts 511 output intervals per timed row and divides the total by the sum of stream duration minus time to first content, reasoning or tool fragment. The parser can combine tokens in a single event. This is a client-side throughput estimate. The separately reported primer includes token preparation on the server. It uses a fresh cache namespace for each size and mode.
- **Agent** reads a test, reads its implementation via a hidden path, changes one operator with exact indentation, requests a test run and returns the verification code. The simulated test succeeds only if the expected change is present. Timing is the sum of streaming request durations for a task including the first prompt and any failed attempts. It excludes external tool execution. An early failure can make a task look faster, so report success and duration together.
- **Variants** changes the reasoning setting of the task, using `off` and `high`. The independent `--mode` flag controls the language guard. To compare in one process, repeat `variants` with `--mode stock` for the combined class or `--mode off` for the standalone class. Give each run a distinct output file. The main agent suite uses server defaults, four seed groups and a 3,072-token limit per step. Do not pool the scores.
- Each digest covers content, reasoning, ordered tool names and arguments, finish reason, and token count. Different packet boundaries and transient tool-call IDs do not affect it. A matching digest means those fields matched on that sample. Divergent digests can be valid when sampling changes.

## Compare configurations

For a baseline using the checkpoint processor, launch once with its original `script_guard:ScriptGuard`, then separately with `dgscriptguard.processor:WithScriptGuard`. Preserve model files, prompt template, sampling defaults, device placement, context limit, cache and MTP configuration. Measure dgscriptguard alone in a third launch to check independence from the companion. Avoid selecting runs or seeds by their answers.

When running dgscriptguard with ScriptGuard, `--mode stock` bypasses only the additional penalty without a restart. `--mode off` disables both layers. These are useful functional controls. Only separate launches measure all startup and registration differences. The smoke suite explicitly selects modes itself.

Use the same script revision and settings on both sides. Retain the full JSONL for local comparison. Generated output is sensitive to precision, template changes, sampling and batching. For a stronger latency comparison, repeat several times in alternating order and keep the hardware idle between runs.

### Alternate the guard on one server

Use the following for the extra set of 72 tasks. The paired client runs 12 blocks of 12 tasks, taking about twice as long as `variants`. It alternates which request mode goes first across six pairs of blocks. Each block gets a separate cache namespace. The two files retain the same order within each mode. Choose the command for the loaded processor.

```bash
# dgscriptguard + ScriptGuard
python -m benchmarks.paired --model qwen4 --control stock --output-dir combined
# dgscriptguard alone
python -m benchmarks.paired --model qwen4 --control off --output-dir standalone
```

An independent check of long output under server defaults uses `extended`. With the combined class, run the stock control first, then auto. With the standalone class, run auto first, then off. Use one fresh JSONL file for each invocation.

### Look for CJK inside Russian text

On a server running **dgscriptguard alone**, use the following optional paired check. It makes 16 requests. The client alternates `off` and `auto` on the same eight Russian prompts at 60K. The messages contain no CJK, and the requests include no artificial token bias. Each mode has a separate cache namespace. The file contains counts and offsets only.

```bash
python -m benchmarks.boundaries --model qwen4 --output local-boundaries.json
```

Groups of consecutive CJK characters count as one run. A run directly between two Russian letters also counts as touching Cyrillic. A shared prefix is measured in visible Unicode code points. A change at that boundary is an observation about the two outputs. It cannot identify the probabilities of individual tokens. Equal seeds do not guarantee identical outputs when the guard is toggled.

### Inspect a paired run

```bash
python -m benchmarks.compare before.jsonl after.jsonl
```

Pass two files from the same suite. The comparator checks row counts, order, task identifiers, seeds where present and the initial prompt lengths. It reports lost and gained checks, identical response fingerprints and any extra steps on either side. Use the same code revision, template and settings for both files. The file format deliberately omits the prompt itself, so equal lengths alone cannot prove identical inputs. The aggregate for `rates` includes both settings under separate keys. A negative change in time and a positive change in tokens per second indicate faster execution.
