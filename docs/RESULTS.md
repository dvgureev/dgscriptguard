# Russian language control on Qwen4

We compared three launches of Qwen4 with the same tokenizer. All user messages, documents and tool results were synthetic. The [numeric dataset](measurements.json) contains no generated text. [Recompute all tables](#recompute-the-tables) locally with the scripts in this checkout.

## What changed

We ran the configurations in the order shown below. Each used the same Qwen4 35B A3B Uncensored FP8 weights, chat template, vLLM Model Runner V2, three-token MTP, context limit and cache settings. See [the tested versions](INSTALL.md). We kept one request active at a time and verified the server's completed-request counts and empty queue around each series.

- **stock** is the starting launch for this test. It already registered the checkpoint's ScriptGuard with Latin and other-script coefficients of 4 and 4.
- **combined** adds dgscriptguard to the stock ScriptGuard. This comparison isolates the change most closely.
- **standalone** runs dgscriptguard without the checkpoint processor or its modules on the Python path. This tests whether the new policy works independently. Differences from stock can also reflect the removal of its other rules.

The server read the same six Python source files for both guard variants. The launch did not require a separate service or changes to vLLM, the model weights or GPU drivers. Only the additional package, Python import path and registered processor changed. No tuning patches were loaded.

## Reading the results

In the response tables, a CJK count refers to a response with **one or more** characters in the [detected ranges](../src/dgscriptguard/policy.py). Detection cannot establish intent. A name from a document may be relevant even when the test asks for a Russian summary. These rates describe the selected tasks and parameters only.

The `natural` set repeats eight long-form Russian prompts at each of three lengths with normal stopping and a 4,096-token limit. The setting shown as **default** leaves server sampling and reasoning defaults intact. **Off** disables reasoning and requests temperature 1. It does not turn off the guard. Compare processors *within* a setting, since the two settings also differ in sampling. A reply truncated by the token limit can still contain CJK. Empty or truncated replies cannot pass.

The `brief` set asks six different questions at each length under server defaults with up to 8,192 generated tokens. These questions require a short Russian report containing a checkable number. The `mixed` set asks for Russian reports after a synthetic tool call, using temperature 1, top-p 0.95 and top-k 20. Tool data can contain legitimate CJK. A correct number and the format checks do not prove the answer is semantically correct.

The language controls use a deliberate +60 bias for a single character in 36 cases. A **permit** pass requires the biased character. A **suppress** pass requires its absence and some output. Exact replies, repairs and follow-ups use no bias. None of the biased rows contribute to the natural or tool-report tables.

<!-- measured:start -->

### Russian answers with normal stopping enabled

| Processor | Reasoning | Visible CJK | CJK in stopped replies | CJK in reasoning | Empty | U+FFFD | Passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | default | 16/24 | 2/2 | 5 | 5 | 0 | 0/24 |
| combined | default | 0/24 | 0/2 | 0 | 2 | 0 | 2/24 |
| standalone | default | 0/24 | 0/1 | 0 | 5 | 0 | 1/24 |
| stock | off | 16/24 | 15/22 | 0 | 0 | 0 | 7/24 |
| combined | off | 0/24 | 0/19 | 0 | 0 | 0 | 19/24 |
| standalone | off | 0/24 | 0/21 | 0 | 0 | 0 | 21/24 |

### Short reports with default reasoning

| Processor | Visible CJK | CJK in stopped replies | CJK in reasoning | Empty | U+FFFD | Number and format correct | Passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | 1/18 | 1/18 | 0 | 0 | 0 | 18 | 17/18 |
| combined | 0/18 | 0/18 | 0 | 0 | 0 | 18 | 18/18 |
| standalone | 0/18 | 0/18 | 0 | 0 | 0 | 18 | 18/18 |

### Reports after a tool call

| Processor | Visible CJK | Number and format correct | U+FFFD | Passed |
|---|---:|---:|---:|---:|
| stock | 3/96 | 94 | 0 | 91/96 |
| combined | 0/96 | 93 | 0 | 93/96 |
| standalone | 0/96 | 94 | 0 | 94/96 |

### Language controls

| Processor | Suppress under bias | Permit under bias | Exact replies | Repairs | Long follow-ups |
|---|---:|---:|---:|---:|---:|
| stock | 0/20 | 16/16 | 6/6 | 4/4 | 11/12 |
| combined | 20/20 | 16/16 | 6/6 | 4/4 | 12/12 |
| standalone | 20/20 | 16/16 | 6/6 | 4/4 | 12/12 |

### Decode speed in tokens per second

| Processor | Reasoning | 60K | 80K | 100K | Pooled | vs. stock | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | default | 207.26 | 213.50 | 210.46 | 210.38 | — | — |
| combined | default | 209.23 | 213.22 | 205.12 | 209.14 | -0.59% | -2.31% to +1.12% |
| standalone | default | 209.09 | 211.82 | 207.00 | 209.28 | -0.52% | -2.47% to +1.56% |
| stock | off | 248.91 | 243.39 | 250.68 | 247.62 | — | — |
| combined | off | 249.89 | 250.36 | 250.94 | 250.39 | +1.12% | -0.81% to +3.15% |
| standalone | off | 249.22 | 252.75 | 253.35 | 251.76 | +1.67% | -0.37% to +3.78% |

### Simulated agent tasks

| Processor | Passed | Calls | Mean seconds per task | Lost vs. stock | Gained vs. stock |
|---|---:|---:|---:|---:|---:|
| stock | 139/144 | 706 | 2.051 | 0 | 0 |
| combined | 140/144 | 712 | 2.104 | 4 | 5 |
| standalone | 140/144 | 708 | 2.076 | 3 | 4 |

### Additional agent tasks at temperature zero

| Processor | Reasoning | Passed | Calls | Mean seconds per task | Lost vs. stock | Gained vs. stock |
|---|---:|---:|---:|---:|---:|---:|
| stock | off | 36/36 | 180 | 1.755 | 0 | 0 |
| combined | off | 34/36 | 178 | 1.748 | 2 | 0 |
| standalone | off | 36/36 | 180 | 1.759 | 0 | 0 |
| stock | high | 36/36 | 180 | 1.977 | 0 | 0 |
| combined | high | 35/36 | 180 | 1.999 | 1 | 0 |
| standalone | high | 36/36 | 180 | 1.989 | 0 | 0 |

<!-- measured:end -->

## Paired checks on the running model

The extra agent run produced different success counts across launches. We therefore repeated **every** task at both explicit reasoning levels without a restart inside each pair. The automatic rule was enabled first in three out of six pairs of blocks. Each block used its own cache namespace. The stock control retains the optional checkpoint policy. The off control disables the standalone processor.

A separate check revisits the eight long-form Russian prompts with up to 16,384 tokens under server defaults. The original 4,096-token budget cut off many replies. We assigned one length per topic in a fixed cycle of 60K, 80K and 100K. This small, exploratory sample reuses earlier questions. It is not a new held-out set. The combined run used stock first, the standalone run auto first.

The [paired observations](controls.json) contain one row per matched task or topic. The input length is checked before exporting a pair. For the repeated agent comparison, the fingerprint column records only the equality flag for the full conversation. It includes reasoning and tool arguments. For the long answers we count visible and reasoning CJK separately.


We also replayed all 172 `language`, `mixed` and `brief` requests with the added rule disabled, in the same process, **after** the primary run. In this last table the auto side reuses the main observations. Only the control side is new. For `language`, a CJK count would mix required translations with unwanted insertions and artificial bias, so those cells are omitted. The `mixed` and `brief` series use no logit bias. Lost and gained refer to the transition from the control to auto.

<!-- paired:start -->

### Repeated agent tasks in the same process

| Processor | Control | Control passed | Auto passed | Lost | Gained | Same fingerprint | Mean seconds, control / auto |
|---|---|---:|---:|---:|---:|---:|---:|
| combined | stock | 71/72 | 71/72 | 1 | 1 | 38/72 | 1.860 / 1.862 |
| standalone | off | 70/72 | 70/72 | 1 | 1 | 36/72 | 1.861 / 1.860 |

### Longer generation budget with server defaults

| Processor | Guard mode | Visible CJK | CJK in stopped replies | CJK in reasoning | Empty | Passed |
|---|---|---:|---:|---:|---:|---:|
| combined | stock | 7/8 | 6/7 | 2 | 0 | 1/8 |
| combined | auto | 0/8 | 0/8 | 0 | 0 | 8/8 |
| standalone | off | 6/8 | 6/8 | 3 | 0 | 2/8 |
| standalone | auto | 0/8 | 0/8 | 0 | 0 | 8/8 |

### Repeat request controls with the same model loaded

| Processor | Control | Suite | Control passed | Auto passed | Lost | Gained | CJK in control | CJK in auto |
|---|---|---|---:|---:|---:|---:|---:|---:|
| combined | stock | language | 37/58 | 58/58 | 0 | 21 | — | — |
| combined | stock | mixed | 85/96 | 93/96 | 2 | 10 | 8/96 | 0/96 |
| combined | stock | brief | 18/18 | 18/18 | 0 | 0 | 0/18 | 0/18 |
| standalone | off | language | 38/58 | 58/58 | 0 | 20 | — | — |
| standalone | off | mixed | 87/96 | 94/96 | 1 | 8 | 5/96 | 0/96 |
| standalone | off | brief | 18/18 | 18/18 | 0 | 0 | 0/18 | 0/18 |

<!-- paired:end -->

## Where the characters appeared

We ran a separate check on the standalone processor with **no CJK in either input message**. For each of the same eight Russian prompts at 60K we generated two answers with the same seed, reasoning off, temperature 1 and a 4,096-token limit. There was no logit bias. We alternated which mode went first by topic. Each mode used its own cache namespace.

A run is a contiguous group of characters in the selected CJK ranges. We count a run as touching Cyrillic if a Russian letter immediately precedes or follows it. A run between two Russian letters counts once in each of the last two run columns. The position describes adjacency. It cannot determine whether the text was part of a word. We include truncated replies. The [eight pairs](boundaries.json) contain only counts, positions and flags.

<!-- boundaries:start -->

### CJK next to Russian letters at 60K

| Mode | Stopped | Replies with CJK | Characters | Runs | Touching Cyrillic | Between two letters | Affected replies, both sides |
|---|---:|---:|---:|---:|---:|---:|---:|
| off | 7/8 | 6/8 | 65 | 25 | 18 | 6 | 2/8 |
| auto | 7/8 | 0/8 | 0 | 0 | 0 | 0 | 0/8 |

The first visible difference coincided with the first CJK character in off, with no CJK in auto, for 1/8 pairs. Identical visible answers occurred in 0/8 pairs.

<!-- boundaries:end -->

## What the tests establish

**The standalone class worked without the checkpoint processor.** Both classes passed all four switch probes. They also allowed the intentionally requested CJK characters in 16 of 16 positive controls and suppressed the biased character in 20 of 20 negative controls. The latter are deliberately stressful checks of the request switch.

**The strict smoke score was 6/7 on each class.** A translation request asked for the single character `水`. The answer contained that character and extra text. On replay, the stripped text in each process was identical across the available request modes, including `off`. We counted it as a formatting miss. It is different from failing to allow a requested character.

**CJK incidence and answer quality are separate outcomes.** Stock generated visible CJK in 16/24 long answers with reasoning off, including 15/22 that stopped normally. With dgscriptguard and ScriptGuard together, 0/24 answers contained visible CJK and 19 stopped normally. With dgscriptguard alone, 0/24 contained visible CJK and 21 stopped normally. The 4,096-token runs under server defaults frequently ran out of budget. In the standalone follow-up with 16,384 tokens, all 16 answers stopped normally. Six of eight had visible CJK with the guard off, and none did with auto. Both sides used the same loaded model. Some tasks improved and others regressed. Neither exact wording nor the success of each individual task is guaranteed.

**Agent differences persisted across requests.** In the main 144-task series the combined configuration recovered five tasks and lost four relative to stock. Running dgscriptguard alone recovered four and lost three. In the additional temperature-zero series, dgscriptguard with ScriptGuard missed three tasks the stock configuration passed. In a separate paired run within one process, `stock` and `auto` each passed 71/72, with one loss and one gain. With dgscriptguard alone, `off` and `auto` each passed 70/72 in the paired run, again with one loss and one gain. This limits what the difference between separate launches can tell us about the filter alone.

**The same-process controls also reproduced the mixing.** Among 96 tool-based reports on the combined processor, 8 showed visible CJK with the stock rules alone and 0 with auto. With the standalone processor the counts were 5 with the guard off and 0 with auto. The control was run second in these comparisons. Apparent differences between repetitions of the same suite show why a single baseline percentage should be treated cautiously.

**No clear decode speed change emerged.** The point estimates for both classes were within 2% of stock at both settings. Every paired 95% interval includes zero. A change in the length of a freely generated answer can change elapsed time even at the same decode rate.

## Measurement limits

Decode throughput counts 511 inter-token intervals per 512-token answer and divides by total elapsed streaming time after the first visible, reasoning or tool fragment. These runs ignore EOS to compare the same number of generated tokens, which can include reasoning. Empty visible answers are possible. Use the separate natural-generation tables to assess language mixing. The decode table excludes large cold primers. It estimates one stream with a shared cached prefix. It does not measure prefill speed or concurrent serving capacity.

For the 95% interval of relative decode speed we resampled **prompts**, pairing the same prompt on both sides and keeping all three context lengths together. Each of the 5,000 bootstrap samples draws eight prompts with replacement within each of the three topics. These intervals describe variation across the measured prompts. They cannot capture run-order effects, model restarts, hardware drift or a new population of users.

Each agent task permits up to five calls. The model must read a test and an implementation, change exactly one line, request a simulated test run and return the verification code. The elapsed time includes all calls made, even when a failed task stops early. The default series pairs input length, seed group and task index. The extra series pairs input length, explicit reasoning setting and task index. It uses a different output budget and temperature, so we report it separately. Lost and gained counts show changes in both directions. The mean includes the first cold request of each synthetic project. No model-generated code ran.

Order was fixed, sampling can vary, and several observations reuse the same topic. The longer natural tests were added after seeing unwanted CJK on the baseline speed tasks. The short-report test was added after observing truncation on baseline long answers. Both were fixed before testing the new processors. The tool-report suite was prepared separately. These are exploratory checks. They do not establish non-inferiority for all tasks, a population error rate, or an intrinsic speed change.

## Recompute the tables

Use the root of the source checkout. The first four commands use the standard library. The last imports the guard's policy, so install the package in this environment first with `python -m pip install .`. None of the checks below sends a request to a server.

```bash
python scripts/measurements.py
python scripts/measurements.py --check
python scripts/controls.py --check
python scripts/figure.py --check
python -m benchmarks.boundaries --check
```

The [main calculation](../scripts/measurements.py) checks observation types, task and seed coverage, counts and paired input lengths. The [paired calculation](../scripts/controls.py) verifies the block order and the full set of pairs. Both compare the generated tables against this document. The main script also verifies the summary numbers in both READMEs. The [chart script](../scripts/figure.py) verifies the figures per question and marks non-stops independently. For a fresh run, see the [test commands](TESTING.md). Use the same model, template, tokenizer, runtime settings and sampling schedule throughout.

## Data layout

Each profile contains compact integer rows with named columns in [measurements.json](measurements.json). Elapsed times are in microseconds. Flags are 0 or 1. Input length is the initial prompt length reported by the model, including its chat template. The format does not include credentials, full requests, response hashes, file locations or serving addresses.

| Group | Pairing fields and interpretation |
|---|---|
| `rates` | `default`, requested thousands of tokens, topic (0 Russian, 1 mixed, 2 code), prompt index. Seed 88,953 plus index. `first_us` measures time to the first nonempty fragment. |
| `variants` | `high` is 0 for disabled reasoning and 1 for high reasoning, then size and task index. Each step allows 1,024 tokens at temperature 0. |
| `agent` | Seed group 0–3 in [agent.py](../benchmarks/agent.py), size, task index. `steps` is the actual number of calls. |
| `language` | Category 0–6 in order of Russian pressure, irrelevant prior CJK, explicit language request, requested prior CJK, exact, repair and follow-up. `run` is the example index within a category. |
| `mixed` | Size, example index × 4 plus seed index. The seed is 208,910 plus `run`. |
| `natural` | Setting, size and topic index. Seed 88,953 plus topic index. |
| `brief` | Size and problem index. Seed 512,003 plus problem index. |

The `cjk` and `reasoning_cjk` fields count matching characters in visible and reasoning text separately. The tables count affected responses. `stopped` means the server reported a normal stop. `correct` applies the number and structural criteria. `passed` applies the full group-specific checks in the [test guide](TESTING.md).


In [controls.json](controls.json), a single row describes both sides of a comparison. The `control_` prefix always refers to `stock` for dgscriptguard with ScriptGuard or `off` for dgscriptguard alone. The `auto_` prefix refers to the same processor with automatic selection enabled. For agent tasks, `auto_first` identifies block order, `same_reply` compares the entire sequence and times are in microseconds. For the longer answers, `gen` counts all generated tokens, `stop` is a normal stop, `think_cjk` counts CJK characters in reasoning and `ok` is the group score. The stored numbers and flags cannot reconstruct or independently grade the original answers.

The `requests` pairs reuse category numbers 0–6 for language controls. Category 7 is `mixed` and 8 is `brief`. A size of 0 denotes a short request with no target length. A size of 99 denotes the long tool follow-up. The validator checks each reused auto row against its primary input length, CJK count and pass flag.

In [boundaries.json](boundaries.json), `run` is the topic index. `prefix` counts identical visible code points at the beginning of each pair. The `first` index is zero-based, with −1 for no match. `blocks`, `adjacent` and `between` count maximal CJK runs, runs touching at least one Russian letter and runs directly between two Russian letters. The Cyrillic test uses the Russian alphabet including Ё and ё.
