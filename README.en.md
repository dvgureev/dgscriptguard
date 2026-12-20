# dgscriptguard

[По-русски](README.md) · [Install with an agent](#install-with-a-coding-agent) · [Installation](docs/INSTALL.md) · [How it works](docs/IMPLEMENTATION.md) · [Run the tests](docs/TESTING.md)

A vLLM logits processor that reduces stray Chinese, Japanese and Korean characters in **Russian answers from Qwen4**. A Russian summary should read `Соединение восстановлено` even when the log contains `Соеди近нение`. A request to copy `東京.csv` should keep the original file name.

The guard runs before sampling, including during streaming and tool calls. It needs no weight changes, additional model or proxy. The automatic mode reads the user's instruction so a request in Russian can still ask for a Chinese translation.

By [Dmitry Gureev](https://gureev.ai), author of [*Цифровое мышление в бизнесе*](https://www.mann-ivanov-ferber.ru/catalog/product/cifrovoe-myslenie-v-biznese/) and [*Цифровое знание в бизнесе*](https://www.mann-ivanov-ferber.ru/catalog/product/cifrovoe-znanie-v-biznese/). Both books are in Russian.

## Measured behavior

With the stock [ScriptGuard](https://huggingface.co/cloud19/Qwen4-35B-A3B-Uncensored-FP8/tree/d2f8f01cd27a06dc3f77879f3aab8fa7e2344650/extras/script_guard) alone, **16 of 24** long Russian answers contained visible CJK characters. With **dgscriptguard**, the count fell to **0 of 24** in both configurations. We tested dgscriptguard alongside the stock ScriptGuard and on its own.

We disabled reasoning, used normal stopping and applied no artificial token bias.

![Visible CJK and cutoffs for each of the 24 prompts under three configurations](docs/russian-answers.svg)

Each cell is one reply. A dot marks CJK. An underline marks a reply that did not stop normally. We sent one request at a time with 60K, 80K and 100K input tokens, using the same Qwen4 weights in all three launches.

<!-- summary:start -->

| Check | ScriptGuard only | dgscriptguard + ScriptGuard | dgscriptguard only |
|---|---:|---:|---:|
| Long Russian answers with CJK, reasoning off | 16/24 | 0/24 | 0/24 |
| CJK among normally stopped answers in that set | 15/22 | 0/19 | 0/21 |
| Normally stopped answers in that set | 22/24 | 19/24 | 21/24 |
| Answers with CJK after tool output | 3/96 | 0/96 | 0/96 |
| Biased character suppressed when unwanted | 0/20 | 20/20 | 20/20 |
| Biased character allowed when requested | 16/16 | 16/16 | 16/16 |
| Successful agent tasks, server defaults | 139/144 | 140/144 | 140/144 |
| Additional agent tasks, off/high | 72/72 | 69/72 | 72/72 |
| Decode tokens/s, defaults / reasoning off | 210.4 / 247.6 | 209.1 / 250.4 | 209.3 / 251.8 |

<!-- summary:end -->

The two biased checks deliberately boost `字` to test both suppression and permission. Aggregate agent scores hide regressions on individual tasks. Neither guard showed a clear change in decode speed in this sample.

[Full results and data](docs/RESULTS.md) include truncation counts, an additional 16,384-token budget, paired checks in a single process and scripts to recompute the tables. Future answers can still contain unexpected characters.

## When to use it

| Example request | Intended behavior in `auto` |
|---|---|
| `Объясни по-русски причину ошибки` | Discourage CJK insertions in the explanation |
| `Скопируй имя файла без изменений. «東京.csv»` | Allow matching literal tokens from the prompt |
| `Как по-китайски написать слово «вода»?` | Allow the translation, e.g. `水` |
| `Вызови read_file для файла, имя которого в отчёте` | Permit the original characters in the argument |

**Compatibility** is intentionally narrow. Use a matching Qwen4 byte vocabulary and chat template, vLLM Model Runner **V2**, PyTorch and Triton on NVIDIA GPUs. The [compatibility table](docs/INSTALL.md) gives the tested versions. The tokenizer check fails on an unknown rank file. Other models need a validated mapping.

## Install with a coding agent

Open `dgscriptguard` in an agent workspace with access to the vLLM server, or attach a link to a trusted copy of the project. Paste the entire block into the agent's chat.

```text
Enable dgscriptguard in auto mode for my Qwen4 server running vLLM. Read
docs/INSTALL.md, docs/IMPLEMENTATION.md and src/dgscriptguard. Find the active
launch config and check the API. If the guard is already active, only verify it.

Save the config for rollback. In Docker, mount src read-only without rebuilding
and extend PYTHONPATH. Otherwise install into the vLLM environment.
For --logits-processors use dgscriptguard.processor:LanguageGuard.
If script_guard:ScriptGuard is active, replace it with
dgscriptguard.processor:WithScriptGuard and keep its settings.
Verify Model Runner V2, the import, tokenizer and config as documented.
Stop if incompatible. Wait for active requests to finish and apply changes only
to the target service. Preserve the model name, URL, authentication, GPU settings
and tool calling.

When ready, check the original client URL. From the project root run
PYTHONPATH=src python -m benchmarks.diagnose with the actual --model and vLLM
--base-url without /v1. Add --combined when using dgscriptguard with ScriptGuard.
Check that every value in switches is true.
Compare auto and off on all three examples (Принято, 東京.csv, 水).
If startup or the API fails, roll back and verify recovery.
Show what changed, test results and a rollback command without exposing secrets.
```

## Quick start

Using Docker? [Mount the source with Compose](#docker-compose) and skip the pip installation below.

Run from the source directory in the same Python environment as your working Qwen4 server. The installer does not install vLLM or change your CUDA stack.

```bash
python -m pip install .
export MODEL_DIR=/path/to/qwen4
dgscriptguard check "$MODEL_DIR"
printf 'Ответь по-русски' | dgscriptguard classify
```

The tokenizer check should show 248,044 base tokens and 66,312 selected IDs. The last command prints `suppress` without using a GPU.

Add **one** processor to your usual `vllm serve` command. Keep your existing model, memory, parallelism and parser settings.

```bash
vllm serve "$MODEL_DIR" --served-model-name qwen4 \
  --logits-processors dgscriptguard.processor:LanguageGuard
```

This example runs dgscriptguard on its own. If you already use the checkpoint's ScriptGuard and want to keep its other rules, replace its entry with `dgscriptguard.processor:WithScriptGuard`. Follow the [combined and Docker examples](docs/INSTALL.md) for the extra import path.

### Existing installations

The distribution, CLI and Python package are now named `dgscriptguard`. The same wheel also installs `vllm-language-guard`. Existing `python -m vllm_language_guard.cli` and `vllm_language_guard.processor:LanguageGuard` or `:WithScriptGuard` commands still work. Keep `vllm_xargs.language_guard` and your model name unchanged.

If you installed the earlier distribution, [follow the migration steps](docs/INSTALL.md#migration). For a source mount, point it at the new checkout's `src` directory, which contains both packages.

## Docker Compose

**Use the existing image without rebuilding it or running pip.** Bind-mount the `src` directory from a trusted copy of this project read-only. It must contain `dgscriptguard/`. The image needs compatible versions of vLLM V2, PyTorch, Triton and NumPy.

**Check before restarting.** From the repository root, set your locally available image and the absolute model directory on the Docker host. Replace both example values.

```bash
export VLLM_IMAGE=vllm/vllm-openai:qwen4
export MODEL_DIR=/path/to/qwen4
docker compose -f examples/docker-compose.yml --profile check config -q
docker compose -f examples/docker-compose.yml run --rm --no-deps -T --pull never check
```

The `check` service shares both mounts with `vllm`, runs offline and requests no GPU. Expect `248044` base tokens and `66312` selected IDs. This reads the tokenizer without loading weights. Check driver and CUDA compatibility separately.

**For an existing vLLM service**, make three changes to your `docker-compose.yml`. Keep the current model, GPU, port, authentication and other launch settings.

1. Append `/path/to/dgscriptguard/src:/opt/language-guard:ro` to `volumes`.
2. Set `PYTHONPATH: /opt/language-guard` under `environment`. If a path is already set, prepend the directory with a `:` separator.
3. Add `--logits-processors` and `dgscriptguard.processor:LanguageGuard` as two arguments in `command`. To keep the checkpoint's ScriptGuard, replace its old entry with `dgscriptguard.processor:WithScriptGuard` and keep its import path.

Recreate just the model service from your own Compose directory. Substitute its name for `vllm`. The server will be unavailable while the weights reload.

```bash
docker compose config -q
docker compose up -d --no-deps --no-build --pull never --force-recreate vllm
```

**For a separate deployment**, use [examples/docker-compose.yml](examples/docker-compose.yml). The path `../src` is relative to `examples`. If you move the file to the repository root, use `./src`. The example binds port 8000 on localhost and exposes all GPUs to the container. Adjust parallelism and memory settings for your model.

<details>
<summary>Show the full docker-compose.yml</summary>

```yaml
x-guard: &guard
  image: "${VLLM_IMAGE:?Set VLLM_IMAGE to your vLLM image}"
  environment:
    PYTHONPATH: /opt/language-guard
  volumes:
    - type: bind
      source: ../src
      target: /opt/language-guard
      read_only: true
      bind:
        create_host_path: false
    - type: bind
      source: "${MODEL_DIR:?Set MODEL_DIR to the absolute path of your Qwen4 directory}"
      target: /model
      read_only: true
      bind:
        create_host_path: false

services:
  check:
    <<: *guard
    profiles: [check]
    network_mode: none
    entrypoint: ["python3"]
    command: ["-m", "dgscriptguard.cli", "check", "/model"]

  vllm:
    <<: *guard
    entrypoint: ["vllm", "serve"]
    command:
      - /model
      - --served-model-name
      - qwen4
      - --logits-processors
      - dgscriptguard.processor:LanguageGuard
    ports:
      - "127.0.0.1:8000:8000"
    shm_size: 8gb
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

</details>

Start the example only when the port and required GPUs are free.

```bash
docker compose -f examples/docker-compose.yml up -d --no-build --pull never vllm
```

To roll back, restore your previous `volumes`, `PYTHONPATH` and `command` and recreate the service again. [Import checks and ScriptGuard setup](docs/INSTALL.md#docker-compose).

## Try a request

With a local server listening on port 8000, run this from another terminal. The examples read `VLLM_API_KEY` if set.

```bash
python examples/chat.py --model qwen4 'Объясни по-русски, как работает кеш'
python examples/chat.py --model qwen4 'Скопируй имя файла без кавычек. «東京.csv»'
PYTHONPATH=src python -m benchmarks.diagnose --model qwen4
```

The diagnostic shows both the switch behavior and whether each reply matched exactly. For a strict seven-case check run `PYTHONPATH=src python -m benchmarks.run smoke --model qwen4`. See the [test guide](docs/TESTING.md) for interpreting a format mismatch.

No client changes are needed for `auto`. To override one request, pass an extension with the chat payload. With the OpenAI Python client, use `extra_body={"vllm_xargs": {"language_guard": "off"}}`.

| Mode | Effect |
|---|---|
| `auto` | Infer intent, allow explicit CJK tasks and selected literals |
| `ru` | Apply the CJK penalty even to requests for literal text |
| `off` | Disable this processor and its optional companion |
| `stock` | When using dgscriptguard with ScriptGuard, apply only the stock ScriptGuard rules |

## What it can and cannot do

The guard subtracts 100 from selected logits. It can affect the whole continuation, including reasoning, code and tool arguments. A grammar or a sufficiently strong bias can still force a token. The guard does not validate facts, repair existing text automatically or guarantee exact copying. Use `off` when preserving multilingual data takes precedence.

The [implementation notes](docs/IMPLEMENTATION.md) describe byte fragments, long prompts and exceptions across speculative decoding steps. The [test guide](docs/TESTING.md) separates deliberate token pressure from freely stopped Russian answers, measures decode speed at 60K, 80K and 100K input tokens, and includes a simulated tool loop.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE). Model weights, tokenizer files and the optional ScriptGuard are supplied separately and retain their own licenses.
