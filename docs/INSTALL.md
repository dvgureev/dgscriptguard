# Install and run

The package targets **Qwen4 and vLLM Model Runner V2 on NVIDIA GPUs**. Start from an environment in which the model already generates text. It uses the existing PyTorch, Triton and vLLM stack. The package installer only declares NumPy as a runtime dependency, so installing the guard will not select a different CUDA stack.

For an existing container, go directly to [Docker Compose](#docker-compose) to mount the source without installing a package or rebuilding the image.

## Migration

The distribution is now `dgscriptguard`. It includes a compatibility package so existing clients and commands can keep working while you update your deployment.

| Entry point | Preferred | Also supported |
|---|---|---|
| CLI | `dgscriptguard` | `vllm-language-guard` |
| Python CLI | `python -m dgscriptguard` or `python -m dgscriptguard.cli` | `python -m vllm_language_guard.cli` |
| Standalone | `dgscriptguard.processor:LanguageGuard` | `vllm_language_guard.processor:LanguageGuard` |
| Combined | `dgscriptguard.processor:WithScriptGuard` | `vllm_language_guard.processor:WithScriptGuard` |

- **New installation.** Install only `dgscriptguard`. Both CLI names and both Python namespaces ship in one wheel.
- **Earlier wheel or editable install.** Prefer a clean environment or rebuild your existing image with the new wheel. For an in-place migration, uninstall the previous `vllm-language-guard` distribution first, then run `python -m pip install .` in the new source tree. Installing both distributions side by side can leave overlapping files when one is uninstalled.
- **Read-only mount.** Point the host side of the mount at `dgscriptguard/src`. Keep the existing target and `PYTHONPATH` if they already match. Recreate the service to pick up the new code. The old processor paths refer to the same classes. Choose one processor per server.
- **API.** Keep `vllm_xargs.language_guard`, the existing `script_guard` option, the model name and the server URL unchanged.

## 1. Check the environment

Run from the root of the source tree, using the Python interpreter that starts the server. If workers use different environments, install the same wheel in each one. The CPU policy and tokenizer check also work separately from the inference environment.

```bash
python -m pip install .
python -c 'from dgscriptguard.processor import LanguageGuard'
export MODEL_DIR=/path/to/qwen4
dgscriptguard check "$MODEL_DIR"
printf 'Ответь по-русски' | dgscriptguard classify
```

The tokenizer check should report `248044` base tokens, `66312` penalized IDs and `64632` groups. The final command should print `suppress`. The classifier reads one plain message, so chat history, tool-specific exceptions and mode overrides are outside that command.

The adapter requires the [V2 processor interface](https://docs.vllm.ai/en/stable/api/vllm/v1/worker/gpu/sample/logits_processor/interface/). Check the import above in both the API and worker environments. The similarly named V1 interface has a different request lifecycle. A version number alone is insufficient to identify a compatible build.

| Component | Tested combination |
|---|---|
| Model | Qwen4 35B A3B Uncensored FP8, local tokenizer |
| Inference backend | vLLM `0.1.dev26393+gf247de72b`, Model Runner V2 |
| GPU libraries | PyTorch `2.14.0+cu132`, Triton `3.8.0` |
| Runtime | Linux, Python 3.14, NumPy 2.4.6 |
| Decoding | Tensor parallelism, prefix caching and Qwen4 MTP with three draft tokens |
| Byte ranks | `tiktoken.model` with SHA-256 `8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd` after CRLF normalization |

The loader reads `tokenizer_config.json` and `tiktoken.model`. It checks user, tool, newline, message and tool call markers. Use a matching local tokenizer directory. The CLI does not download tokenizers, model files or checkpoint code. The byte vocabulary is pinned to avoid silently changing the wrong logits on a different model.

## 2. Choose one processor

Use your existing, working Qwen4 launch options. The commands below show where to place the processor option. The model path is a placeholder. Size the context, memory and parallelism options for your hardware. Only use checkpoint code you trust.

### Standalone

```bash
vllm serve "$MODEL_DIR" \
  --served-model-name qwen4 \
  --logits-processors dgscriptguard.processor:LanguageGuard
```

The standalone class handles CJK tokens. It does not penalize ordinary Latin identifiers or require `script_guard`. To keep support for Qwen4 function calls in vLLM, retain your working parser options, for example `--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4`.

### Combined with the checkpoint's ScriptGuard

If the checkpoint ships compatible, trusted `script_guard.py`, `script_guard_vocab.py` and `script_guard_kernel.py` files, keep them on the Python path. Replace the old `script_guard:ScriptGuard` argument. Register exactly one class.

```bash
export PYTHONPATH="$MODEL_DIR/extras/script_guard${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from script_guard import ScriptGuard'
SCRIPT_GUARD_LATIN=4 SCRIPT_GUARD_OTHER=4 \
vllm serve "$MODEL_DIR" \
  --served-model-name qwen4 \
  --logits-processors dgscriptguard.processor:WithScriptGuard
```

These two environment values match the comparison in this repository. For a comparison with an existing deployment, preserve the current values on both sides. The companion is an external dependency, distributed separately under its own terms. Neither class requires changing model weights.

### Docker Compose

[The Compose file](../examples/docker-compose.yml) mounts the package at `/opt/language-guard/dgscriptguard` and the model at `/model`. Both directories are read-only inside the container. Use a trusted source tree on the Docker host. The server imports Python from it, so pin the revision and keep the host files unchanged while it runs.

From the repository root, set `VLLM_IMAGE` to the **already available image** that runs your model and `MODEL_DIR` to its absolute host directory. The sample values below are placeholders. If you have a working deployment, preserve its image digest, device settings, authentication, parsers and model-specific flags.

```bash
export VLLM_IMAGE=vllm/vllm-openai:qwen4
export MODEL_DIR=/path/to/qwen4
docker compose -f examples/docker-compose.yml --profile check config -q
docker compose -f examples/docker-compose.yml run --rm --no-deps -T --pull never check
```

The `check` profile starts a short-lived Python process with the two mounts and no network or GPU request. It uses `python3 -m dgscriptguard.cli` because a source mount does not install a console script. Check the V2 import separately.

```bash
docker compose -f examples/docker-compose.yml run --rm --no-deps -T --pull never check \
  -c 'from dgscriptguard.processor import LanguageGuard; print(LanguageGuard.__module__)'
```

The expected module is `dgscriptguard.processor`. These checks cover the files and imports. A GPU launch also needs a driver compatible with the image's CUDA runtime and enough memory for the model. If the NVIDIA runtime reports an unsatisfied CUDA requirement, check the selected image and driver before starting the service.

**Existing deployments.** Add a read-only bind mount of the project's `src` directory to `/opt/language-guard`. Use an absolute host path or resolve it relative to your own Compose file. Keep the existing model mount. Set the **container** import path and add a single processor to your current command.

| Integration | Container `PYTHONPATH` | Value after `--logits-processors` |
|---|---|---|
| Standalone | `/opt/language-guard` | `dgscriptguard.processor:LanguageGuard` |
| Combined | `/opt/language-guard:/model/extras/script_guard` | `dgscriptguard.processor:WithScriptGuard` |

For the combined case, adapt the second directory to the actual checkpoint layout and retain any additional paths. Replace `script_guard:ScriptGuard` in place. If you use a wheel, you can also mount the directory containing the unpacked `dgscriptguard/` package instead of `src`. Mounting the wheel file itself at this path will not create that directory.

Run the following in the directory of the existing deployment, substituting the actual service name. Expect a model reload. A plain `docker compose restart` keeps the old container configuration.

```bash
docker compose config -q
docker compose up -d --no-deps --no-build --pull never --force-recreate vllm
docker compose exec -T vllm python3 -m dgscriptguard.cli check /model
```

**Fresh deployment.** The example uses all GPUs, the model name `qwen4` and port 8000 on localhost. Select the appropriate devices and add the memory, tensor parallelism and parser arguments needed by your model before starting. A running server on the same port or GPUs may conflict.

```bash
docker compose -f examples/docker-compose.yml up -d --no-build --pull never vllm
docker compose -f examples/docker-compose.yml logs --tail 50 vllm
```

After the server becomes ready, use the API checks below. To remove the mount in an existing deployment, restore the previous volume list, environment and command, then recreate the service. To stop only the standalone example, run `docker compose -f examples/docker-compose.yml stop vllm` from the repository root.

### Docker image build

Build a wheel in a separate build environment. The Dockerfile layers the wheel on top of a compatible **existing** vLLM image. The build context excludes model files, repository history and credentials.

```bash
python -m pip install build
python -m build
export VLLM_IMAGE=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
docker build --network=none --build-arg VLLM_IMAGE="$VLLM_IMAGE" \
  -t dgscriptguard -f examples/Dockerfile .
docker run --rm --gpus all --shm-size=8g \
  -p 127.0.0.1:8000:8000 -v "$MODEL_DIR:/model:ro" \
  --entrypoint vllm dgscriptguard serve /model \
  --served-model-name qwen4 \
  --logits-processors dgscriptguard.processor:LanguageGuard
```

The example pins the public [vllm/vllm-openai Qwen4 image](https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/qwen4) by digest. A tag can move. The commands assume the base image is already available locally, has pip and provides the tested V2 interface and dependencies. You can substitute a locally pinned image. Keep only the intended wheel in `dist/`. The Docker launch is an example of connecting the processor. A large model can require additional runtime arguments, especially for memory limits and model-specific code.

## 3. Check the API

With a server on the local port 8000, run the following in a second terminal. The client examples read the optional `VLLM_API_KEY` environment variable. They send no data to an external benchmark service.

```bash
python examples/chat.py --model qwen4 'Объясни по-русски назначение кеша'
python examples/chat.py --model qwen4 'Напиши по-японски слово Токио'
PYTHONPATH=src python -m benchmarks.diagnose --model qwen4
PYTHONPATH=src python -m benchmarks.run smoke --model qwen4
```

The diagnostic compares the enabled and disabled modes. The strict smoke test additionally checks exact wording. See the [score definitions](TESTING.md) to interpret failures.

A request can use the following OpenAI-compatible JSON extension.

```json
{
  "model": "qwen4",
  "messages": [{"role": "user", "content": "Сделай краткое резюме на русском"}],
  "vllm_xargs": {"language_guard": "auto"}
}
```

For the OpenAI Python client, pass `extra_body={"vllm_xargs": {"language_guard": "auto"}}`. With in-process sampling use `SamplingParams(extra_args={"language_guard": "auto"})`. If a gateway drops custom fields, compare the direct vLLM response and the gateway with `smoke`. An HTTP success code alone does not demonstrate that a mode was honored.

| Request value | Effect |
|---|---|
| `auto` or absent | Detect the last user instruction and allow explicit CJK tasks |
| `ru` | Force the CJK penalty, including in literal and translation requests |
| `off` | Disable the guard and its optional companion for this request |
| `stock` | Combined class only. Use the companion in its automatic mode without the additional CJK penalty |

The existing `script_guard` key is accepted for `auto`, `ru` and `off`. Avoid sending both keys. Conflicting values are rejected. These options express language preferences. Enforce access controls separately.

## 4. Remove or troubleshoot

- **Unknown V2 interface**. Use the vLLM environment that serves the model and verify its processor import before starting a worker.
- **Unexpected token IDs**. Confirm that the model and tokenizer directory are the intended pair. A different vocabulary needs a separate compatibility test and mapping.
- **Missing `script_guard`**. Use `LanguageGuard` or point the companion's Python path at the trusted files. Check paths from inside the container.
- **Literal or translation changed**. Repeat the request with `off` and compare. In automated tools, verify the returned argument exactly before use.
- **Rollback**. Remove the added processor option or restore the original processor and Python path, then restart the model server. The package writes no persistent changes to the checkpoint.
