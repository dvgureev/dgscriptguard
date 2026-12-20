# Contributing

A useful bug report identifies the decision that went wrong. Include a short synthetic user instruction, the expected language or literal, the selected class, the request mode and the vLLM runner version. When a tool is involved, replace its response with the shortest invented value that still triggers the problem. Keep conversations, reasoning traces, real file names, access tokens and endpoint URLs private.

## README translations

Edit the Russian version in `README.md` and the English version in `README.en.md`. Copy `README.md` to `README.ru.md` to keep existing links and section anchors working.

## Reproduce locally

For a single instruction use `printf 'Повтори имя файла «東京.csv»' | dgscriptguard classify`. The CLI handles plain text only. For history or tool cases add a regression test with a mock prompt in [tests](tests). When changing language rules, include one case for unwanted characters and another for an intentional quote or translation.

From a clean source checkout and an isolated Python environment, run the following.

```bash
python -m pip install . 'build>=1.2,<2' 'twine>=6,<8' 'ruff==0.17.8'
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
python -m build
python scripts/verify_dist.py
python scripts/measurements.py --check
python scripts/controls.py --check
python scripts/figure.py --check
python -m benchmarks.boundaries --check
python -m twine check --strict dist/*.whl dist/*.tar.gz
```

Use a fresh `dist` directory with one version. Run the tests on the packaged wheel in a separate environment as well. The GitHub workflow performs CPU checks and package verification. It has read-only repository permissions and no publish step.

## GPU and inference changes

For a kernel change, run the [GPU checks](docs/TESTING.md), including draft boundaries and reused request slots. For a tokenizer change, state the vocabulary fingerprint, special token layout, selected token count and byte-fragment tests. Do not commit weights or third-party tokenizer files.

For a performance claim, keep both the complete control run and candidate run, compare the same prompt schedule and report time together with successful task counts. Report termination by length, empty answers and intentional CJK separately. Never include a biased probe in a spontaneous mixing rate.
