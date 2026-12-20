# Changelog

## 0.1.0 (unreleased)

- Renamed the project, Python distribution and command to `dgscriptguard`. The wheel still provides the `vllm-language-guard` command and `vllm_language_guard` import paths.
- Added `LanguageGuard` for Qwen4 on vLLM Model Runner V2, plus `WithScriptGuard` for users of the optional checkpoint processor.
- Added request modes, tokenizer fingerprint checks, literal exemptions and GPU processing for draft rows and tool arguments.
- Added CPU policy tests, GPU reference tests, streaming language probes, long-context decode measurements and a simulated tool loop.
- Added source and wheel verification and instructions for direct and container launches.
- Added a read-only [Docker Compose mount](examples/docker-compose.yml) and an offline tokenizer check that requires no image rebuild or GPU.
- Included [numeric observations and results](docs/RESULTS.md), an offline chart generator and checks for both README tables.

This version targets one validated tokenizer and chat layout. Review the [compatibility notes](docs/INSTALL.md) before deploying.
