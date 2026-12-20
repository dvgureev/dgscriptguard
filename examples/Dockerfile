# Pass the image you already use to serve Qwen4 on the V2 runner.
ARG VLLM_IMAGE
FROM ${VLLM_IMAGE}
COPY dist/dgscriptguard-*-py3-none-any.whl /tmp/guard/
RUN python3 -m pip install --no-index --no-deps /tmp/guard/*.whl \
 && python3 -c "from dgscriptguard.processor import LanguageGuard"
