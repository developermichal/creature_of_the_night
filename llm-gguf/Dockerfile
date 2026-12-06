# syntax=docker/dockerfile:1.7
# llama.cpp server image with YOUR local GGUF file baked in.
#
# The file is not part of the (tiny) build context. docker-compose.yml passes the folder that holds it as the
# named build context "models" (build.additional_contexts), so `COPY --from=models` reads it from there.

ARG LLAMA_TAG=server-cuda
FROM ghcr.io/ggml-org/llama.cpp:${LLAMA_TAG}

# File name inside MODELS_DIR. For a model split into shards, use the first shard
# (...-00001-of-0000N.gguf) and add a COPY line for each of the others.
ARG MODEL_FILE=Qwen3-Coder-30B-A3B-Instruct-Heretic.Q8_0.gguf

COPY ${MODEL_FILE} /models/${MODEL_FILE}
ENV MODEL_PATH=/models/${MODEL_FILE}

# compose `command:` supplies the remaining flags (GPU layers, split, context size, ...).
ENTRYPOINT ["/bin/sh", "-c", "exec /app/llama-server --model \"$MODEL_PATH\" \"$@\"", "--"]
