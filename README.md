# Coder RAG stack

A coding assistant that runs entirely in Docker Compose, tuned for **2x RTX 2080 Ti (22 GB, NVLink)** and a local **GGUF** model:

```
                        ┌───────────────────────── compose network ─────────────────────────┐
 you ──HTTP :8080──►    │  agent (FastAPI + LangGraph + Pydantic)                            │
                        │    ├─► llm    llama.cpp, your GGUF baked into the image,           │
                        │    │          every layer in VRAM, split across both GPUs          │
                        │    └─► chroma vector DB with your indexed PDF books                │
                        │  embeddings run on CPU inside the agent, so the GPUs are LLM-only  │
                        └────────────────────────────────────────────────────────────────────┘
```

* **The LLM image is built locally from your file.** `llm-gguf/Dockerfile` copies the GGUF from `./models` into a llama.cpp server image. Nothing is downloaded and the container never needs the internet.
* **The agent knows its knowledge base.** Its system prompt is rebuilt every turn from the live Chroma catalog (titles, page counts), and it has two tools: `search_knowledge_base` and `list_books`. The prompt tells it when to search: the topic likely lives in the books, it is unsure or lacks knowledge, or the user mentions the books. Retrieved passages are cited as `[Title, p. X]`.

## Quick start

```bash
cp .env.example .env
mkdir -p models
cp /path/to/Qwen3-Coder-30B-A3B-Instruct-Heretic.Q8_0.gguf models/     # or set MODELS_DIR / MODEL_FILE in .env

docker compose build        # copies the ~32 GB file into the image: keep ~70 GB of disk free while it builds
docker compose up -d
docker compose logs -f llm  # wait until the server reports it is listening

# add books: either drop PDFs into ./books and scan ...
curl -X POST localhost:8080/kb/scan
# ... or upload them
curl -F "files=@clean_code.pdf" localhost:8080/kb/upload      # -> {"job_id": "...", ...}
curl localhost:8080/kb/jobs/<job_id>                          # progress
curl localhost:8080/kb                                        # what is indexed

# ask something
curl -s localhost:8080/chat -H 'content-type: application/json'-d '{"message":"What does the book say about dependency inversion? Show a Python example."}' | jq
```

If you set `API_KEY`, add `-H "X-API-Key: <key>"` to every call except `/health`. Reuse the returned `thread_id` to continue a conversation. The response contains `answer`, `used_knowledge_base`, `citations` (the passages retrieved during that turn) and `tool_calls`.

If you would rather not copy 32 GB into an image, replace the `build:` block of `llm` with `image: ghcr.io/ggml-org/llama.cpp:server-cuda`, mount the models folder, and put `--model /models/<file>` first in `command:`. Then you skip rebuilds when you swap models.

## Why llama.cpp, and how it uses both GPUs

RTX 2080 Ti is Turing (compute capability 7.5). vLLM's FlashAttention 2 and its Marlin quantization kernels (used for MoE models like this one) need Ampere or later, so quantized 30B-A3B models are a poor fit there. llama.cpp supports Turing and reads GGUF directly.

* `--n-gpu-layers 999` puts every layer on the GPUs. `--split-mode layer --tensor-split 1,1` divides the model evenly between them. There are no CPU-offload flags, so nothing lives in system RAM.
* Layer split works with or without NVLink, because the cards pass activations between them once per token. nce per token. `--split-mode row` is the option that can use NVLink more heavily, but it is usually not faster for MoE models, so benchmark it before keeping it.

### VRAM budget (estimates)

| Part | Size |
|---|---|
| Q8_0 weights | ~32 GB, about 16 GB per card |
| KV cache, f16 | ~96 KB per token: 32K ctx ≈ 3 GB, 64K ≈ 6 GB |
| Compute buffers | ~1-2 GB per card |
| **Default (32K ctx)** | **~38-40 GB of 44 GB** |

If a card runs out of memory at start, lower `CTX_SIZE`, or set `KV_CACHE_TYPE=q8_0`, or move to a Q6_K file (~25 GB). With `PARALLEL` above 1, each slot gets `CTX_SIZE / PARALLEL` tokens.

Check it:

```bash
nvidia-smi                                   # on the host: both GPUs hold memory
docker compose logs llm | grep -i -E "offload|CUDA0|CUDA1"
```

The log should show all layers offloaded and buffers on both `CUDA0` and `CUDA1`.

The image needs a host NVIDIA driver recent enough for the CUDA version in the llama.cpp image. If the container exits with a CUDA/driver error, update the driver.

## Configuration

Compose passes these to the agent; all have defaults in `agent/app/config.py`.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_ENABLE_THINKING` | `false` | Qwen3-Coder-Instruct has no thinking mode |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | CPU embedding model, baked into the agent image at build time. Changing it needs a rebuild **and** a re-index (delete the old books, then `POST /kb/scan?force=true`) |
| `AUTO_INGEST` | `true` | Index `./books` at startup (already indexed files are skipped by content hash) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1200` / `200` | Characters per passage |
| `RETRIEVAL_TOP_K` | `6` | Passages returned per search |
| `RETRIEVAL_MIN_SCORE` | `0.0` | Cosine floor, raise it to drop weak matches |
| `MAX_TOOL_ROUNDS` | `4` | Search rounds per question before the model must answer |

`GET /kb/search?q=...&k=6&book=...` runs retrieval without the LLM, which is the quickest way to check what the agent will see.

## Layout

```
docker-compose.yml             llama.cpp + chroma + agent (default, for your GPUs)
docker-compose.vllm.yml        vLLM variant for newer GPUs (safetensors models)
llm-gguf/Dockerfile            llama.cpp image with your GGUF baked in
llm/Dockerfile                 vLLM image (only used by the vLLM compose file)
models/                        put the .gguf here
books/                         put PDFs here
agent/app/main.py              FastAPI endpoints
agent/app/graph.py             LangGraph agent (agent <-> tools loop)
agent/app/tools.py             search_knowledge_base, list_books
agent/app/prompts.py           system prompt built from the live catalog
agent/app/kb.py                Chroma, embeddings, search
agent/app/pdf.py, chunking.py  PDF text extraction and page-aware chunking
agent/app/ingest_jobs.py       background ingestion jobs
agent/app/schemas.py           Pydantic models
agent/tests/test_chunking.py   python agent/tests/test_chunking.py
```

## Limits worth knowing

* **Scanned PDFs** have no text layer and are rejected with a clear error. Run `ocrmypdf` on them first.
* **No streaming yet.** Long answers arrive in one piece. Server-sent events through `graph.astream` are the natural next step.
* **Conversation memory is in-process** (`MemorySaver`), so it is lost on restart. Use a SQLite or Postgres checkpointer to persist it.
* **Run one agent worker.** Memory and job state live in the process.
* **Code in PDFs:** plain text extraction can lose indentation. If your books are code-heavy, try `extraction_mode="layout"` in `pdf.py`.
* The agent API has no TLS. Keep it on a trusted network or put a reverse proxy in front.
