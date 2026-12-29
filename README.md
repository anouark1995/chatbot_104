# Ask Your Files: hybrid RAG

A chatbot that answers only from the documents you upload (PDF, HTML, Markdown, TXT), with citations, and refuses when the answer isn't there.

- **Structure-aware chunking** along document headings that keeps tables and code blocks intact
- **Hybrid retrieval**: BM25 and cosine similarity in parallel, merged with Reciprocal Rank Fusion
- **Typed answers** with citations and an explicit refusal flag
- **Observability and evaluation**: every step traced in Langfuse, plus an edge-case dataset
- **Stack**: Python, FastAPI, OpenAI, LangChain, ChromaDB, Langfuse

# Getting it running

How to install, start and stop everything. For how the system works, see
[WALKTHROUGH.md](WALKTHROUGH.md).

All commands are run from the `chatbot_104` folder.

## 1. One-time setup

**Python 3.10 is required.** On macOS 13, chromadb's dependency
`onnxruntime` has no wheel for Python 3.14, but it does for 3.10.

```bash
git clone https://github.com/anouark1995/chatbot_104.git && cd chatbot_104
```

```bash
python3.10 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

Then create `.env` with your keys (it is git-ignored):

```bash
cp .env.example .env
```

and fill in `OPENAI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and
`LANGFUSE_BASE_URL` (e.g. `https://us.cloud.langfuse.com`).

## 2. Load the sample documents (optional)

Indexes the four test documents in `sample_docs/` (PDF, HTML, Markdown, TXT)
into Chroma. You can skip this and upload your own files from the UI instead.

```bash
.venv/bin/python -m demo.ingest_samples
```

## 3. Start the server

Serves both the web UI and the API on port 8104:

```bash
.venv/bin/python -m demo.run_server
```

Open **http://127.0.0.1:8104**. Drop files on the left, ask questions on the
right. Stop the server with `Ctrl+C`.

The API docs (Swagger) are at http://127.0.0.1:8104/docs.

## 4. Other entry points

Ask one question from the terminal (no server needed):

```bash
.venv/bin/python -m demo.ask "What is the range of a bigint?"
```

Upload the edge-case test questions to Langfuse as a dataset (run once, or again after editing `evaluation/edge_cases.py`):

```bash
.venv/bin/python -m demo.build_dataset
```

Run every dataset question through the pipeline, score it, and print a report (needs the sample documents loaded):

```bash
.venv/bin/python -m demo.run_evaluation
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Address already in use` on start | Another server holds port 8104. Stop it, or set `PORT=8105` in `.env`. |
| Server starts but never answers, no output | macOS may be waiting for you to allow Python to access the Desktop folder. Check for a permission dialog, or start it from Terminal. |
| Answers work but no traces in Langfuse | Check the three `LANGFUSE_*` values in `.env`. The region in `LANGFUSE_BASE_URL` (us/eu) must match your project. |
| "No documents have been uploaded yet" | Run step 2, or upload a file in the UI. |
| Start over with an empty index | Stop the server and delete the `data/` folder. |
