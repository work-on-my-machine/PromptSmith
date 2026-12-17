# PromptSmith — RAG Answer and Prompt Builder

PromptSmith turns a writing or coding task into either a direct answer or a copy-ready prompt. It retrieves domain-specific guidance from a small knowledge base, sends the task and retrieved passages to a local Ollama model by default, and shows which passages informed the result.

## Why this is a useful portfolio project

- Demonstrates a complete retrieval-augmented generation (RAG) flow: curated knowledge, chunk embeddings, vector search, grounded generation, and source inspection.
- Separates retrieval, generation, configuration, and UI so the model provider can be changed without rewriting the app.
- Includes a small retrieval evaluation set and reports Hit Rate@K, MRR, and latency instead of relying only on a demo screenshot.
- Makes the grounding visible: users can inspect retrieved guidance and relevance before copying the generated prompt.

## Architecture

```mermaid
flowchart LR
    U[Plain-language task] --> A[Streamlit UI]
    A --> R[Sentence Transformer query embedding]
    R --> V[(Chroma vector store)]
    V --> C[Top-k guidance with source metadata]
    C -->     G[Local Ollama or OpenAI-compatible chat model]
    G --> P[Direct answer or reusable prompt]
    C --> S[Displayed source passages]
```

The app uses `all-MiniLM-L6-v2` embeddings locally and Chroma with cosine distance. Generation uses Ollama locally by default, so it does not consume OpenAI API quota. An OpenAI-compatible API can also be configured.

## Run locally

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Install [Ollama](https://ollama.com/download), start it, and download the default model:

```powershell
ollama pull llama3.2:3b
```

The included `.env` defaults to local Ollama at `http://localhost:11434`. To use an OpenAI-compatible API instead, set `GENERATION_PROVIDER=openai`, set `LLM_BASE_URL` and `LLM_MODEL`, and add the API key to `LLM_API_KEY` in `.env`. Never put a real API key in `.env.example`.

Then run:

```powershell
streamlit run app.py
```

On Windows, you can also double-click `run_promptsmith.bat` to launch the app with
the project virtual environment.

On first launch, Sentence Transformers downloads the embedding model and the app seeds the Chroma database in `./.chroma`. Keep `.env` and `.chroma` out of version control.

## Evaluate retrieval

```powershell
python evaluate.py --k 5
```

The script embeds the labeled queries and reports Hit Rate@K, MRR@K, and mean retrieval latency. The labels are a starter benchmark, not a claim about production quality. Add representative queries and review the expected relevant document IDs as the knowledge base grows. Evaluate generated prompt quality separately with a human rubric or a reviewed pairwise comparison; retrieval scores alone do not measure whether the final prompt is useful.

## Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `GENERATION_PROVIDER` | `ollama` or `openai` | `ollama` |
| `LLM_API_KEY` | Bearer token for generation | empty |
| `LLM_BASE_URL` | Ollama server or OpenAI-compatible API base URL | `http://localhost:11434` |
| `LLM_MODEL` | Model available on the selected backend | `llama3.2:3b` |
| `EMBEDDING_MODEL` | Sentence Transformers model | `sentence-transformers/all-MiniLM-L6-v2` |
| `CHROMA_PATH` | Persistent vector store directory | `./.chroma` |
| `TOP_K` | Number of passages to retrieve | `5` |

## Resume bullet (fill in measured results)

> Built PromptSmith, a Python RAG application that converts natural-language writing and coding requests into grounded, reusable AI prompts; indexed a curated guidance corpus with Sentence Transformers and Chroma, exposed retrieved sources in Streamlit, and measured retrieval quality at **[Hit Rate@5]** across **[N]** labeled queries.

Use real values from `evaluate.py` after adding enough representative examples. Do not claim a quality improvement until you have a baseline and a measured comparison.

## Current scope and next improvements

- Two initial domains: writing and coding.
- Knowledge is a versioned JSON file so guidance can be reviewed and changed in pull requests.
- Retrieval evaluation measures source finding; it does not yet assess generation quality.
- The local persistent Chroma client is intended for development; use a server-backed deployment when serving concurrent users.
- Useful next steps: ingest user-provided playbooks, add a reviewed generation rubric, compare embedding models and chunking strategies, and add feedback capture with privacy controls.

## References

- [Sentence Transformers embedding API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html)
- [Chroma Python collection API](https://docs.trychroma.com/reference/python/collection)
- [Chroma persistent client](https://docs.trychroma.com/reference/python/client)
- [Streamlit forms](https://docs.streamlit.io/develop/api-reference/execution-flow/st.form)
- [OpenAI Chat Completions API](https://developers.openai.com/api/reference/resources/chat)
