# HR Policy & Compliance ChatBot

A Retrieval-Augmented Generation (RAG) chatbot that answers employee questions about company HR policies using OpenAI GPT-4o and ChromaDB.

## Features

- **RAG pipeline** — answers grounded strictly in your HR policy documents, never hallucinated
- **Multi-turn conversation** — remembers context across the last 10 exchanges
- **Source citations** — every answer links back to the source document and excerpt
- **Document ingestion** — supports `.txt` and `.docx` files via folder scan or direct upload
- **Chat UI** — clean browser-based interface served from the same FastAPI server
- **REST API** — full CRUD for documents + chat endpoint, Swagger UI at `/docs`

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | OpenAI GPT-4o via `langchain-openai` |
| Embeddings | `all-MiniLM-L6-v2` (local, via `sentence-transformers`) |
| Vector store | ChromaDB (local persistence) |
| RAG framework | LangChain LCEL |
| API | FastAPI + Uvicorn |
| Frontend | Vanilla HTML/CSS/JS (single file) |

## Project Structure

```
hr-policy-chatbot/
├── app/
│   ├── main.py              # FastAPI app and all routes
│   ├── config.py            # Settings loaded from .env
│   ├── ingestion/
│   │   ├── loader.py        # Load .txt / .docx files
│   │   └── embedder.py      # Chunk → embed → store in ChromaDB
│   ├── retrieval/
│   │   └── retriever.py     # MMR similarity search
│   └── chat/
│       └── chain.py         # LCEL RAG chain with conversation history
├── data/policies/           # Drop HR policy documents here
├── static/
│   └── index.html           # Chat UI
├── tests/                   # 25 unit + integration tests
├── requirements.txt
├── .env.example
└── start.ps1                # Windows startup script
```

## Getting Started

### 1. Clone and set up

```bash
git clone https://github.com/njitra-bot/hr-policy-chatbot.git
cd hr-policy-chatbot
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and set your OpenAI API key:

```
OPENAI_API_KEY=sk-...
```

### 3. Add HR policy documents

Drop `.txt` or `.docx` files into `data/policies/`. Two sample policies are included to get started.

### 4. Start the server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Ingest documents

```bash
curl -X POST http://localhost:8000/api/ingest/directory
```

### 6. Open the chat UI

Visit **http://localhost:8000** in your browser.

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Chat UI |
| `GET` | `/health` | Health check |
| `POST` | `/api/chat` | Send a message, receive answer + sources |
| `POST` | `/api/ingest/directory` | Ingest all docs from `data/policies/` |
| `POST` | `/api/ingest/upload` | Upload `.txt`/`.docx` files directly |
| `GET` | `/api/documents` | List all indexed documents |
| `DELETE` | `/api/documents/{name}` | Remove a document from the index |

Interactive API docs: **http://localhost:8000/docs**

### Chat request/response

```json
// POST /api/chat
{ "message": "How many days of annual leave do I get?" }

// Response
{
  "answer": "You are entitled to 20 days of paid annual leave per calendar year.",
  "sources": [
    {
      "source": "sample_leave_policy.txt",
      "excerpt": "Employees are entitled to 20 days of paid annual leave..."
    }
  ]
}
```

## Running Tests

```bash
OPENAI_API_KEY=test-key pytest tests/ -v
```

All external services (OpenAI, ChromaDB, HuggingFace) are mocked — no real API calls needed.

## Configuration

All settings are controlled via `.env`:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | Required. Your OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o` | OpenAI model to use |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local HuggingFace embedding model |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |
| `POLICIES_DIR` | `./data/policies` | HR document directory |
| `CHUNK_SIZE` | `1000` | Characters per document chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
