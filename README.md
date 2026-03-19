# 📄 Chat with your PDFs — RAG Application

> Upload multiple PDFs, embed them into a vector database, and chat with Gemini AI about their contents — fully containerized with Docker.

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?style=flat-square&logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker)
![pgvector](https://img.shields.io/badge/pgvector-PostgreSQL%2016-336791?style=flat-square&logo=postgresql)
![Redis](https://img.shields.io/badge/Redis-7--alpine-DC382D?style=flat-square&logo=redis)
![Gemini](https://img.shields.io/badge/Gemini-2.5%20Flash-4285F4?style=flat-square&logo=google)
![CPU](https://img.shields.io/badge/Embeddings-CPU%20Only-green?style=flat-square)

---

## 📖 Overview

This application lets you upload one or more PDF files and ask natural-language questions about them.

- Uses **sentence-transformers** (`all-MiniLM-L6-v2`) to embed document chunks — **CPU only, no GPU needed**
- Stores vectors in a **pgvector** PostgreSQL database with IVFFlat indexing
- Caches answers in **Redis** (1-hour TTL) so identical queries return instantly
- Generates responses using **Google Gemini 1.5 Flash** (free-tier friendly)
- Frontend is a clean **Streamlit** chat UI
- Every service runs via a single **Docker Compose** command

---

## ✨ Features

- Multi-PDF upload with parallel batch processing
- CPU-only embeddings (~80 MB model, no CUDA required)
- Semantic similarity search via pgvector cosine distance (`<=>`)
- Redis response caching with MD5-keyed lookup
- Select which PDFs to query per conversation turn
- Source chunk viewer — see exactly what passages Gemini used
- Cache hit badge shown in UI for instant responses
- Starter prompts: Summarize, Key points, List topics, Main conclusions
- Full Docker Compose setup — one command to run everything

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU) |
| Vector DB | pgvector on PostgreSQL 16 with IVFFlat index |
| Cache | Redis 7 (alpine) |
| LLM | Google Gemini 2.5 Flash |
| Backend | FastAPI (async) |
| Frontend | Streamlit |
| PDF parsing | PyMuPDF (fitz) |
| Containerization | Docker Compose |

---

## 🏗 Architecture

**Upload flow:**
```
PDF Upload → FastAPI /upload → PDFEmbedder (chunk + embed) → pgvector DB
```

**Query flow:**
```
User Question → Redis cache check → Embed query → pgvector similarity search → Gemini 2.5 Flash → Redis cache store → Answer
```

> A **cache hit** short-circuits the query flow — no embedding or Gemini call is made if the same question was asked about the same files within the last hour.

---

## 📁 Project Structure

```
rag-app/
├── docker-compose.yml          # All 4 services: postgres, redis, backend, streamlit
├── .env                        # API keys + DB credentials (never commit this)
├── init.sql                    # pgvector extension + documents table + IVFFlat index
│
├── backend/
│   ├── Dockerfile              # CPU-only torch wheel, pre-downloads embedding model
│   ├── requirements.txt
│   ├── main.py                 # FastAPI routes: /upload /query /documents /health
│   ├── embedder.py             # PDFEmbedder: extract → chunk → embed (batch)
│   ├── vectorstore.py          # VectorStore: insert, similarity_search, delete
│   ├── cache.py                # RedisCache: MD5 key, TTL, invalidation
│   └── rag_chain.py            # RAGChain: cache → embed → retrieve → Gemini → cache
│
└── streamlit_app/
    ├── Dockerfile
    ├── requirements.txt
    └── app.py                  # Chat UI + PDF manager sidebar
```

---

## ✅ Prerequisites

- **Docker Desktop 24+** (or Docker Engine + Compose plugin)
- **Google Gemini API key** — get one free at [aistudio.google.com](https://aistudio.google.com)
- 4 GB RAM minimum (8 GB recommended for large PDFs)
- No GPU required

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/rag-app.git
cd rag-app
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Open .env and fill in your values
```

| Variable | Example | Description |
|---|---|---|
| `GEMINI_API_KEY` | `AIza...` | Google AI Studio API key |
| `POSTGRES_USER` | `raguser` | Database username |
| `POSTGRES_PASSWORD` | `ragpass` | Database password |
| `POSTGRES_DB` | `ragdb` | Database name |
| `DATABASE_URL` | `postgresql://raguser:ragpass@postgres:5432/ragdb` | Full connection string |
| `REDIS_URL` | `redis://redis:6379/0` | Redis connection |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace model ID |

> ⚠️ Never commit your `.env` file. Add it to `.gitignore` before your first commit.

### 3. Build and start all services

```bash
docker compose up --build
```

> The embedding model is downloaded and baked into the Docker image during build time (~2 min first run). It won't re-download on subsequent container restarts.

### 4. Open the app

| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| FastAPI Swagger docs | http://localhost:8000/docs |

---

## 🔌 API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check — returns `{"status": "ok"}` |
| `POST` | `/upload` | Upload one or more PDFs. Extracts, chunks, embeds, inserts to pgvector. Returns filenames and chunk count. |
| `GET` | `/documents` | List all document filenames stored in the vector DB. |
| `POST` | `/query` | Body: `{question, filenames[]}`. Returns answer, source chunks, and cache status. |
| `DELETE` | `/document/{filename}` | Removes all chunks from pgvector and invalidates Redis cache keys. |

---

## 🐳 Docker Services

| Service | Image | Port | Purpose |
|---|---|---|---|
| `postgres` | `pgvector/pgvector:pg16` | 5432 | Vector DB with IVFFlat index |
| `redis` | `redis:7-alpine` | 6379 | Response cache, MD5-keyed, 1h TTL |
| `backend` | `./backend` | 8000 | FastAPI — embed, retrieve, Gemini |
| `streamlit` | `./streamlit_app` | 8501 | Chat UI with PDF manager |

### Useful commands

```bash
# Start all services in background
docker compose up -d

# View logs for a specific service
docker compose logs -f backend

# Rebuild only the backend after code changes
docker compose up --build backend

# Stop all containers
docker compose down

# Wipe all data (volumes) and start fresh
docker compose down -v
```

---

## ⚙️ How It Works

### PDF Ingestion Pipeline

1. **Extract** — PyMuPDF reads raw text from each PDF page
2. **Chunk** — text split into 500-character windows with 50-char overlap
3. **Embed** — SentenceTransformer encodes chunks into 384-dim float vectors
4. **Insert** — vectors batch-inserted into pgvector via `executemany`

### Query & Answer Pipeline

1. **Cache lookup** — MD5(question + filenames) checked in Redis
2. **Embed query** — question encoded to a 384-dim vector
3. **Retrieve** — top-5 nearest chunks via cosine distance `<=>`
4. **Prompt** — retrieved chunks injected as context into Gemini system prompt
5. **Answer** — Gemini 2.5 Flash generates response, stored in Redis (TTL 1h)

---

## 🖥 UI Features

- **Multi-file uploader** — accepts multiple PDFs at once
- **Sidebar document manager** — lists uploaded PDFs, checkboxes to select which to query, delete per file
- **Chat interface** — persistent session state with role-differentiated messages
- **Source chunks expander** — shows the exact retrieved passages used to generate the answer
- **Cache badge** — ⚡ indicator shown when response was served from Redis
- **Starter prompts** — one-click buttons: Summarize, Key points, List topics, Main conclusions

---

## 🔧 Configuration

**Chunk size** — edit in `backend/embedder.py`:
```python
chunk_size = 500   # characters per chunk
overlap    = 50    # character overlap between chunks
```

**Top-K retrieval** — edit in `backend/vectorstore.py`:
```python
top_k = 5   # number of chunks retrieved per query
```

**Cache TTL** — edit in `backend/cache.py`:
```python
TTL = 3600   # seconds (1 hour)
```

---

## 🔧 Troubleshooting

**Backend fails to connect to Postgres on startup**
Postgres needs a few seconds to initialize. The backend has a retry loop built in. If it still fails, run:
```bash
docker compose restart backend
```

**Embedding model not found / download fails**
The model downloads during `docker build`. Ensure internet access is available during the build step. The model is cached in the Docker layer and won't re-download afterwards.

**torch CUDA warnings in logs**
The Dockerfile installs the CPU-only torch wheel. CUDA warnings are harmless and don't affect functionality.

**Gemini API quota exceeded**
The free tier allows ~15 requests/minute. Redis caching reduces this significantly — identical questions within the TTL window don't re-call Gemini.

**pgvector extension not found**
Ensure `init.sql` is mounted correctly in `docker-compose.yml` under the postgres volumes section. The extension is created automatically on first container start.

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

```bash
# Fork → clone → create a branch
git checkout -b feature/your-feature-name

# Commit your changes
git commit -m "feat: describe your change"

# Push and open a pull request
git push origin feature/your-feature-name
```

---

## 📝 License

MIT License — see [LICENSE](LICENSE) for details. Free to use, modify, and distribute.

---

<div align="center">

Built with 🤗 HuggingFace · ✨ Gemini · 🗄 pgvector · ⚡ Redis · 🐳 Docker

[Get Gemini API Key](https://aistudio.google.com) · [Embedding Model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [pgvector](https://github.com/pgvector/pgvector)

</div>
