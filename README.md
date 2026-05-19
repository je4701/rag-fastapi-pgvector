# RAG API

A REST API built with **FastAPI** and **LangChain** that uses **PostgreSQL + pgvector** as the vector store for Retrieval-Augmented Generation (RAG).

## Tech Stack

- **FastAPI** — REST API framework
- **LangChain** — RAG pipeline (LCEL)
- **PostgreSQL + pgvector** — Vector database for semantic search
- **OpenAI** — Embeddings (`text-embedding-3-small`) and chat (`gpt-4o-mini`)

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up PostgreSQL with pgvector

Using Docker:

```bash
docker run -d \
  --name pgvector \
  -e POSTGRES_PASSWORD=password \
  -e POSTGRES_DB=ragdb \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

### 3. Set environment variables

```bash
export OPENAI_API_KEY=sk-...
export DATABASE_URL=postgresql+psycopg://postgres:password@localhost:5432/ragdb
```

### 4. Run the API

```bash
uvicorn main:app --reload
```

API docs available at: http://localhost:8000/docs

## Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/documents` | Add documents to the vector store |
| POST | `/query` | Ask a question and get an AI answer |

## Example Usage

### Add documents

```bash
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"texts": ["FastAPI is a modern Python web framework.", "PostgreSQL is a powerful relational database."]}'
```

### Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is FastAPI?"}'
```
