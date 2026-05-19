from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag import add_documents, query

app = FastAPI(title="RAG API", description="RAG pipeline powered by LangChain + PostgreSQL (pgvector)")


class DocumentRequest(BaseModel):
    texts: list[str]


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents")
def upload_documents(request: DocumentRequest):
    count = add_documents(request.texts)
    return {"message": f"Added {count} chunks to the vector store"}


@app.post("/query", response_model=QueryResponse)
def ask(request: QueryRequest):
    try:
        answer = query(request.question)
        return QueryResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
