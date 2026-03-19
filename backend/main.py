from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from cache import RedisCache
from embedder import PDFEmbedder
from rag_chain import RAGChain
from vectorstore import VectorStore


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    filenames: List[str] = Field(default_factory=list)


def build_allowed_origins() -> List[str]:
    return [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://streamlit:8501",
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    embedder = PDFEmbedder()
    vectorstore = VectorStore()
    cache = RedisCache()
    rag_chain = RAGChain(embedder, vectorstore, cache)
    max_workers = max(2, min(4, os.cpu_count() or 4))
    executor = ThreadPoolExecutor(max_workers=max_workers)

    await asyncio.to_thread(embedder.load_model)

    app.state.embedder = embedder
    app.state.vectorstore = vectorstore
    app.state.cache = cache
    app.state.rag_chain = rag_chain
    app.state.executor = executor

    yield

    executor.shutdown(wait=True)


app = FastAPI(title="RAG ADChat Backend", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=build_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def process_upload_file(upload: UploadFile) -> List[dict]:
    filename = upload.filename or "uploaded.pdf"
    content = await upload.read()
    if not content:
        raise ValueError(f"{filename}: file is empty.")
    if not filename.lower().endswith(".pdf"):
        raise ValueError(f"{filename}: only PDF files are supported.")

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        app.state.executor,
        app.state.embedder.process_single_pdf,
        filename,
        content,
    )


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    try:
        if not files:
            raise HTTPException(status_code=400, detail="No files were provided.")

        results = await asyncio.gather(
            *(process_upload_file(file) for file in files),
            return_exceptions=True,
        )

        errors = [str(result) for result in results if isinstance(result, Exception)]
        if errors:
            raise HTTPException(status_code=400, detail=" | ".join(errors))

        records = [record for batch in results for record in batch]
        if not records:
            raise HTTPException(
                status_code=400,
                detail="No text chunks could be extracted from the uploaded PDFs.",
            )

        filenames = sorted({record["filename"] for record in records})
        await asyncio.gather(
            *(
                asyncio.to_thread(app.state.vectorstore.delete_by_filename, filename)
                for filename in filenames
            ),
            *(
                asyncio.to_thread(app.state.cache.invalidate_by_filename, filename)
                for filename in filenames
            ),
        )
        await asyncio.to_thread(app.state.vectorstore.insert_chunks, records)

        return {"uploaded": filenames, "total_chunks": len(records)}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc


@app.get("/documents")
async def get_documents():
    try:
        documents = await asyncio.to_thread(app.state.vectorstore.list_documents)
        return {"documents": documents}
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch documents: {exc}",
        ) from exc


@app.post("/query")
async def query_documents(request: QueryRequest):
    try:
        if not request.filenames:
            raise HTTPException(
                status_code=400,
                detail="At least one filename must be selected.",
            )

        result = await asyncio.to_thread(
            app.state.rag_chain.query,
            request.question,
            request.filenames,
        )
        return result
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc


@app.delete("/document/{filename:path}")
async def delete_document(filename: str):
    try:
        deleted_rows = await asyncio.to_thread(
            app.state.vectorstore.delete_by_filename,
            filename,
        )
        await asyncio.to_thread(app.state.cache.invalidate_by_filename, filename)

        if deleted_rows == 0:
            raise HTTPException(status_code=404, detail="Document not found.")

        return {"deleted": filename}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete document: {exc}",
        ) from exc
