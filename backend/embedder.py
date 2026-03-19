from __future__ import annotations

import os
import re
from typing import Any, Dict, List

import fitz
from sentence_transformers import SentenceTransformer


class PDFEmbedder:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
        self.cache_folder = os.getenv("SENTENCE_TRANSFORMERS_HOME", "/app/model-cache")
        self.model: SentenceTransformer | None = None

    def load_model(self) -> SentenceTransformer:
        if self.model is None:
            self.model = SentenceTransformer(
                self.model_name,
                cache_folder=self.cache_folder,
                device="cpu",
                local_files_only=True,
            )
        return self.model

    def extract_text_from_pdf(self, file_bytes: bytes) -> str:
        if not file_bytes:
            raise ValueError("Received an empty PDF file.")

        try:
            with fitz.open(stream=file_bytes, filetype="pdf") as document:
                page_text = [page.get_text("text") for page in document]
        except Exception as exc:
            raise ValueError(f"Failed to read PDF content: {exc}") from exc

        text = re.sub(r"\s+", " ", " ".join(page_text)).strip()
        if not text:
            raise ValueError("No extractable text found in the PDF.")
        return text

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 500,
        overlap: int = 50,
    ) -> List[str]:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size.")

        chunks: List[str] = []
        step = chunk_size - overlap
        for start in range(0, len(cleaned), step):
            chunk = cleaned[start : start + chunk_size].strip()
            if chunk:
                chunks.append(chunk)
            if start + chunk_size >= len(cleaned):
                break
        return chunks

    def embed_chunks(self, chunks: List[str]) -> List[List[float]]:
        if not chunks:
            return []

        model = self.load_model()
        embeddings = model.encode(
            chunks,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def process_single_pdf(self, filename: str, file_bytes: bytes) -> List[Dict[str, Any]]:
        text = self.extract_text_from_pdf(file_bytes)
        chunks = self.chunk_text(text)
        embeddings = self.embed_chunks(chunks)

        return [
            {
                "filename": filename,
                "chunk": chunk,
                "embedding": embedding,
            }
            for chunk, embedding in zip(chunks, embeddings)
        ]

    def process_pdf_batch(self, pdf_files: List[dict]) -> List[dict]:
        records: List[dict] = []
        for pdf_file in pdf_files:
            filename = pdf_file.get("filename", "uploaded.pdf")
            content = pdf_file.get("content", b"")
            records.extend(self.process_single_pdf(filename, content))
        return records
