from __future__ import annotations

import json
import os
from typing import Dict, List

import google.generativeai as genai

from cache import RedisCache
from embedder import PDFEmbedder
from vectorstore import VectorStore


class RAGChain:
    SYSTEM_PROMPT = "You are a helpful assistant use pdf to answer. Answer based ONLY on the context below."

    def __init__(
        self,
        embedder: PDFEmbedder,
        vectorstore: VectorStore,
        cache: RedisCache,
        model_name: str | None = None,
    ) -> None:
        self.embedder = embedder
        self.vectorstore = vectorstore
        self.cache = cache
        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self._model = None
        self._configured_api_key: str | None = None

    def _get_model(self):
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key":
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        if self._model is None or self._configured_api_key != api_key:
            genai.configure(api_key=api_key)
            self._model = genai.GenerativeModel(self.model_name)
            self._configured_api_key = api_key

        return self._model

    @staticmethod
    def _build_prompt(user_question: str, source_chunks: List[str]) -> str:
        context = "\n\n---\n\n".join(source_chunks)
        return (
            f"System: {RAGChain.SYSTEM_PROMPT}\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{user_question}\n\n"
            "Answer:"
        )

    @staticmethod
    def _extract_response_text(response) -> str:
        direct_text = getattr(response, "text", None)
        if direct_text:
            return direct_text.strip()

        parts: List[str] = []
        for candidate in getattr(response, "candidates", []) or []:
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", []) or []:
                text = getattr(part, "text", None)
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()

    @staticmethod
    def _serialize_payload(answer: str, source_chunks: List[str]) -> str:
        return json.dumps(
            {
                "answer": answer,
                "source_chunks": source_chunks,
            }
        )

    @staticmethod
    def _deserialize_payload(payload: str) -> Dict[str, object] | None:
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return None

    def query(
        self,
        user_question: str,
        selected_filenames: List[str],
        top_k: int = 5,
    ) -> Dict[str, object]:
        if not user_question.strip():
            raise ValueError("Question cannot be empty.")
        if not selected_filenames:
            raise ValueError("Select at least one document before querying.")

        cache_key = self.cache.build_cache_key(user_question, selected_filenames)
        cached_payload = self.cache.get_cached_response(cache_key)
        if cached_payload:
            payload = self._deserialize_payload(cached_payload)
            if payload:
                return {
                    "answer": str(payload.get("answer", "")),
                    "source_chunks": list(payload.get("source_chunks", [])),
                    "cached": True,
                }
            return {"answer": cached_payload, "source_chunks": [], "cached": True}

        query_embedding = self.embedder.embed_chunks([user_question])[0]
        matches = self.vectorstore.similarity_search(
            query_embedding,
            top_k=top_k,
            filenames=selected_filenames,
        )
        source_chunks = [str(match["chunk_text"]) for match in matches]

        if not source_chunks:
            answer = "I could not find relevant information in the selected PDFs."
            self.cache.set_cached_response(
                cache_key,
                self._serialize_payload(answer, source_chunks),
                selected_filenames,
            )
            return {"answer": answer, "source_chunks": source_chunks, "cached": False}

        prompt = self._build_prompt(user_question, source_chunks)
        response = self._get_model().generate_content(prompt)
        answer = self._extract_response_text(response) or (
            "I could not generate an answer from the selected context."
        )

        self.cache.set_cached_response(
            cache_key,
            self._serialize_payload(answer, source_chunks),
            selected_filenames,
        )
        return {"answer": answer, "source_chunks": source_chunks, "cached": False}
