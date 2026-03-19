from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Dict, List, Optional

import psycopg2


class VectorStore:
    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = database_url or os.getenv("DATABASE_URL", "")
        if not self.database_url:
            raise ValueError("DATABASE_URL is not configured.")

    @contextmanager
    def _get_connection(self):
        connection = psycopg2.connect(self.database_url)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _vector_literal(values: List[float]) -> str:
        return "[" + ",".join(f"{float(value):.8f}" for value in values) + "]"

    def insert_chunks(self, records: List[dict]) -> None:
        if not records:
            return

        rows = [
            (
                record["filename"],
                record["chunk"],
                self._vector_literal(record["embedding"]),
            )
            for record in records
        ]

        query = """
            INSERT INTO documents (filename, chunk_text, embedding)
            VALUES (%s, %s, %s::vector)
        """

        with self._get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(query, rows)

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filenames: Optional[List[str]] = None,
    ) -> List[Dict[str, object]]:
        embedding_literal = self._vector_literal(query_embedding)
        params: List[object] = [embedding_literal]
        filter_sql = ""

        if filenames:
            filter_sql = "WHERE filename = ANY(%s)"
            params.append(filenames)

        query = f"""
            SELECT filename, chunk_text, embedding <=> %s::vector AS distance
            FROM documents
            {filter_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        params.extend([embedding_literal, top_k])

        with self._get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, params)
                rows = cursor.fetchall()

        return [
            {
                "filename": row[0],
                "chunk_text": row[1],
                "distance": float(row[2]),
            }
            for row in rows
        ]

    def delete_by_filename(self, filename: str) -> int:
        query = "DELETE FROM documents WHERE filename = %s"
        with self._get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (filename,))
                return cursor.rowcount

    def list_documents(self) -> List[str]:
        query = "SELECT DISTINCT filename FROM documents ORDER BY filename"
        with self._get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query)
                rows = cursor.fetchall()
        return [row[0] for row in rows]
