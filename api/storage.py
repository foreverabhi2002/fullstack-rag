import io
import logging
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import psycopg
from minio import Minio
from minio.error import MinioException, S3Error
from pgvector.psycopg import register_vector
from urllib3 import PoolManager, Retry, Timeout
from urllib3.exceptions import HTTPError

logger = logging.getLogger(__name__)
OBJECT_STORE_ERRORS = (MinioException, HTTPError, OSError)


class StorageError(RuntimeError):
    pass


class RagStorage:
    def __init__(self, database_url: str, objects: Minio, bucket: str):
        self.database_url = database_url
        self.objects = objects
        self.bucket = bucket

    @classmethod
    def from_env(cls):
        return cls(
            os.environ["DATABASE_URL"],
            Minio(
                os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000"),
                access_key=os.environ["MINIO_ROOT_USER"],
                secret_key=os.environ["MINIO_ROOT_PASSWORD"],
                secure=os.getenv("MINIO_SECURE", "false").lower() == "true",
                http_client=PoolManager(
                    timeout=Timeout(connect=5, read=30),
                    retries=Retry(total=2, connect=2, read=0),
                ),
            ),
            os.getenv("MINIO_BUCKET", "rag-pdfs"),
        )

    def connect(self):
        return psycopg.connect(
            self.database_url, connect_timeout=5, options="-c statement_timeout=30000"
        )

    def initialize(self):
        schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext('fullstack-rag schema'))")
            conn.execute(schema)

        if not self.objects.bucket_exists(self.bucket):
            try:
                self.objects.make_bucket(self.bucket)
            except S3Error as exc:
                if exc.code != "BucketAlreadyOwnedByYou":
                    raise

    def add_document(
        self,
        filename: str,
        pdf_bytes: bytes,
        chunks: list[str],
        embeddings: list[np.ndarray],
        model: str,
    ) -> int:
        document_id = uuid4()
        object_key = f"pdfs/{document_id}.pdf"
        object_uploaded = False
        try:
            with self.connect() as conn:
                register_vector(conn)
                conn.execute(
                    """
                    INSERT INTO documents (id, filename, object_key, embedding_model)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (document_id, filename, object_key, model),
                )
                with conn.cursor() as cursor:
                    cursor.executemany(
                        """
                        INSERT INTO document_chunks (document_id, content, embedding)
                        VALUES (%s, %s, %s)
                        """,
                        (
                            (document_id, chunk, vector)
                            for chunk, vector in zip(chunks, embeddings, strict=True)
                        ),
                    )
                total = conn.execute("SELECT count(*) FROM document_chunks").fetchone()[0]
                # Publish the PDF before committing the rows that reference it.
                self.objects.put_object(
                    self.bucket, object_key, io.BytesIO(pdf_bytes), len(pdf_bytes),
                    content_type="application/pdf",
                )
                object_uploaded = True
            return total
        except OBJECT_STORE_ERRORS as exc:
            # A failed upload can still have reached MinIO. The database transaction rolled back.
            try:
                self.objects.remove_object(self.bucket, object_key)
            except OBJECT_STORE_ERRORS:
                logger.exception("Could not clean up PDF object %s", object_key)
            raise StorageError("PDF storage failed.") from exc
        except psycopg.Error as exc:
            if object_uploaded:
                # A lost commit acknowledgment is ambiguous. Preserve the referenced object.
                logger.error("Database commit failed after storing PDF object %s; check for an orphan", object_key)
            raise StorageError("Document indexing failed.") from exc

    def has_documents(self, model: str) -> bool:
        try:
            with self.connect() as conn:
                return conn.execute(
                    "SELECT EXISTS (SELECT 1 FROM documents WHERE embedding_model = %s)",
                    (model,),
                ).fetchone()[0]
        except psycopg.Error as exc:
            raise StorageError("Could not check the document index.") from exc

    def search(self, embedding: np.ndarray, model: str, top_k: int) -> list[tuple[str, str, float]]:
        try:
            with self.connect() as conn:
                register_vector(conn)
                # Zero vectors yielded a score of 0 in the original Python search.
                return conn.execute(
                    """
                    SELECT d.filename, c.content,
                           COALESCE(NULLIF(1 - (c.embedding <=> %s), 'NaN'::float8), 0) AS score
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE d.embedding_model = %s AND vector_dims(c.embedding) = %s
                    ORDER BY score DESC, c.id
                    LIMIT %s
                    """,
                    (embedding, model, embedding.size, top_k),
                ).fetchall()
        except psycopg.Error as exc:
            raise StorageError("Could not search the document index.") from exc
