import io
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import main


def make_pdf(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(600, 800)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }),
        }),
    })
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 40 740 Td ({text}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = stream
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def model_reply(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    if request.url.path == "/v1/embeddings":
        assert payload["model"] == main.EMBEDDING_MODEL_NAME
        data = []
        for index, text in enumerate(payload["input"]):
            marker = text.split()[0]
            if marker != "MISSING":
                vector = {"NEGATIVE": [-1, 0], "ZERO": [0, 0], "OTHERDIM": [1, 0, 0]}.get(marker, [1, 0])
                data.append({"object": "embedding", "index": index, "embedding": vector})
        return httpx.Response(200, json={"object": "list", "data": data[::-1], "model": payload["model"]})

    assert request.url.path == "/v1/chat/completions"
    assert payload["model"] == main.LLM_MODEL_NAME
    return httpx.Response(200, json={
        "id": "stub",
        "object": "chat.completion",
        "created": 1,
        "model": payload["model"],
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": payload["messages"][-1]["content"]},
        }],
    })


@unittest.skipUnless(
    os.getenv("RAG_TEST_DATABASE_URL") and os.getenv("RAG_TEST_MINIO_ENDPOINT"),
    "Set RAG_TEST_DATABASE_URL and RAG_TEST_MINIO_ENDPOINT for isolated storage tests",
)
class StorageIntegrationTest(unittest.TestCase):
    def count_rows(self, storage):
        with storage.connect() as conn:
            return conn.execute(
                "SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM document_chunks)"
            ).fetchone()

    def upload(self, client, filename, pdf):
        return client.post("/uploads", files={"file": (filename, pdf, "application/pdf")})

    def test_pdf_storage_search_and_restart(self):
        config = {
            "DATABASE_URL": os.environ["RAG_TEST_DATABASE_URL"],
            "MINIO_ENDPOINT": os.environ["RAG_TEST_MINIO_ENDPOINT"],
            "MINIO_ROOT_USER": os.environ["RAG_TEST_MINIO_USER"],
            "MINIO_ROOT_PASSWORD": os.environ["RAG_TEST_MINIO_PASSWORD"],
            "MINIO_SECURE": "false",
            "MINIO_BUCKET": f"rag-test-{uuid4().hex}",
            "MAAS_API_KEY": "integration-test-placeholder",
        }
        model_http = SimpleNamespace(Client=lambda **_: httpx.Client(transport=httpx.MockTransport(model_reply)))
        with patch.dict(os.environ, config), patch.object(main, "httpx", model_http):
            self.exercise_storage()

    def exercise_storage(self):
        pdfs = {
            "negative.pdf": make_pdf("NEGATIVE This document is intentionally least related to the question."),
            "ranked.pdf": make_pdf("POSITIVE " + "matching " * 189 + "ZERO " + "other " * 39),
            "other-dimension.pdf": make_pdf("OTHERDIM This document uses a different embedding dimension."),
        }
        question = {"question": "Which passages match?", "topK": 1}
        with TestClient(main.app) as client:
            storage = main.app.state.storage
            self.assertEqual(self.count_rows(storage), (0, 0), "Use a fresh integration test database")
            self.assertEqual(client.post("/answer", json=question).status_code, 400)

            totals = [1, 3, 4]
            for (filename, pdf), total in zip(pdfs.items(), totals, strict=True):
                response = self.upload(client, filename, pdf)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["total_vectors_stored"], total)
                self.assertEqual(response.json()["filename"], filename)

            with self.assertLogs("main", level="ERROR"):
                missing = make_pdf("MISSING The model returns no embeddings for this document.")
                self.assertEqual(self.upload(client, "missing.pdf", missing).status_code, 502)

            with patch.object(storage, "bucket", f"missing-{uuid4().hex}"), self.assertLogs(level="ERROR"):
                self.assertEqual(self.upload(client, "minio-failure.pdf", pdfs["ranked.pdf"]).status_code, 503)

            self.assertEqual(self.count_rows(storage), (3, 4))
            with storage.connect() as conn:
                objects = dict(conn.execute("SELECT filename, object_key FROM documents").fetchall())
            for filename, key in objects.items():
                response = storage.objects.get_object(storage.bucket, key)
                try:
                    self.assertEqual(response.read(), pdfs[filename])
                finally:
                    response.close()
                    response.release_conn()
            self.assertEqual(len(list(storage.objects.list_objects(storage.bucket, recursive=True))), 3)

        with TestClient(main.app) as client:
            self.assertIsNot(storage, main.app.state.storage)
            response = client.post("/answer", json=question)
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            self.assertEqual(len(result["sources"]), 1)
            self.assertEqual(result["sources"][0]["source"], "ranked.pdf")
            self.assertTrue(result["sources"][0]["excerpt"].startswith("POSITIVE"))
            self.assertIn("[Source: ranked.pdf | Relevance: 1.00]", result["answer"])
            self.assertNotIn("negative.pdf", result["answer"])

            response = client.post("/answer", json={**question, "topK": 20})
            self.assertEqual(response.status_code, 200, response.text)
            ranked = response.json()["sources"]
            self.assertEqual([item["rank"] for item in ranked], [1, 2, 3])
            self.assertEqual([item["score"] for item in ranked], [1, 0, -1])
            self.assertTrue(ranked[1]["excerpt"].startswith("ZERO"))
            self.assertEqual(client.post("/answer", json={**question, "topK": 21}).status_code, 422)
