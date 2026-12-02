# PDF RAG API

Run these commands from `api` in PowerShell. If `.env` is missing, copy `.env.example` to `.env` and set the PostgreSQL and MinIO credentials. Match `DATABASE_URL` to the PostgreSQL credentials and published port. If an existing PostgreSQL volume is already initialized, use its current credentials. Set `MAAS_API_KEY` to the key for the existing MaaS services.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker compose up -d --wait
.\.venv\Scripts\python.exe main.py
```

The API listens at `http://127.0.0.1:8080`. Compose publishes PostgreSQL on `5431`, the MinIO API on `9000`, and the MinIO console on `9001` by default. The API creates the tables, enables pgvector, and creates the configured MinIO bucket at startup. Scanned PDFs still require Poppler and Tesseract on the API host.

- `POST /uploads` takes a multipart `file`. The original PDF is kept in MinIO. PostgreSQL links its object key and filename to the extracted passages and their vectors. Failed indexing returns an error without publishing the document in the search index.
- `POST /answer` takes `{ "question": "...", "topK": 3 }`. PostgreSQL ranks passages by cosine similarity and the existing language model answers using the selected excerpts. `topK` accepts integers from 1 to 20.

Uploads now survive API restarts. PDFs indexed by the previous in-memory version need to be uploaded again. Search compares embeddings with the same model name and dimensions as the query. If the embedding model changes, re-upload the documents for that model. The API can start while the models are offline. Uploading and answering require the corresponding model services.

To run the storage integration test, start a separate Compose project with a fresh database and unused host ports. Set `RAG_TEST_DATABASE_URL`, `RAG_TEST_MINIO_ENDPOINT`, `RAG_TEST_MINIO_USER`, and `RAG_TEST_MINIO_PASSWORD` to its connection settings. The test writes real PDF objects and rows to that stack while stubbing the model HTTP calls.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
