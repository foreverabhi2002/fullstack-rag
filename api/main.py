import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
import pytesseract
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pdf2image import convert_from_bytes
from pydantic import BaseModel, Field
from pypdf import PdfReader

from storage import RagStorage, StorageError

load_dotenv(Path(__file__).with_name(".env"))
logger = logging.getLogger(__name__)

LLM_BASE_URL = "https://192.168.213.11:30443/v1"
EMBEDDING_BASE_URL = "https://192.168.213.11:8955/v1"

LLM_MODEL_NAME = "gpt-oss-120b-ready-api"
EMBEDDING_MODEL_NAME = "nomic-ai-nomic-embed-text-v2-moe-api-49e734c8"


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage = RagStorage.from_env()
    await run_in_threadpool(storage.initialize)
    app.state.storage = storage

    api_key = os.getenv("MAAS_API_KEY")
    with httpx.Client(verify=False, timeout=60.0) as http_client:
        app.state.llm_client = (
            OpenAI(base_url=LLM_BASE_URL, api_key=api_key, http_client=http_client) if api_key else None
        )
        app.state.embed_client = (
            OpenAI(base_url=EMBEDDING_BASE_URL, api_key=api_key, http_client=http_client) if api_key else None
        )
        yield


app = FastAPI(title="Local MaaS PDF RAG Server", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows requests from your local React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnswerRequest(BaseModel):
    question: str
    topK: int = Field(default=3, ge=1, le=20)


# ==========================================
# Helper Functions
# ==========================================
def chunk_text(text: str, chunk_size: int = 220, overlap: int = 30) -> list[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def extract_text_with_ocr(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    full_text = []

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if len(text.strip()) < 30:
            images = convert_from_bytes(
                pdf_bytes, first_page=page_num + 1, last_page=page_num + 1
            )
            ocr_text = "".join(pytesseract.image_to_string(img) for img in images)
            full_text.append(ocr_text)
        else:
            full_text.append(text)

    return "\n".join(full_text)


def get_embeddings(client: OpenAI, texts: list[str]) -> list[np.ndarray]:
    """Calls your local MaaS embedding endpoint."""
    response = client.embeddings.create(
        model=EMBEDDING_MODEL_NAME,
        input=texts,
    )
    ordered = sorted(response.data, key=lambda item: item.index)
    if [item.index for item in ordered] != list(range(len(texts))):
        raise ValueError("The embedding model returned an unexpected set of indexes.")

    vectors = [np.asarray(item.embedding, dtype=np.float32) for item in ordered]
    first = vectors[0]
    if first.ndim != 1 or not 1 <= first.size <= 16_000 or any(
        vector.shape != first.shape or not np.isfinite(vector).all() for vector in vectors
    ):
        raise ValueError("The embedding model returned invalid vectors.")
    return vectors


# ==========================================
# API Endpoints
# ==========================================
@app.post("/uploads")
def upload_pdf(request: Request, file: UploadFile = File(...)):
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = file.file.read()

    try:
        extracted_text = extract_text_with_ocr(pdf_bytes)
    except Exception as e:
        logger.exception("PDF/OCR extraction failed")
        raise HTTPException(status_code=500, detail="PDF/OCR extraction failed.") from e

    if not extracted_text.strip():
        raise HTTPException(status_code=422, detail="No readable text found in PDF.")

    chunks = chunk_text(extracted_text)

    embed_client = request.app.state.embed_client
    if embed_client is None:
        raise HTTPException(status_code=503, detail="The embedding service is not configured.")
    try:
        embeddings = get_embeddings(embed_client, chunks)
    except Exception as e:
        logger.exception("Could not embed the uploaded document")
        raise HTTPException(status_code=502, detail="The embedding model could not process the document.") from e

    storage: RagStorage = request.app.state.storage
    try:
        total = storage.add_document(filename, pdf_bytes, chunks, embeddings, EMBEDDING_MODEL_NAME)
    except StorageError as e:
        logger.exception("Could not store the uploaded document")
        raise HTTPException(status_code=503, detail=str(e)) from e

    return {
        "filename": filename,
        "chunks_embedded": len(chunks),
        "total_vectors_stored": total,
        "chunks": chunks,
    }


@app.post("/answer")
def generate_answer(request: Request, payload: AnswerRequest):
    storage: RagStorage = request.app.state.storage
    try:
        has_documents = storage.has_documents(EMBEDDING_MODEL_NAME)
    except StorageError as e:
        logger.exception("Could not check the document index")
        raise HTTPException(status_code=503, detail=str(e)) from e
    if not has_documents:
        raise HTTPException(
            status_code=400, detail="No documents indexed. Upload a PDF via /uploads first."
        )

    embed_client = request.app.state.embed_client
    llm_client = request.app.state.llm_client
    if embed_client is None or llm_client is None:
        raise HTTPException(status_code=503, detail="The model services are not configured.")
    try:
        question_embedding = get_embeddings(embed_client, [payload.question])[0]
    except Exception as e:
        logger.exception("Could not embed the question")
        raise HTTPException(status_code=502, detail="The embedding model could not process the question.") from e

    try:
        top_matches = storage.search(question_embedding, EMBEDDING_MODEL_NAME, payload.topK)
    except StorageError as e:
        logger.exception("Could not find relevant document chunks")
        raise HTTPException(status_code=503, detail=str(e)) from e
    if not top_matches:
        raise HTTPException(
            status_code=400,
            detail="No compatible documents indexed. Re-upload PDFs with the current embedding model.",
        )

    context_blocks = [
        f"[Source: {filename} | Relevance: {score:.2f}]\n{excerpt}"
        for filename, excerpt, score in top_matches
    ]
    context_str = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a precise document assistant. Answer the user's question using ONLY "
        "the provided context excerpts. If the answer is not contained in the context, "
        "state that you do not have enough information."
    )

    user_prompt = f"Context:\n{context_str}\n\nQuestion: {payload.question}"

    try:
        completion = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        generated_answer = completion.choices[0].message.content
    except Exception as e:
        logger.exception("Could not generate the answer")
        raise HTTPException(status_code=502, detail="The language model could not generate an answer.") from e

    return {
        "question": payload.question,
        "answer": generated_answer,
        "sources": [
            {
                "rank": idx + 1,
                "source": filename,
                "score": round(score, 4),
                "excerpt": excerpt,
            }
            for idx, (filename, excerpt, score) in enumerate(top_matches)
        ],
    }


if __name__ == "__main__":
    import uvicorn
    # Running on port 8080 so it doesn't collide if your MaaS runs on port 8000
    uvicorn.run("main:app", host="127.0.0.1", port=8080, reload=True)
