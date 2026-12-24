import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

load_dotenv(override=True)

from app.database import (
    add_interaction,
    add_knowledge_gap,
    add_message,
    create_document,
    delete_document,
    get_analytics,
    get_connection,
    get_document,
    get_recent_history,
    init_db,
    list_documents,
    list_knowledge_gaps,
    list_messages,
    update_document,
)
from app.pdf_processor import chunk_pages, extract_pdf
from app.rag_engine import RagEngine
from app.schemas import (
    DocumentResponse,
    KnowledgeGapResponse,
    MessageResponse,
    QueryRequest,
    QueryResponse,
)
from app.verifier import Verifier


UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"
rag_engine = RagEngine()
verifier = Verifier(rag_engine)


def _format_sources(sources: list[dict]) -> list[dict]:
    return [
        {
            "document_id": source["document_id"],
            "filename": source["filename"],
            "page": source["page"],
            "text": source["text"],
            "score": round(source["score"], 6),
            "chunk_id": source.get("chunk_id"),
            "cosine_score": round(source.get("cosine_score", 0.0), 6),
            "bm25_score": round(source.get("bm25_score", 0.0), 6),
        }
        for source in sources
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    yield


app = FastAPI(
    title="Chat with PDFs",
    description="Retrieval-augmented PDF question answering",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health():
    return {"status": "ok", "service": "chat-with-pdfs"}


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "chat-with-pdfs"}


@app.post("/documents/upload", response_model=DocumentResponse)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    document_id = create_document(safe_name, "")
    file_path = UPLOAD_DIR / f"{document_id}_{safe_name}"

    try:
        content = await file.read()
        file_path.write_bytes(content)

        page_count_hint, pages = extract_pdf(str(file_path))
        chunks = chunk_pages(pages)
        rag_engine.ingest_document(document_id, safe_name, chunks)

        with get_connection() as connection:
            connection.execute(
                "UPDATE documents SET file_path = ? WHERE id = ?",
                (str(file_path), document_id),
            )
        update_document(document_id, page_count_hint, len(chunks), "ready")
        document = get_document(document_id)
        if document is None:
            raise RuntimeError("Document could not be loaded after upload.")
        return document
    except Exception as exc:
        if file_path.exists():
            file_path.unlink()
        update_document(document_id, 0, 0, "failed")
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {exc}")


@app.get("/documents", response_model=list[DocumentResponse])
def documents():
    return list_documents()


@app.get("/documents/{document_id}", response_model=DocumentResponse)
def document_detail(document_id: int):
    document = get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


@app.get("/documents/{document_id}/download")
def download_document(document_id: int):
    document = get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    file_path = Path(document["file_path"])
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="PDF file not found.")
    return FileResponse(
        file_path,
        media_type="application/pdf",
        filename=document["filename"],
    )


@app.delete("/documents/{document_id}")
def remove_document(document_id: int):
    document = get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    file_path = Path(document["file_path"])
    if file_path.exists():
        file_path.unlink()
    rag_engine.remove_document(document_id)
    delete_document(document_id)
    return {"deleted": True, "document_id": document_id}


@app.post("/chat", response_model=QueryResponse)
def chat(request: QueryRequest):
    started = time.perf_counter()
    if request.document_id is not None:
        document = get_document(request.document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found.")
        if document["status"] != "ready":
            raise HTTPException(status_code=409, detail="Document is not ready.")

    history = get_recent_history(
        session_id=request.session_id,
        document_id=request.document_id,
        limit=6,
    )
    search_query = rag_engine.rewrite_query(request.question, history)

    sources, retrieval_debug = rag_engine.search(
        search_query,
        top_k=request.top_k,
        document_id=request.document_id,
        retrieval_mode=request.retrieval_mode,
    )
    answer = rag_engine.generate_answer(request.question, sources)
    verification = verifier.verify(answer, sources, request.question)
    answer = verification.get("answer", answer)

    source_payload = _format_sources(sources)
    add_message(
        request.role if hasattr(request, "role") else "user",
        request.question,
        request.document_id,
        session_id=request.session_id,
    )
    add_message(
        "assistant",
        answer,
        request.document_id,
        json.dumps(source_payload),
        session_id=request.session_id,
    )
    for gap in verification["knowledge_gaps"]:
        add_knowledge_gap(
            request.document_id,
            gap,
            "The answer or one of its claims lacked strong source support.",
        )

    total_latency_ms = (time.perf_counter() - started) * 1000
    add_interaction(
        document_id=request.document_id,
        question=request.question,
        answer=answer,
        citations=json.dumps(source_payload),
        faithfulness=verification["faithfulness"],
        verdict=verification["verdict"],
        abstained=verification["abstained"],
        retrieval_mode=request.retrieval_mode,
        top_page=verification.get("closest_page"),
        top_score=retrieval_debug["top_similarity"],
        latency_ms=round(total_latency_ms, 2),
    )

    response = {
        "answer": answer,
        "session_id": request.session_id,
        "sources": source_payload,
        "verification": verification,
    }
    if request.debug:
        response["debug"] = {
            **retrieval_debug,
            "total_latency_ms": round(total_latency_ms, 2),
            "rewritten_query": search_query,
        }
    return response


@app.post("/chat/stream")
def chat_stream(request: QueryRequest):
    if request.document_id is not None:
        document = get_document(request.document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found.")
        if document["status"] != "ready":
            raise HTTPException(status_code=409, detail="Document is not ready.")

    def event_generator():
        started = time.perf_counter()
        history = get_recent_history(
            session_id=request.session_id,
            document_id=request.document_id,
            limit=6,
        )
        search_query = rag_engine.rewrite_query(request.question, history)

        sources, retrieval_debug = rag_engine.search(
            search_query,
            top_k=request.top_k,
            document_id=request.document_id,
            retrieval_mode=request.retrieval_mode,
        )
        source_payload = _format_sources(sources)

        full_answer = ""
        for token in rag_engine.stream_answer(request.question, sources):
            full_answer += token
            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

        verification = verifier.verify(full_answer, sources, request.question)
        final_answer = verification.get("answer", full_answer)

        add_message(
            "user",
            request.question,
            request.document_id,
            session_id=request.session_id,
        )
        add_message(
            "assistant",
            final_answer,
            request.document_id,
            json.dumps(source_payload),
            session_id=request.session_id,
        )
        for gap in verification["knowledge_gaps"]:
            add_knowledge_gap(
                request.document_id,
                gap,
                "The answer or one of its claims lacked strong source support.",
            )

        total_latency_ms = (time.perf_counter() - started) * 1000
        add_interaction(
            document_id=request.document_id,
            question=request.question,
            answer=final_answer,
            citations=json.dumps(source_payload),
            faithfulness=verification["faithfulness"],
            verdict=verification["verdict"],
            abstained=verification["abstained"],
            retrieval_mode=request.retrieval_mode,
            top_page=verification.get("closest_page"),
            top_score=retrieval_debug["top_similarity"],
            latency_ms=round(total_latency_ms, 2),
        )

        meta_event = {
            "type": "meta",
            "session_id": request.session_id,
            "sources": source_payload,
            "verification": verification,
        }
        if request.debug:
            meta_event["debug"] = {
                **retrieval_debug,
                "total_latency_ms": round(total_latency_ms, 2),
                "rewritten_query": search_query,
            }
        yield f"data: {json.dumps(meta_event)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/messages", response_model=list[MessageResponse])
def messages(document_id: Optional[int] = None, session_id: Optional[str] = None):
    return list_messages(document_id=document_id, session_id=session_id)


@app.get("/gaps", response_model=list[KnowledgeGapResponse])
def gaps(document_id: Optional[int] = None):
    return list_knowledge_gaps(document_id)


@app.get("/analytics")
def analytics(document_id: Optional[int] = None):
    return get_analytics(document_id)


frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")