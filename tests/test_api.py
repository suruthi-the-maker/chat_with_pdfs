from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

import app.database as database
import app.main as main


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "data" / "app.db")
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    main.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    database.init_db()

    yield


@pytest.fixture
def client():
    with TestClient(main.app) as test_client:
        yield test_client


def create_pdf(path: Path, text: str = "Python is a high-level programming language.") -> None:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    document.save(path)
    document.close()


def test_health(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "chat-with-pdfs"}


def test_upload_list_download_and_delete(client, tmp_path, monkeypatch):
    pdf_path = tmp_path / "study.pdf"
    create_pdf(pdf_path)

    ingested = []
    monkeypatch.setattr(
        main.rag_engine,
        "ingest_document",
        lambda document_id, filename, chunks: ingested.append(
            (document_id, filename, chunks)
        ),
    )
    monkeypatch.setattr(main.rag_engine, "remove_document", lambda document_id: None)

    with pdf_path.open("rb") as pdf_file:
        response = client.post(
            "/documents/upload",
            files={"file": ("study.pdf", pdf_file, "application/pdf")},
        )

    assert response.status_code == 200
    document = response.json()
    assert document["filename"] == "study.pdf"
    assert document["status"] == "ready"
    assert document["page_count"] == 1
    assert ingested

    document_id = document["id"]
    list_response = client.get("/documents")
    assert list_response.status_code == 200
    assert document_id in [item["id"] for item in list_response.json()]

    download_response = client.get(f"/documents/{document_id}/download")
    assert download_response.status_code == 200
    assert download_response.headers["content-type"] == "application/pdf"

    delete_response = client.delete(f"/documents/{document_id}")
    assert delete_response.status_code == 200
    assert delete_response.json() == {"deleted": True, "document_id": document_id}


def test_upload_rejects_non_pdf(client):
    response = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"not a PDF", "text/plain")},
    )

    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


@pytest.mark.parametrize("retrieval_mode", ["vector", "bm25", "hybrid"])
def test_chat_supported_retrieval_modes(client, retrieval_mode, monkeypatch):
    document_id = database.create_document("study.pdf", str(main.UPLOAD_DIR / "study.pdf"))
    database.update_document(document_id, 1, 1, "ready")

    source = {
        "document_id": document_id,
        "filename": "study.pdf",
        "page": 1,
        "chunk_id": f"{document_id}:0",
        "text": "Python is a high-level programming language.",
        "score": 0.42,
        "cosine_score": 0.72,
        "bm25_score": 1.5,
    }

    monkeypatch.setattr(
        main.rag_engine,
        "search",
        lambda query, top_k, document_id, retrieval_mode: (
            [source],
            {
                "retrieval_latency_ms": 1.2,
                "chunk_ids": [source["chunk_id"]],
                "top_similarity": 0.72,
            },
        ),
    )
    monkeypatch.setattr(
        main.rag_engine,
        "generate_answer",
        lambda question, sources: "Python is a high-level programming language.",
    )
    monkeypatch.setattr(
        main.verifier,
        "verify",
        lambda answer, sources, question: {
            "groundedness_score": 0.72,
            "faithfulness": 72.0,
            "verdict": "Grounded",
            "abstained": False,
            "closest_page": 1,
            "answer": answer,
            "claims": [
                {
                    "claim": "Python is a high-level programming language.",
                    "supported": True,
                    "confidence": 0.72,
                    "evidence": source["text"],
                }
            ],
            "knowledge_gaps": [],
        },
    )

    response = client.post(
        "/chat",
        json={
            "question": "What is Python?",
            "document_id": document_id,
            "top_k": 5,
            "retrieval_mode": retrieval_mode,
            "debug": True,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["verification"]["verdict"] == "Grounded"
    assert body["verification"]["faithfulness"] == 72.0
    assert body["debug"]["chunk_ids"] == [source["chunk_id"]]
    assert body["sources"][0]["page"] == 1


def test_chat_abstains_when_no_sources(client, monkeypatch):
    monkeypatch.setattr(
        main.rag_engine,
        "search",
        lambda query, top_k, document_id, retrieval_mode: (
            [],
            {
                "retrieval_latency_ms": 0.0,
                "chunk_ids": [],
                "top_similarity": 0.0,
            },
        ),
    )
    monkeypatch.setattr(
        main.rag_engine,
        "generate_answer",
        lambda question, sources: "I could not find relevant information.",
    )
    monkeypatch.setattr(
        main.verifier,
        "verify",
        lambda answer, sources, question: {
            "groundedness_score": 0.0,
            "faithfulness": 0.0,
            "verdict": "Abstained",
            "abstained": True,
            "closest_page": None,
            "answer": "I abstained: the retrieved evidence was not sufficiently relevant.",
            "claims": [],
            "knowledge_gaps": [question],
        },
    )

    response = client.post(
        "/chat",
        json={
            "question": "Who is the CEO?",
            "retrieval_mode": "hybrid",
            "debug": True,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["verification"]["abstained"] is True
    assert body["verification"]["verdict"] == "Abstained"
    assert body["sources"] == []


def test_chat_rejects_unknown_document(client):
    response = client.post(
        "/chat",
        json={"question": "Test", "document_id": 9999, "retrieval_mode": "hybrid"},
    )

    assert response.status_code == 404


def test_analytics_records_chat(client, monkeypatch):
    monkeypatch.setattr(
        main.rag_engine,
        "search",
        lambda query, top_k, document_id, retrieval_mode: (
            [],
            {
                "retrieval_latency_ms": 0.0,
                "chunk_ids": [],
                "top_similarity": 0.0,
            },
        ),
    )
    monkeypatch.setattr(
        main.rag_engine,
        "generate_answer",
        lambda question, sources: "No answer.",
    )
    monkeypatch.setattr(
        main.verifier,
        "verify",
        lambda answer, sources, question: {
            "groundedness_score": 0.0,
            "faithfulness": 0.0,
            "verdict": "Abstained",
            "abstained": True,
            "closest_page": None,
            "answer": "I abstained.",
            "claims": [],
            "knowledge_gaps": [question],
        },
    )

    chat_response = client.post(
        "/chat",
        json={"question": "Unknown topic", "retrieval_mode": "vector"},
    )
    assert chat_response.status_code == 200

    analytics_response = client.get("/analytics")
    assert analytics_response.status_code == 200
    analytics = analytics_response.json()
    assert analytics["total_queries"] == 1
    assert analytics["abstention_count"] == 1
