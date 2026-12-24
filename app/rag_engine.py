import pickle
import re
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from app.llm_client import LLMClient


STORE_DIR = Path(__file__).resolve().parent.parent / "vector_store"
VECTOR_PATH = STORE_DIR / "vectors.npy"
CHUNKS_PATH = STORE_DIR / "chunks.pkl"

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> List[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


class RagEngine:
    def __init__(self) -> None:
        STORE_DIR.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.chunks: List[Dict] = []
        self.vectors = np.empty((0, 512), dtype=np.float32)
        self.embedder = None
        try:
            from sentence_transformers import SentenceTransformer

            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            self.embedder = None
        self.llm = LLMClient()
        self._load_store()

    def _load_store(self) -> None:
        if CHUNKS_PATH.exists():
            try:
                with CHUNKS_PATH.open("rb") as handle:
                    loaded = pickle.load(handle)
                if isinstance(loaded, list):
                    self.chunks = loaded
            except (OSError, pickle.PickleError, EOFError):
                self.chunks = []
        if VECTOR_PATH.exists():
            try:
                loaded_vectors = np.load(VECTOR_PATH)
                if loaded_vectors.shape[0] == len(self.chunks):
                    self.vectors = loaded_vectors.astype(np.float32)
            except (OSError, ValueError):
                self.vectors = np.empty((0, 512), dtype=np.float32)
        if len(self.chunks) == 0:
            self.vectors = np.empty((0, 512), dtype=np.float32)

    def _save_store(self) -> None:
        np.save(VECTOR_PATH, self.vectors)
        with CHUNKS_PATH.open("wb") as handle:
            pickle.dump(self.chunks, handle)

    def embed_text(self, text: str, dimensions: int = 512) -> np.ndarray:
        if self.embedder is not None:
            try:
                vector = np.asarray(
                    self.embedder.encode(text, normalize_embeddings=True),
                    dtype=np.float32,
                )
                if vector.ndim == 1 and vector.size:
                    return vector
            except Exception:
                pass
        vector = np.zeros(dimensions, dtype=np.float32)
        for token in tokenize(text):
            bucket = (
                int.from_bytes(token.encode("utf-8")[:8].ljust(8, b"\0"), "little")
                % dimensions
            )
            vector[bucket] += 1.0
        norm = float(np.linalg.norm(vector))
        if norm:
            vector /= norm
        return vector

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 512), dtype=np.float32)
        return np.vstack([self.embed_text(text) for text in texts])

    def ingest_document(self, document_id: int, filename: str, chunks: List[Dict]) -> None:
        with self._lock:
            self.chunks = [
                chunk for chunk in self.chunks if chunk["document_id"] != document_id
            ]
            new_chunks = [
                {
                    "chunk_id": f"{document_id}:{chunk_index}",
                    "document_id": document_id,
                    "filename": filename,
                    "page": chunk["page"],
                    "text": chunk["text"],
                }
                for chunk_index, chunk in enumerate(chunks)
            ]
            self.chunks.extend(new_chunks)
            if self.chunks:
                self.vectors = self.embed_texts([chunk["text"] for chunk in self.chunks])
            else:
                self.vectors = np.empty((0, 512), dtype=np.float32)
            self._save_store()

    def remove_document(self, document_id: int) -> None:
        with self._lock:
            self.chunks = [
                chunk for chunk in self.chunks if chunk["document_id"] != document_id
            ]
            if self.chunks:
                self.vectors = self.embed_texts([chunk["text"] for chunk in self.chunks])
            else:
                self.vectors = np.empty((0, 512), dtype=np.float32)
            self._save_store()

    def _bm25_scores(self, query: str, candidate_indexes: List[int]) -> np.ndarray:
        query_tokens = tokenize(query)
        documents = [tokenize(self.chunks[index]["text"]) for index in candidate_indexes]
        if not documents:
            return np.array([], dtype=np.float32)
        lengths = np.array([len(document) for document in documents], dtype=np.float32)
        average_length = float(np.mean(lengths)) if len(lengths) else 1.0
        if average_length <= 0:
            average_length = 1.0

        document_frequency: Counter[str] = Counter()
        for document in documents:
            document_frequency.update(set(document))
        total_documents = len(documents)
        k1 = 1.5
        b = 0.75
        scores = np.zeros(total_documents, dtype=np.float32)
        for token in query_tokens:
            frequency = np.array(
                [Counter(document).get(token, 0) for document in documents],
                dtype=np.float32,
            )
            df = document_frequency.get(token, 0)
            if df == 0:
                continue
            idf = float(np.log(1 + (total_documents - df + 0.5) / (df + 0.5)))
            denominator = frequency + k1 * (1 - b + b * lengths / average_length)
            scores += idf * ((frequency * (k1 + 1)) / np.maximum(denominator, 1e-8))
        return scores

    def rewrite_query(self, question: str, history: List[Dict]) -> str:
        """Rewrite a follow-up question into a standalone search query using recent history."""
        if not history:
            return question
        history_text = "\n".join(
            f"{m['role']}: {m['content']}" for m in history[-4:]
        )
        prompt = (
            "Rewrite the user's latest question into a standalone search query "
            "using the conversation history. If it is already standalone, return it as-is. "
            "Only return the rewritten query with no extra text.\n\n"
            f"History:\n{history_text}\n\nLatest Question: {question}"
        )
        try:
            rewritten = self.llm.generate(prompt).strip()
            return rewritten if rewritten else question
        except Exception:
            return question

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: Optional[int] = None,
        retrieval_mode: str = "hybrid",
    ) -> Tuple[List[Dict], Dict]:
        started = time.perf_counter()
        with self._lock:
            candidate_indexes = [
                index
                for index, chunk in enumerate(self.chunks)
                if document_id is None or chunk["document_id"] == document_id
            ]
            if not candidate_indexes:
                return [], {
                    "retrieval_latency_ms": 0.0,
                    "chunk_ids": [],
                    "top_similarity": 0.0,
                }

            query_vector = self.embed_text(query)
            candidate_vectors = self.vectors[candidate_indexes]
            cosine_scores = candidate_vectors @ query_vector
            bm25_scores = self._bm25_scores(query, candidate_indexes)
            cosine_order = np.argsort(-cosine_scores)
            bm25_order = np.argsort(-bm25_scores)

            mode = (
                retrieval_mode
                if retrieval_mode in {"vector", "bm25", "hybrid"}
                else "hybrid"
            )
            if mode == "vector":
                ranked_indexes = [
                    int(candidate_indexes[position])
                    for position in cosine_order[:top_k]
                ]
            elif mode == "bm25":
                ranked_indexes = [
                    int(candidate_indexes[position])
                    for position in bm25_order[:top_k]
                ]
            else:
                rrf: Dict[int, float] = {}
                for rank, position in enumerate(cosine_order):
                    chunk_index = int(candidate_indexes[position])
                    rrf[chunk_index] = rrf.get(chunk_index, 0.0) + 1.0 / (60 + rank + 1)
                for rank, position in enumerate(bm25_order):
                    chunk_index = int(candidate_indexes[position])
                    rrf[chunk_index] = rrf.get(chunk_index, 0.0) + 1.0 / (60 + rank + 1)
                ranked_indexes = sorted(
                    rrf, key=lambda index: rrf[index], reverse=True
                )[:top_k]

            results = []
            for index in ranked_indexes:
                pos = candidate_indexes.index(index)
                cosine_score = float(cosine_scores[pos])
                bm25_score = float(bm25_scores[pos])
                if mode == "vector":
                    combined_score = cosine_score
                elif mode == "bm25":
                    combined_score = bm25_score
                else:
                    combined_score = float(
                        sum(
                            1.0 / (60 + rank + 1)
                            for rank, position in enumerate(cosine_order)
                            if candidate_indexes[position] == index
                        )
                        + sum(
                            1.0 / (60 + rank + 1)
                            for rank, position in enumerate(bm25_order)
                            if candidate_indexes[position] == index
                        )
                    )
                results.append(
                    {
                        **self.chunks[index],
                        "score": combined_score,
                        "cosine_score": cosine_score,
                        "bm25_score": bm25_score,
                    }
                )
            elapsed_ms = (time.perf_counter() - started) * 1000
            top_similarity = float(results[0]["cosine_score"]) if results else 0.0
            debug = {
                "retrieval_latency_ms": round(elapsed_ms, 2),
                "chunk_ids": [result.get("chunk_id") for result in results],
                "top_similarity": round(top_similarity, 6),
            }
            return results, debug

    def build_grounded_prompt(self, question: str, sources: List[Dict]) -> str:
        context = "\n\n".join(
            f"[Source {index + 1}, Page {source['page']}]\n{source['text']}"
            for index, source in enumerate(sources)
        )
        return (
            "Answer the question using only the provided sources. "
            "Cite evidence by using source numbers like [Source 1]. "
            "If the sources do not contain the answer, say that explicitly.\n\n"
            f"Sources:\n{context}\n\nQuestion:\n{question}"
        )

    def generate_answer(self, question: str, sources: List[Dict]) -> str:
        if not sources:
            return "I could not find relevant information in the uploaded documents."

        prompt = self.build_grounded_prompt(question, sources)
        try:
            answer = self.llm.generate(prompt)
            return answer.strip() if answer else "No answer was generated."
        except Exception as exc:
            excerpts = "\n".join(
                f"[Source {index + 1}] {source['text'][:500]}"
                for index, source in enumerate(sources)
            )
            return (
                f"The answer could not be generated ({exc}). "
                "Here are the strongest matching excerpts:\n" + excerpts
            )

    def stream_answer(self, question: str, sources: List[Dict]) -> Iterator[str]:
        if not sources:
            yield "I could not find relevant information in the uploaded documents."
            return

        prompt = self.build_grounded_prompt(question, sources)
        try:
            for token in self.llm.stream(prompt):
                if token:
                    yield token
        except Exception as exc:
            yield f"\n[Error streaming answer: {exc}]"