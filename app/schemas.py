from pydantic import BaseModel, Field
from typing import List, Optional


class DocumentResponse(BaseModel):
    id: int
    filename: str
    file_path: str
    page_count: int
    chunk_count: int
    status: str
    created_at: str


class SourceResponse(BaseModel):
    document_id: int
    filename: str
    page: int
    text: str
    score: float
    chunk_id: Optional[str] = None
    cosine_score: Optional[float] = None
    bm25_score: Optional[float] = None


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: str = Field(default="default", min_length=1)
    document_id: Optional[int] = None
    top_k: int = Field(default=5, ge=1, le=20)
    retrieval_mode: str = Field(default="hybrid", pattern="^(vector|bm25|hybrid)$")
    debug: bool = False


class ClaimResponse(BaseModel):
    claim: str
    supported: bool
    confidence: float
    evidence: str


class VerificationResponse(BaseModel):
    groundedness_score: float
    faithfulness: float
    verdict: str
    abstained: bool
    closest_page: Optional[int] = None
    claims: List[ClaimResponse]
    knowledge_gaps: List[str]


class RetrievalDebugResponse(BaseModel):
    retrieval_latency_ms: float
    total_latency_ms: Optional[float] = None
    chunk_ids: List[str]
    top_similarity: float
    rewritten_query: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    session_id: str = "default"
    sources: List[SourceResponse]
    verification: VerificationResponse
    debug: Optional[RetrievalDebugResponse] = None


class MessageResponse(BaseModel):
    id: int
    session_id: str = "default"
    document_id: Optional[int]
    role: str
    content: str
    sources: Optional[str]
    created_at: str


class KnowledgeGapResponse(BaseModel):
    id: int
    document_id: Optional[int]
    question: str
    reason: Optional[str]
    created_at: str