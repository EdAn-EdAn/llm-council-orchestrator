"""Pydantic schemas and FastAPI endpoint contracts for the LLM Council API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class CreateConversationRequest(BaseModel):
    """Request body for POST /api/conversations."""


class SendMessageRequest(BaseModel):
    """Request body for POST /api/conversations/{conversation_id}/message."""

    content: str = Field(..., min_length=1, description="User query sent to the council.")


class ConversationMetadata(BaseModel):
    """Summary metadata returned by GET /api/conversations."""

    id: str
    created_at: str
    title: str
    message_count: int


class Conversation(BaseModel):
    """Full conversation record returned by GET/POST /api/conversations."""

    id: str
    created_at: str
    title: str
    messages: List[Dict[str, Any]]


class Stage1Response(BaseModel):
    """Individual model response collected in Stage 1."""

    model: str
    response: str


class Stage2Ranking(BaseModel):
    """Peer evaluation and parsed ranking collected in Stage 2."""

    model: str
    ranking: str
    parsed_ranking: List[str]


class AggregateRankingEntry(BaseModel):
    """Mean rank summary across all Stage 2 peer evaluations."""

    model: str
    average_rank: float
    rankings_count: int


class Stage3Synthesis(BaseModel):
    """Final synthesized response produced by the Chairman model."""

    model: str
    response: str


class CouncilMetadata(BaseModel):
    """Anonymization map and aggregate peer rankings."""

    label_to_model: Dict[str, str]
    aggregate_rankings: List[AggregateRankingEntry]


class CouncilResponse(BaseModel):
    """Complete synchronous response for POST /api/conversations/{id}/message."""

    stage1: List[Stage1Response]
    stage2: List[Stage2Ranking]
    stage3: Stage3Synthesis
    metadata: CouncilMetadata


SSEEventType = Literal[
    "stage1_start",
    "stage1_complete",
    "stage2_start",
    "stage2_complete",
    "stage3_start",
    "stage3_complete",
    "title_complete",
    "complete",
    "error",
]


class StreamEvent(BaseModel):
    """Server-Sent Event emitted by POST /api/conversations/{id}/message/stream."""

    type: SSEEventType
    data: Optional[Any] = None
    metadata: Optional[Dict[str, Any]] = None
    message: Optional[str] = None


API_ENDPOINTS: List[Dict[str, str]] = [
    {"method": "GET", "path": "/", "summary": "Health check"},
    {"method": "GET", "path": "/api/conversations", "summary": "List conversation metadata"},
    {"method": "POST", "path": "/api/conversations", "summary": "Create conversation"},
    {"method": "GET", "path": "/api/conversations/{conversation_id}", "summary": "Get conversation"},
    {
        "method": "POST",
        "path": "/api/conversations/{conversation_id}/message",
        "summary": "Run synchronous 3-stage council",
    },
    {
        "method": "POST",
        "path": "/api/conversations/{conversation_id}/message/stream",
        "summary": "Stream 3-stage council via SSE",
    },
]
