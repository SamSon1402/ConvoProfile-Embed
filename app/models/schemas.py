"""Pydantic schemas for API I/O. Validation at the boundary."""
from typing import Optional
from pydantic import BaseModel, Field

from app.extraction.schemas import CandidateProfile


class ExtractProfileRequest(BaseModel):
    transcript: str = Field(..., min_length=100, max_length=50000)
    profile_id: int
    transcript_id: str


class ExtractProfileResponse(BaseModel):
    profile: CandidateProfile
    embedding: list[float] = Field(..., description="L2-normalized 768d embedding")
    extraction_ms: float
    encoding_ms: float
    adapter_version: Optional[str] = Field(
        None,
        description="LoRA adapter version, or null if base encoder only",
    )


class ABCompareRequest(BaseModel):
    """Run the three-way A/B on a single (profile, role-pool) query."""
    profile_id: int
    candidate_role_ids: list[int] = Field(..., min_length=10, max_length=5000)
    top_k: int = Field(default=10, ge=1, le=100)


class ABRankingRow(BaseModel):
    role_id: int
    cosine_sim: float
    rank: int


class ABCompareResponse(BaseModel):
    profile_id: int
    linkedin_only: list[ABRankingRow]
    plus_convo: list[ABRankingRow]
    plus_contrastive: list[ABRankingRow]
    metrics: dict[str, dict[str, float]]  # per-configuration metrics
