"""Structured profile schema.

This is what falls out of the extraction step — the typed bridge between
'someone talked to Dex for 12 minutes' and 'a vector we can search against'.

Field categories deliberately separated:
- Hard constraints  → filter pre-retrieval (location, comp, deal-breakers)
- Soft signals      → contribute to the dense embedding
- Skills            → both (skill mismatch is a filter; skill overlap is a signal)
- Motivations       → the bit LinkedIn cannot give us; this is the data moat
"""
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class Seniority(str, Enum):
    JUNIOR = "junior"        # 0-2y
    MID = "mid"              # 3-5y
    SENIOR = "senior"        # 5-8y
    STAFF = "staff"          # 8-12y
    PRINCIPAL = "principal"  # 12y+


class RoleStage(str, Enum):
    RESEARCH = "research"
    PROTOTYPE = "prototype"
    PRODUCTION = "production"
    ANY = "any"


class WorkArrangement(str, Enum):
    REMOTE_ONLY = "remote_only"
    HYBRID = "hybrid"
    ONSITE_ONLY = "onsite_only"
    OPEN = "open"


class CompExpectation(BaseModel):
    """Comp expectations expressed by the candidate.
    
    Tuple-style (min, max) rather than a point estimate — candidates rarely
    give a single number, and forcing one loses information.
    """
    currency: str = Field(..., description="ISO 4217 code, e.g. GBP, EUR, USD")
    base_min: Optional[int] = None
    base_max: Optional[int] = None
    equity_expected: bool = False
    flexible_on_split: bool = Field(
        default=False,
        description="Will they trade cash for equity if upside is real?",
    )


class HardPreference(BaseModel):
    """Something the candidate said is non-negotiable.
    
    Captured separately from soft signals so we can use these as pre-filters
    before retrieval — surfacing roles that violate hard prefs erodes trust.
    """
    kind: str = Field(..., description="e.g. 'location', 'team_size', 'role_type'")
    value: str = Field(..., description="The specific constraint, in candidate's own words")
    direction: str = Field(
        default="require",
        description="'require' (must have) or 'avoid' (must not have)",
    )


class CandidateProfile(BaseModel):
    """Output of the extraction step. Strongly typed; validated at the boundary."""

    # Identity (links back to upstream Dex profile)
    profile_id: int
    transcript_id: str

    # Surface facts
    current_role: str
    years_experience: int = Field(..., ge=0, le=50)
    seniority: Seniority
    location: str
    work_arrangement: WorkArrangement

    # The conversational gold — the bit LinkedIn doesn't have
    motivations: list[str] = Field(
        default_factory=list,
        description="What pulls them toward / away from work. Free-text bullets.",
    )
    work_style: list[str] = Field(
        default_factory=list,
        description="How they describe their working style. 'Hands-on', 'eval-first', etc.",
    )
    role_stage_preference: RoleStage = RoleStage.ANY

    # Skills (the bit LinkedIn has — we extract them anyway for the comparison)
    skills: list[str] = Field(default_factory=list)

    # Constraints
    comp: Optional[CompExpectation] = None
    hard_preferences: list[HardPreference] = Field(default_factory=list)

    # Extraction telemetry
    extraction_model: str
    extraction_confidence: float = Field(..., ge=0.0, le=1.0)


class ExtractionResult(BaseModel):
    """Wraps a profile with provenance info — useful for debugging extraction failures."""

    profile: CandidateProfile
    extraction_ms: float
    token_usage: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
