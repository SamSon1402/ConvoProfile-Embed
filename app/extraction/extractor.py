"""LLM-driven structured extraction from raw transcripts.

Uses Anthropic's tool-use interface for constrained generation. The tool
schema in prompts.EXTRACTION_TOOL_SCHEMA is what forces the model to return
valid structured output — without it we'd get free-text JSON that's wrong
2% of the time, which is once every 50 requests and unacceptable.

The model wrapper here is provider-agnostic in spirit; swap the client and
the response-parsing for OpenAI / Google without touching the rest of the
pipeline.
"""
import time
from typing import Optional
import anthropic
import structlog

from app.core.config import settings
from app.extraction.schemas import (
    CandidateProfile, ExtractionResult, Seniority, WorkArrangement, RoleStage,
    HardPreference, CompExpectation,
)
from app.extraction.prompts import (
    EXTRACTION_SYSTEM, EXTRACTION_TOOL_SCHEMA, build_user_prompt,
)

log = structlog.get_logger()


class ExtractionError(Exception):
    """Raised when extraction fails in a way the caller should know about."""


class ProfileExtractor:
    def __init__(self, client: Optional[anthropic.Anthropic] = None) -> None:
        self._client = client
        self._stub_mode = client is None
        if self._stub_mode:
            log.warning("extractor.stub_mode", reason="no_api_key_set")

    @classmethod
    def build(cls) -> "ProfileExtractor":
        """Construct from settings. Falls back to stub if no API key is set."""
        if not settings.anthropic_api_key:
            return cls(client=None)
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        return cls(client=client)

    async def extract(
        self,
        transcript: str,
        profile_id: int,
        transcript_id: str,
    ) -> ExtractionResult:
        """Extract a structured profile from a transcript.

        Returns ExtractionResult wrapping the profile + provenance.
        Raises ExtractionError on hard failures (model refused, tool not called,
        validation failed).
        """
        t0 = time.perf_counter()

        if self._stub_mode:
            # Return a deterministic synthetic profile so the rest of the
            # pipeline can be exercised end-to-end without API keys.
            profile = self._synthetic_profile(transcript, profile_id, transcript_id)
            return ExtractionResult(
                profile=profile,
                extraction_ms=(time.perf_counter() - t0) * 1000,
                token_usage={"input": 0, "output": 0, "note": "stub"},
                warnings=["stub mode — real LLM call skipped"],
            )

        # Real Anthropic call.
        response = self._client.messages.create(
            model=settings.extraction_model,
            max_tokens=settings.extraction_max_tokens,
            temperature=settings.extraction_temperature,
            system=EXTRACTION_SYSTEM,
            tools=[EXTRACTION_TOOL_SCHEMA],
            tool_choice={"type": "tool", "name": "submit_candidate_profile"},
            messages=[{"role": "user", "content": build_user_prompt(transcript)}],
        )

        tool_use = next(
            (block for block in response.content if block.type == "tool_use"),
            None,
        )
        if tool_use is None:
            raise ExtractionError(
                "Model did not call submit_candidate_profile tool. "
                f"Stop reason: {response.stop_reason}"
            )

        # Validate the tool output via Pydantic. If the LLM produced something
        # the schema can't accept, this raises with a useful error.
        raw = tool_use.input
        profile = self._build_profile(raw, profile_id, transcript_id, settings.extraction_model)

        return ExtractionResult(
            profile=profile,
            extraction_ms=(time.perf_counter() - t0) * 1000,
            token_usage={
                "input": response.usage.input_tokens,
                "output": response.usage.output_tokens,
            },
            warnings=[],
        )

    @staticmethod
    def _build_profile(
        raw: dict,
        profile_id: int,
        transcript_id: str,
        model: str,
    ) -> CandidateProfile:
        """Materialize the LLM tool-call payload into a typed CandidateProfile."""
        comp = None
        if raw.get("comp"):
            comp = CompExpectation(**raw["comp"])

        hard_prefs = [HardPreference(**hp) for hp in raw.get("hard_preferences", [])]

        return CandidateProfile(
            profile_id=profile_id,
            transcript_id=transcript_id,
            current_role=raw["current_role"],
            years_experience=raw["years_experience"],
            seniority=Seniority(raw["seniority"]),
            location=raw["location"],
            work_arrangement=WorkArrangement(raw["work_arrangement"]),
            motivations=raw.get("motivations", []),
            work_style=raw.get("work_style", []),
            role_stage_preference=RoleStage(raw.get("role_stage_preference", "any")),
            skills=raw.get("skills", []),
            comp=comp,
            hard_preferences=hard_prefs,
            extraction_model=model,
            extraction_confidence=float(raw["extraction_confidence"]),
        )

    @staticmethod
    def _synthetic_profile(
        transcript: str,
        profile_id: int,
        transcript_id: str,
    ) -> CandidateProfile:
        """Stub for offline/no-API-key dev. Deterministic-ish from transcript text."""
        is_ml = "ML" in transcript or "embedding" in transcript.lower() or "retrieval" in transcript.lower()
        return CandidateProfile(
            profile_id=profile_id,
            transcript_id=transcript_id,
            current_role="Senior ML Engineer" if is_ml else "Software Engineer",
            years_experience=6,
            seniority=Seniority.SENIOR,
            location="London",
            work_arrangement=WorkArrangement.HYBRID,
            motivations=["own a domain", "ship to prod", "small team"],
            work_style=["hands-on", "eval-first"],
            role_stage_preference=RoleStage.PRODUCTION,
            skills=["FAISS", "retrieval", "PyTorch", "FastAPI"] if is_ml else ["Python", "FastAPI"],
            comp=CompExpectation(
                currency="GBP", base_min=140000, base_max=170000,
                equity_expected=True, flexible_on_split=True,
            ),
            hard_preferences=[
                HardPreference(kind="location", value="London", direction="require"),
                HardPreference(kind="work_arrangement", value="full_remote", direction="avoid"),
            ],
            extraction_model="stub",
            extraction_confidence=0.92,
        )
