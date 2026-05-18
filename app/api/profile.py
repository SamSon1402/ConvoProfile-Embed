"""POST /v1/profile — extract structured profile + embed a transcript."""
import time
from fastapi import APIRouter, Request, HTTPException, status
import structlog

from app.models.schemas import ExtractProfileRequest, ExtractProfileResponse
from app.extraction.extractor import ExtractionError

log = structlog.get_logger()
router = APIRouter()


@router.post(
    "/profile",
    response_model=ExtractProfileResponse,
    status_code=status.HTTP_200_OK,
    summary="Extract structured profile + 768d embedding from a transcript",
    responses={
        200: {"description": "Profile extracted and encoded"},
        422: {"description": "Invalid input"},
        502: {"description": "LLM extraction failed (model refused or tool error)"},
        503: {"description": "Service not ready (boot in progress)"},
    },
)
async def extract_profile(req: ExtractProfileRequest, request: Request) -> ExtractProfileResponse:
    """Two-step pipeline: LLM-driven extraction → bi-encoder encoding.

    The extraction step is the expensive one (LLM call, ~800ms typical).
    The encoding step is fast (~40ms on CPU, faster on GPU).
    """
    extractor = getattr(request.app.state, "extractor", None)
    encoder = getattr(request.app.state, "encoder", None)
    if extractor is None or encoder is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Services not initialized; check lifespan handler",
        )

    try:
        extraction = await extractor.extract(
            transcript=req.transcript,
            profile_id=req.profile_id,
            transcript_id=req.transcript_id,
        )
    except ExtractionError as e:
        log.warning("extract.failed", error=str(e), profile_id=req.profile_id)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e))

    # Encode the structured profile (NOT the raw transcript — we want the
    # encoder to see the schema-organized version where attention can lean
    # on the structured fields).
    t0 = time.perf_counter()
    embedding = encoder.encode_profile(extraction.profile)
    encoding_ms = (time.perf_counter() - t0) * 1000

    log.info(
        "extract.complete",
        profile_id=req.profile_id,
        extraction_ms=extraction.extraction_ms,
        encoding_ms=encoding_ms,
        confidence=extraction.profile.extraction_confidence,
    )

    return ExtractProfileResponse(
        profile=extraction.profile,
        embedding=embedding.tolist(),
        extraction_ms=extraction.extraction_ms,
        encoding_ms=encoding_ms,
        adapter_version=encoder.adapter_version,
    )
