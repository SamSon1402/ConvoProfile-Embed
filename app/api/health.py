"""Liveness + readiness endpoints."""
from fastapi import APIRouter, Request, status

router = APIRouter()


@router.get("/healthz", status_code=status.HTTP_200_OK)
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request):
    extractor = getattr(request.app.state, "extractor", None)
    encoder = getattr(request.app.state, "encoder", None)
    if extractor is None or encoder is None:
        return {"status": "loading", "ready": False}, status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "status": "ready",
        "ready": True,
        "encoder_adapter": encoder.adapter_version,
        "extractor_mode": "stub" if extractor._stub_mode else "live",
    }
