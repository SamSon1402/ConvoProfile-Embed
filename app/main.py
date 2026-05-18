"""ConvoProfile-Embed · FastAPI entrypoint."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
import structlog

from app.api import profile, health
from app.core.config import settings
from app.extraction.extractor import ProfileExtractor
from app.services.profile_encoder import ProfileEncoder

log = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Boot order: extractor (cheap), encoder (loads ~440MB of weights).
    
    Both must be ready before /readyz returns 200, so the load balancer
    doesn't send traffic mid-load.
    """
    log.info("boot.start", env=settings.env, version=settings.version)

    extractor = ProfileExtractor.build()
    encoder = ProfileEncoder.load(
        base_model_name=settings.base_encoder_model,
        lora_path=settings.lora_adapter_path,
    )

    app.state.extractor = extractor
    app.state.encoder = encoder

    log.info(
        "boot.ready",
        extractor_mode="stub" if extractor._stub_mode else "live",
        encoder_lora=encoder.adapter_version,
    )

    yield

    log.info("shutdown.complete")


app = FastAPI(
    title="ConvoProfile-Embed",
    version=settings.version,
    description="Turn Dex voice-agent transcripts into matchable embeddings.",
    lifespan=lifespan,
)

app.include_router(health.router, tags=["health"])
app.include_router(profile.router, prefix="/v1", tags=["profile"])
