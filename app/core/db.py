"""Postgres async pool. Same shape as Project 1; queries here are profile-side.

In production we'd share core/db.py between projects via a small shared lib,
but for portfolio independence each project carries its own copy.
"""
from typing import Optional
import asyncpg
import numpy as np
import structlog

from app.core.config import settings

log = structlog.get_logger()


class DBPool:
    def __init__(self) -> None:
        self._pool: Optional[asyncpg.Pool] = None

    async def connect(self) -> None:
        if self._pool is not None:
            return
        self._pool = await asyncpg.create_pool(
            dsn=settings.postgres_dsn,
            min_size=settings.postgres_pool_min,
            max_size=settings.postgres_pool_max,
            command_timeout=30,
        )
        log.info("db.connected")

    async def disconnect(self) -> None:
        if self._pool is None:
            return
        await self._pool.close()
        self._pool = None

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("DB pool not initialized")
        return self._pool

    async def upsert_profile(
        self,
        profile_id: int,
        profile_dict: dict,
        embedding: np.ndarray,
        adapter_version: Optional[str],
    ) -> None:
        """Persist an extracted profile + its embedding.

        Uses ON CONFLICT so re-running extraction on the same transcript_id
        updates rather than creating duplicates. Profile_id is the natural key.
        """
        await self.pool.execute(
            """
            INSERT INTO profiles (
                profile_id, transcript_id, current_role, years_experience,
                seniority, location, work_arrangement, motivations, work_style,
                role_stage_preference, skills, hard_preferences, comp,
                embedding, extraction_model, extraction_confidence, adapter_version
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17)
            ON CONFLICT (profile_id) DO UPDATE SET
                transcript_id = EXCLUDED.transcript_id,
                current_role = EXCLUDED.current_role,
                years_experience = EXCLUDED.years_experience,
                seniority = EXCLUDED.seniority,
                location = EXCLUDED.location,
                work_arrangement = EXCLUDED.work_arrangement,
                motivations = EXCLUDED.motivations,
                work_style = EXCLUDED.work_style,
                role_stage_preference = EXCLUDED.role_stage_preference,
                skills = EXCLUDED.skills,
                hard_preferences = EXCLUDED.hard_preferences,
                comp = EXCLUDED.comp,
                embedding = EXCLUDED.embedding,
                extraction_model = EXCLUDED.extraction_model,
                extraction_confidence = EXCLUDED.extraction_confidence,
                adapter_version = EXCLUDED.adapter_version,
                extracted_at = NOW()
            """,
            profile_id,
            profile_dict["transcript_id"],
            profile_dict["current_role"],
            profile_dict["years_experience"],
            profile_dict["seniority"],
            profile_dict["location"],
            profile_dict["work_arrangement"],
            profile_dict.get("motivations", []),
            profile_dict.get("work_style", []),
            profile_dict.get("role_stage_preference", "any"),
            profile_dict.get("skills", []),
            profile_dict.get("hard_preferences", []),
            profile_dict.get("comp"),
            embedding.tolist(),  # pgvector accepts list of floats
            profile_dict["extraction_model"],
            profile_dict["extraction_confidence"],
            adapter_version,
        )


db_pool = DBPool()
