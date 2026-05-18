-- ConvoProfile-Embed schema.
-- Each row is one extracted candidate profile + its embedding.
--
-- We store embeddings in pgvector rather than a separate vector DB because
-- (a) at <1M profiles pgvector is plenty fast, (b) keeping profile metadata
-- and embedding in the same row eliminates a class of consistency bugs, and
-- (c) one fewer system to operate.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS profiles (
    profile_id            INTEGER PRIMARY KEY,
    transcript_id         TEXT NOT NULL,
    extracted_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Structured fields (the extraction output)
    current_role          TEXT NOT NULL,
    years_experience      INTEGER NOT NULL,
    seniority             TEXT NOT NULL CHECK (seniority IN ('junior','mid','senior','staff','principal')),
    location              TEXT NOT NULL,
    work_arrangement      TEXT NOT NULL,
    motivations           TEXT[] NOT NULL DEFAULT '{}',
    work_style            TEXT[] NOT NULL DEFAULT '{}',
    role_stage_preference TEXT NOT NULL DEFAULT 'any',
    skills                TEXT[] NOT NULL DEFAULT '{}',

    -- Hard prefs serialized as JSONB so we can index + query them
    hard_preferences      JSONB NOT NULL DEFAULT '[]'::jsonb,
    comp                  JSONB,

    -- The encoder output. 768d matches BGE-base; bump to 1024 for BGE-large.
    embedding             vector(768),

    -- Provenance
    extraction_model      TEXT NOT NULL,
    extraction_confidence REAL NOT NULL,
    adapter_version       TEXT
);

-- ANN index for cosine similarity. HNSW with sensible defaults; tune m and
-- ef_construction higher if recall is more important than build time.
CREATE INDEX IF NOT EXISTS profiles_embedding_hnsw
    ON profiles USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS profiles_location_idx ON profiles (location);
CREATE INDEX IF NOT EXISTS profiles_seniority_idx ON profiles (seniority);
CREATE INDEX IF NOT EXISTS profiles_hard_prefs_gin ON profiles USING GIN (hard_preferences);
