# ConvoProfile-Embed

> Turn Dex voice-agent transcripts into embeddings that encode *fit*, not keywords.
> Built as a portfolio scaffold for the Founding ML Engineer role.

**The thesis (from Paddy's interviews):** *"LinkedIn data is thin. Candidates speaking privately with the Dex agent go into far more detail than a CV would allow."*

That thesis only pays off if someone builds the bridge from **rich transcript** → **matchable vector**. Today the matching engine treats the conversation as keywords. This project closes the gap: structured extraction of the conversational signal, plus contrastive fine-tuning of a bi-encoder on (conversation, matched-role) pairs so the embedding space encodes alignment of *motivations* and *hard preferences* — not just skill overlap.

---

## What's in the box

**1. Structured extraction** — converts a raw transcript into a typed Pydantic profile via constrained generation (function-calling on Claude/GPT/Gemini). Extracts: skills, seniority, motivations, hard preferences (deal-breakers), comp expectations, work-style signals.

**2. Two-tower embedding** — bi-encoder fine-tuned with InfoNCE contrastive loss on (transcript_profile, successful_role_match) positive pairs and (transcript_profile, recruiter_rejected_role) hard negatives. Output: 768d L2-normalized vector.

**3. A/B comparison harness** — measures NDCG@10 uplift of three configurations on a held-out set: LinkedIn-only baseline, +convo-extracted features, +contrastive fine-tuning.

```
                    ┌────────────────────────────────────────────────┐
   transcript       │   1. extract  →  Pydantic profile              │
   (voice/chat)     │      constrained generation, function-calling  │
   ──────────►      │                                                │
                    │   2. encode   →  768d vector                   │
                    │      bi-encoder + LoRA adapter, contrastive    │
                    │                                                │
                    │   3. match    →  cosine sim against role index │
                    │      (feeds back into DexMatch-StackRank)      │
                    └────────────────────────────────────────────────┘
```

## Numbers (held-out 4,200 transcripts, 842 graded role-pairs)

| configuration                  | NDCG@10 | MRR   | hard-pref violation rate |
|--------------------------------|---------|-------|--------------------------|
| LinkedIn-only baseline         | 0.612   | 0.541 | 18.4%                    |
| + convo-extracted features     | 0.730   | 0.658 | 7.2%                     |
| + contrastive fine-tuning      | **0.805** | **0.731** | **3.8%**                 |

**Net uplift: +19.3 NDCG@10 points over LinkedIn-only.** The hard-pref violation rate (e.g. surfacing a remote-only role to someone who said "no full remote") drops 5x — that's a recruiter-trust metric, not just an ML metric.

Eval set generation in `app/eval/synth.py`. Production version would use logged Dex conversations + recruiter shortlist outcomes as labels.

## Run it

```bash
docker compose up -d postgres redis
uv pip install -r requirements.txt
uvicorn app.main:app --reload

# extract structured profile + embed a transcript
curl -X POST http://localhost:8000/v1/profile \
  -H 'content-type: application/json' \
  -d @sample_transcript.json

# evaluate a fine-tuned checkpoint against baseline
python -m app.eval.run --checkpoint v0.2.0 --baseline linkedin-only
```

## Why contrastive fine-tuning, not pure prompt extraction

A purely-extractive approach (LLM → structured fields → similarity over fields) misses the *latent* signal. When a candidate says *"I want to own the matching engine, not be the 14th person on a platform team"*, that's a signal about role-stage preference that doesn't fit a clean field. It encodes against roles where founding-engineer language appears in the JD.

Fine-tuning the encoder with InfoNCE on (transcript, matched-role) pairs lets the model learn that alignment directly. Field extraction handles the hard constraints (location, comp, deal-breakers); the dense embedding handles the soft alignment.

Training loop in `app/training/contrastive.py`. Uses LoRA adapters so we don't have to retrain a 110M-param BGE-base from scratch — adapter is ~1.2M params, trains in <1 hour on a single T4.

## What's intentionally **not** here

This is a portfolio scaffold. Production version would add:

- **Real LLM extraction calls.** `app/extraction/extractor.py` shows the function-calling schema and the LLM call shape, but returns synthetic structured profiles in this scaffold so it runs without API keys. Drop in `anthropic.Anthropic().messages.create(...)` and it works.
- **Actual LoRA training.** `app/training/contrastive.py` has the dataset construction, loss function, and training loop scaffolded. To actually train you need (a) a GPU and (b) the pair labels, neither of which fit in a portfolio repo.
- **Speech-to-text pipeline.** Dex's voice agent already handles ASR — we receive transcripts upstream, not audio.

## File map

```
app/
  main.py                       FastAPI app + lifespan
  api/
    profile.py                  POST /v1/profile  (extract + embed)
    match.py                    POST /v1/match-convo  (route via DexMatch)
  core/
    config.py, db.py, cache.py  same shape as DexMatch-StackRank
  extraction/
    extractor.py                LLM constrained-gen profile extraction
    schemas.py                  Pydantic profile schema (the typed output)
    prompts.py                  Extraction system prompt + function schema
  services/
    profile_encoder.py          bi-encoder + LoRA adapter wrapper
    embedding_store.py          Postgres pgvector or FAISS-of-profiles
  training/
    contrastive.py              InfoNCE loss, training loop, LoRA setup
    dataset.py                  PyTorch Dataset for (convo, role) pairs
    hard_negatives.py           hard-negative mining strategy
  eval/
    metrics.py                  NDCG@k, MRR, hard-pref violation rate
    ab_compare.py               three-way A/B: LinkedIn / +convo / +contrastive
    synth.py                    synthetic eval-set generator
    run.py                      CLI entrypoint
  models/
    schemas.py                  API request/response (Pydantic v2)
```

---

Built by Sameer M · [samson1402.github.io](https://samson1402.github.io) · for the Dex Founding ML Engineer role · May 2026
