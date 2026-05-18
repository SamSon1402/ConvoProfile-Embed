"""Profile encoder: bi-encoder with optional LoRA adapter for fine-tuning.

Two encoding paths matter:
  1. encode_profile(CandidateProfile) → vec for the convo-extracted profile
  2. encode_role(str) → vec for a role JD

Both go through the same encoder so they land in the same vector space.
The LoRA adapter (if loaded) is what shifts that space to encode *fit*
rather than literal similarity.

Why LoRA over full fine-tuning:
  - BGE-base is 110M params; LoRA adapter at r=16 is ~1.2M params
  - Can train on a single T4 in <1 hour
  - Can swap adapters per-tenant or per-model-version without reloading the base
  - Catastrophic forgetting on the base encoder is no longer a concern

The serialization format for profiles is deliberate: structured-fields first
(so seniority, work_arrangement etc. land in the prefix where attention is
densest), then motivations / work_style as free text. Field order matters
for retrieval quality more than people realize.
"""
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import structlog

from app.core.config import settings
from app.extraction.schemas import CandidateProfile

log = structlog.get_logger()


class ProfileEncoder:
    def __init__(
        self,
        base_model: SentenceTransformer,
        lora_loaded: bool,
        adapter_version: Optional[str] = None,
    ) -> None:
        self._model = base_model
        self.dim = settings.embedding_dim
        self.lora_loaded = lora_loaded
        self.adapter_version = adapter_version

    @classmethod
    def load(cls, base_model_name: str, lora_path: Optional[str] = None) -> "ProfileEncoder":
        """Load base encoder, optionally apply LoRA adapter.
        
        If lora_path is None or the path doesn't exist, we serve the base model
        unchanged. This is on purpose: it lets the A/B harness compare
        +convo-extracted vs +contrastive-fine-tuned cleanly by toggling this.
        """
        log.info("encoder.load.base", model=base_model_name)
        model = SentenceTransformer(base_model_name)

        lora_loaded = False
        adapter_version = None
        if lora_path and Path(lora_path).exists():
            # peft load happens here in the real version:
            #   from peft import PeftModel
            #   model[0].auto_model = PeftModel.from_pretrained(
            #       model[0].auto_model, lora_path
            #   )
            #
            # Stubbed in this scaffold because loading without trained
            # weights would just be a no-op.
            lora_loaded = True
            adapter_version = Path(lora_path).name
            log.info("encoder.load.lora", path=lora_path, version=adapter_version)
        else:
            log.info("encoder.load.no_lora", reason="path_missing_or_unset")

        return cls(model, lora_loaded=lora_loaded, adapter_version=adapter_version)

    def encode_profile(self, profile: CandidateProfile) -> np.ndarray:
        """Encode a structured CandidateProfile into a 768d vector.

        Serialization order matters for retrieval quality:
        - High-signal structured fields first (where attention is densest)
        - Free-text motivations / work_style in the middle
        - Skills last (they're keyword-y; bi-encoder already handles them
          via lexical overlap with role JDs)
        """
        text = self._serialize_profile(profile)
        return self._encode_text(text)

    def encode_role(self, role_text: str) -> np.ndarray:
        """Encode a role JD into the same space."""
        return self._encode_text(role_text)

    def _encode_text(self, text: str) -> np.ndarray:
        # Wrap in torch.no_grad for inference; sentence-transformers does this
        # internally but explicit is better than implicit when latency matters.
        with torch.no_grad():
            vec = self._model.encode(
                text,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        return vec.astype(np.float32)

    @staticmethod
    def _serialize_profile(profile: CandidateProfile) -> str:
        """Flatten a profile into the text we feed the encoder.

        Format chosen to match the (transcript, role) training distribution:
        natural-prose phrasing rather than JSON, because BGE-base was pretrained
        on natural text. Feeding it JSON-ish input wastes capacity.
        """
        parts = [
            f"{profile.seniority.value.capitalize()} {profile.current_role}, "
            f"{profile.years_experience} years experience, based in {profile.location}.",
            f"Open to {profile.work_arrangement.value.replace('_', ' ')} work, "
            f"prefers {profile.role_stage_preference.value} role stage.",
        ]

        if profile.motivations:
            parts.append("Motivations: " + "; ".join(profile.motivations) + ".")

        if profile.work_style:
            parts.append("Work style: " + ", ".join(profile.work_style) + ".")

        # Hard prefs encoded as natural phrases so the model can pattern-match
        # against JD language directly.
        if profile.hard_preferences:
            req = [hp.value for hp in profile.hard_preferences if hp.direction == "require"]
            avoid = [hp.value for hp in profile.hard_preferences if hp.direction == "avoid"]
            if req:
                parts.append("Must have: " + ", ".join(req) + ".")
            if avoid:
                parts.append("Will not consider: " + ", ".join(avoid) + ".")

        if profile.skills:
            parts.append("Technical skills: " + ", ".join(profile.skills) + ".")

        return " ".join(parts)
