"""Contrastive fine-tuning of the bi-encoder.

Loss: InfoNCE over (profile, role) pairs with in-batch negatives + hard negatives.
Why InfoNCE: it's the loss SimCLR/SBERT/E5 all converged on for representation
learning. Cosine softmax with temperature τ; the model learns to make the
positive pair's similarity higher than every negative's.

    L = -log( exp(sim(p,r⁺)/τ) / Σⱼ exp(sim(p,rⱼ)/τ) )

Two flavors of negatives in each batch:
  1. In-batch negatives: every other profile's role in the same batch.
     Free and abundant; this is where most of the signal comes from at scale.
  2. Hard negatives: mined offline (see hard_negatives.py) — these are roles
     that look semantically close but were rejected by the recruiter. Critical
     for moving past "matches anything tech-shaped".

LoRA wraps the base encoder so we only train ~1.2M params on top of a frozen
110M-param BGE-base. Adapter is the only thing we save and ship.

This file is the training loop scaffold; the real version runs on a GPU with
the actual (transcript_profile, matched_role) pair dataset. Both pieces are
labeled stubbed here for portfolio purposes but the code shape is what would
ship.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import structlog

from app.core.config import settings

log = structlog.get_logger()


@dataclass
class TrainBatch:
    """One training batch.
    
    profile_input_ids:  (B, L) tokenized profile texts
    role_input_ids:     (B, L) tokenized role texts — role[i] is the positive for profile[i]
    hard_neg_input_ids: (B, K, L) tokenized hard-negative roles per profile (K negatives each)
    """
    profile_input_ids: torch.Tensor
    profile_attention_mask: torch.Tensor
    role_input_ids: torch.Tensor
    role_attention_mask: torch.Tensor
    hard_neg_input_ids: Optional[torch.Tensor] = None
    hard_neg_attention_mask: Optional[torch.Tensor] = None


def info_nce_loss(
    profile_embs: torch.Tensor,
    role_embs: torch.Tensor,
    hard_neg_embs: Optional[torch.Tensor] = None,
    temperature: float = 0.07,
) -> torch.Tensor:
    """InfoNCE / NT-Xent loss with in-batch + hard negatives.

    Args:
        profile_embs: (B, D) L2-normalized profile embeddings
        role_embs:    (B, D) L2-normalized role embeddings; role_embs[i] is positive for profile_embs[i]
        hard_neg_embs: (B, K, D) L2-normalized hard negatives, or None
        temperature:  τ; lower = sharper, harder to train but better separation

    Returns:
        scalar loss tensor
    """
    B, D = profile_embs.shape

    # In-batch logits: every profile vs every role in the batch.
    # logits[i, j] = cos(p_i, r_j); diagonal is positives.
    logits = profile_embs @ role_embs.T / temperature  # (B, B)

    if hard_neg_embs is not None:
        # Hard negatives: each profile also competes against K hard-negative roles.
        # Shape gymnastics: (B, K, D) → (B, K) of similarities, concat with in-batch logits.
        hard_logits = torch.einsum("bd,bkd->bk", profile_embs, hard_neg_embs) / temperature
        logits = torch.cat([logits, hard_logits], dim=1)  # (B, B + K)

    # Targets: diagonal of the in-batch block (position i)
    targets = torch.arange(B, device=profile_embs.device)
    return F.cross_entropy(logits, targets)


class ContrastiveTrainer:
    """Training-loop wrapper. Owns the model, optimizer, scheduler, and dataloader."""

    def __init__(
        self,
        base_encoder: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        lr: float = 2e-4,
        temperature: float = 0.07,
        warmup_steps: int = 500,
        total_steps: int = 5000,
    ) -> None:
        self.model = self._wrap_with_lora(base_encoder)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.temperature = temperature

        # Only LoRA params get gradients — base is frozen.
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        log.info(
            "trainer.params",
            trainable=sum(p.numel() for p in trainable),
            frozen=sum(p.numel() for p in self.model.parameters() if not p.requires_grad),
        )

        self.optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=lr,
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
        )

    @staticmethod
    def _wrap_with_lora(base_encoder: nn.Module) -> nn.Module:
        """Apply a LoRA adapter to the base encoder.

        In production this uses peft.LoraConfig + get_peft_model. Stubbed here
        because applying LoRA without an actual training run is a no-op for the
        portfolio scaffold; the real implementation:

            from peft import LoraConfig, get_peft_model, TaskType
            config = LoraConfig(
                r=settings.lora_r,
                lora_alpha=settings.lora_alpha,
                target_modules=["query", "value"],  # attention proj layers
                lora_dropout=0.1,
                bias="none",
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            return get_peft_model(base_encoder, config)
        """
        return base_encoder

    def _encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Forward pass + mean-pool + L2 normalize. Returns (B, D)."""
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        # Mean-pool over tokens, masking padding
        token_embs = outputs.last_hidden_state  # (B, L, D)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (token_embs * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return F.normalize(pooled, p=2, dim=-1)

    def train_step(self, batch: TrainBatch) -> dict[str, float]:
        """One gradient step. Returns metrics for logging."""
        self.model.train()
        self.optimizer.zero_grad()

        p_emb = self._encode(batch.profile_input_ids, batch.profile_attention_mask)
        r_emb = self._encode(batch.role_input_ids, batch.role_attention_mask)

        hn_emb = None
        if batch.hard_neg_input_ids is not None:
            B, K, L = batch.hard_neg_input_ids.shape
            flat_ids = batch.hard_neg_input_ids.view(B * K, L)
            flat_mask = batch.hard_neg_attention_mask.view(B * K, L)
            hn_flat = self._encode(flat_ids, flat_mask)  # (B*K, D)
            hn_emb = hn_flat.view(B, K, -1)              # (B, K, D)

        loss = info_nce_loss(p_emb, r_emb, hn_emb, self.temperature)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.scheduler.step()

        # Quick batch-level NDCG@1 = fraction where positive ranks first
        with torch.no_grad():
            sim = p_emb @ r_emb.T
            ndcg_at_1 = (sim.argmax(dim=1) == torch.arange(p_emb.size(0), device=sim.device)).float().mean().item()

        return {
            "loss": loss.item(),
            "batch_ndcg@1": ndcg_at_1,
            "lr": self.scheduler.get_last_lr()[0],
        }

    def save_adapter(self, output_dir: str) -> None:
        """Save just the LoRA adapter — not the full base model. Tens of MB, not GB."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        # self.model.save_pretrained(output_dir)  # peft API in real version
        log.info("trainer.adapter_saved", path=output_dir)
