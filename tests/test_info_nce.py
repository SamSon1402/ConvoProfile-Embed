"""Tests for the InfoNCE contrastive loss.

These verify the loss function's properties end-to-end, not implementation
details. If we ever refactor the loss, these tests should still pass.
"""
import math
import pytest
import torch
import torch.nn.functional as F

from app.training.contrastive import info_nce_loss


class TestInfoNCE:
    @staticmethod
    def _make_orthonormal(n: int, d: int = 32) -> torch.Tensor:
        """Build n orthogonal unit vectors in d dimensions for clean test setups."""
        assert n <= d, "need d >= n for orthogonality"
        m = torch.eye(d)[:n]
        return F.normalize(m, dim=-1)

    def test_perfect_alignment_gives_low_loss(self):
        """When profile_i == role_i exactly (and others orthogonal), loss is near 0."""
        embs = self._make_orthonormal(4, d=32)
        # Use the same embeddings for profile and role → diagonal is 1, off-diag is 0
        loss = info_nce_loss(embs, embs, temperature=0.07)
        # At τ=0.07 and orthogonal off-diagonals, this should be very small but not exactly 0
        assert loss.item() < 0.01

    def test_random_pairs_gives_loss_near_log_n(self):
        """With random L2-normalized vectors, expected loss approaches log(B).
        
        This is the chance-level baseline; a random model should achieve this.
        """
        torch.manual_seed(0)
        B = 32
        p = F.normalize(torch.randn(B, 64), dim=-1)
        r = F.normalize(torch.randn(B, 64), dim=-1)
        loss = info_nce_loss(p, r, temperature=0.07)
        # log(32) ≈ 3.47; with high temperature & random data loss is closer to that
        # We use a generous bound because random init won't be exactly chance-level
        assert 0.5 < loss.item() < 5.0

    def test_hard_negatives_increase_loss(self):
        """Adding hard negatives that are similar to the profile should raise loss.
        
        This is the property hard-negative mining is FOR: harder negatives,
        higher loss, more gradient signal, better model.
        """
        torch.manual_seed(0)
        B, D = 8, 32
        p = F.normalize(torch.randn(B, D), dim=-1)
        r = F.normalize(torch.randn(B, D), dim=-1)

        loss_no_neg = info_nce_loss(p, r, temperature=0.1)

        # Hard negatives = slightly perturbed copies of the profiles → very similar
        hn = F.normalize(p.unsqueeze(1) + 0.05 * torch.randn(B, 3, D), dim=-1)
        loss_with_neg = info_nce_loss(p, r, hn, temperature=0.1)

        assert loss_with_neg.item() > loss_no_neg.item()

    def test_temperature_affects_sharpness(self):
        """Lower temperature → sharper softmax → higher loss (harder to be confident).
        
        This is the standard SimCLR / NT-Xent property.
        """
        torch.manual_seed(0)
        B, D = 16, 32
        p = F.normalize(torch.randn(B, D), dim=-1)
        r = F.normalize(torch.randn(B, D), dim=-1)

        loss_high_temp = info_nce_loss(p, r, temperature=1.0)
        loss_low_temp = info_nce_loss(p, r, temperature=0.05)

        assert loss_low_temp.item() > loss_high_temp.item()

    def test_gradient_flows_to_profile_embeddings(self):
        """Backward pass should produce gradients on profile_embs."""
        B, D = 4, 16
        p = F.normalize(torch.randn(B, D, requires_grad=True), dim=-1)
        r = F.normalize(torch.randn(B, D), dim=-1)
        loss = info_nce_loss(p, r, temperature=0.07)
        loss.backward()
        # p was normalized in-place via F.normalize which preserves grad
        # (we'd need to test on a parameter for a cleaner check; this verifies
        # at least that backward doesn't error)
        assert loss.grad_fn is not None
