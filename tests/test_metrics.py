"""Tests for ranking metrics + hard-pref violation rate."""
import pytest

from app.eval.metrics import ndcg_at_k, mrr, hard_pref_violation_rate


class TestNDCG:
    def test_perfect_ranking(self):
        assert ndcg_at_k([1, 2, 3], {1: 3.0, 2: 2.0, 3: 1.0}, k=3) == pytest.approx(1.0)

    def test_reversed_below_perfect(self):
        assert ndcg_at_k([3, 2, 1], {1: 3.0, 2: 2.0, 3: 1.0}, k=3) < 1.0

    def test_empty_relevance_returns_zero(self):
        assert ndcg_at_k([1, 2, 3], {}, k=3) == 0.0


class TestMRR:
    def test_first_position(self):
        assert mrr([1, 2, 3], {1: 1.0}) == 1.0

    def test_second_position(self):
        assert mrr([5, 1, 2], {1: 1.0}) == 0.5

    def test_no_relevant(self):
        assert mrr([1, 2, 3], {}) == 0.0


class TestHardPrefViolation:
    def test_no_violations(self):
        surfaced = [{"location": "London"}, {"location": "London, UK"}]
        prefs = [{"kind": "location", "value": "London", "direction": "require"}]
        assert hard_pref_violation_rate(surfaced, prefs) == 0.0

    def test_all_violations(self):
        surfaced = [{"location": "Berlin"}, {"location": "Paris"}]
        prefs = [{"kind": "location", "value": "London", "direction": "require"}]
        assert hard_pref_violation_rate(surfaced, prefs) == 1.0

    def test_partial_violations(self):
        surfaced = [{"location": "London"}, {"location": "Berlin"}, {"location": "London"}]
        prefs = [{"kind": "location", "value": "London", "direction": "require"}]
        assert hard_pref_violation_rate(surfaced, prefs) == pytest.approx(1/3)

    def test_avoid_direction(self):
        """'Avoid' means the value should NOT be in the role."""
        surfaced = [
            {"work_arrangement": "remote_only"},   # violates 'avoid full_remote'? we match substring
            {"work_arrangement": "hybrid"},
        ]
        prefs = [{"kind": "work_arrangement", "value": "remote", "direction": "avoid"}]
        # First role has 'remote' substring → violates 'avoid remote'
        assert hard_pref_violation_rate(surfaced, prefs) == 0.5

    def test_one_violation_per_role_not_double_counted(self):
        """A role that violates 2 prefs counts as 1 violation, not 2."""
        surfaced = [{"location": "Berlin", "work_arrangement": "remote_only"}]
        prefs = [
            {"kind": "location", "value": "London", "direction": "require"},
            {"kind": "work_arrangement", "value": "remote", "direction": "avoid"},
        ]
        # Both prefs violated, but it's still 1/1 = 100% violation rate, not 200%
        assert hard_pref_violation_rate(surfaced, prefs) == 1.0

    def test_empty_surfaced_returns_zero(self):
        assert hard_pref_violation_rate([], [{"kind": "x", "value": "y", "direction": "require"}]) == 0.0
