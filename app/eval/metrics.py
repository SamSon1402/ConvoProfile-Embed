"""Ranking metrics + hard-preference violation rate.

NDCG@k and MRR are the standard ML metrics. We also track hard-pref violation
rate because it's the metric a recruiter actually cares about: when a candidate
said "no full remote" and we surface a remote-only role, that's a trust
violation regardless of what NDCG says.

A model that scores 0.85 NDCG@10 with 15% hard-pref violations is *worse* in
production than a model at 0.80 with 3% violations — recruiters lose faith
in the system the first time it surfaces something the candidate said no to.
"""
import math
from typing import Iterable
import numpy as np


def ndcg_at_k(predicted: list[int], relevant: dict[int, float], k: int) -> float:
    """Normalized DCG at k. Same impl as Project 1 for consistency."""
    gains = [relevant.get(pid, 0.0) for pid in predicted[:k]]
    actual = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal_order = sorted(relevant.values(), reverse=True)[:k]
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(ideal_order))
    return actual / ideal if ideal > 0 else 0.0


def mrr(predicted: list[int], relevant: dict[int, float], min_grade: float = 1.0) -> float:
    for i, pid in enumerate(predicted):
        if relevant.get(pid, 0.0) >= min_grade:
            return 1.0 / (i + 1)
    return 0.0


def hard_pref_violation_rate(
    surfaced_roles: list[dict],
    profile_hard_prefs: list[dict],
) -> float:
    """Fraction of surfaced roles that violate at least one hard preference.

    Args:
        surfaced_roles: list of role dicts with keys like 'location', 'work_arrangement', etc.
        profile_hard_prefs: list of {'kind': str, 'value': str, 'direction': 'require'|'avoid'}

    Returns:
        float in [0, 1]: fraction of surfaced roles violating any hard pref.
        A lower number is better; recruiters lose trust above ~5%.
    """
    if not surfaced_roles:
        return 0.0

    violations = 0
    for role in surfaced_roles:
        for pref in profile_hard_prefs:
            if _violates(role, pref):
                violations += 1
                break  # one violation per role is enough; don't double-count
    return violations / len(surfaced_roles)


def _violates(role: dict, pref: dict) -> bool:
    """Does this role violate a single hard preference?

    Simple substring match for the scaffold. Production version uses
    canonical mappings (e.g. 'London' matches 'Greater London', 'London, UK').
    """
    role_val = str(role.get(pref["kind"], "")).lower()
    pref_val = pref["value"].lower()
    if pref["direction"] == "require":
        return pref_val not in role_val
    else:  # 'avoid'
        return pref_val in role_val


def mean_metric(runs: Iterable, metric_fn, **kwargs) -> float:
    """Average a per-query metric across an eval set."""
    runs = list(runs)
    if not runs:
        return 0.0
    return float(np.mean([metric_fn(*r, **kwargs) for r in runs]))
