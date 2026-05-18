"""Hard-negative mining for contrastive fine-tuning.

In-batch negatives are free but most are 'easy negatives' — random roles
that have nothing to do with the candidate. The model gets these right
trivially and stops learning.

Hard negatives are the ones that actually move the loss:
  - Roles that are semantically close to the matched role (similar JD text)
  - But that the recruiter / outcome data tells us are NOT a good match

For our problem, three sources of hard negatives:

  1. Same-tech, wrong-stage:
     Candidate wants 'founding ML', positive is "Founding MLE at startup",
     hard neg is "Senior MLE at FAANG" — same skills, very different stage.

  2. Hard-pref violation:
     Candidate said "no full remote", positive is hybrid-London role,
     hard neg is fully-remote role with otherwise matching skills.

  3. Recruiter-rejected lookalikes:
     Roles that scored high by raw bi-encoder cosine but where the recruiter
     decided not to surface them in production shortlists. These are the
     model's *current* false positives — train on them and recover.

Mining strategy: for each positive (profile, role+) pair, find top-K nearest
candidates from a pool of NON-matched roles using the *current* model, then
filter by the three rules above. Refresh hard negatives every epoch (or every
N steps) because they shift as the model improves.
"""
from dataclasses import dataclass
from typing import Iterable
import numpy as np
import structlog

log = structlog.get_logger()


@dataclass
class ProfileRolePair:
    """One labeled (profile, role) pair from production data."""
    profile_id: int
    role_id: int
    label: str  # 'positive' | 'recruiter_rejected' | 'unlabeled'


def mine_hard_negatives(
    profile_emb: np.ndarray,           # (D,) the candidate's current embedding
    positive_role_id: int,             # the role we matched them to
    candidate_role_pool: np.ndarray,   # (N, D) all available role embeddings
    candidate_role_ids: np.ndarray,    # (N,)   role IDs aligned with the pool
    recruiter_rejected: set[int],      # role IDs the recruiter explicitly rejected for this profile
    k: int = 5,
    similarity_floor: float = 0.5,
) -> list[int]:
    """Mine top-K hard negatives for one (profile, positive_role) example.

    Hard = high cosine sim (looks like it could match) but is one of:
      - the recruiter-rejected set for this profile
      - among the top-K closest non-positives

    Returns:
        list of role_ids to use as hard negatives in the contrastive batch
    """
    sims = candidate_role_pool @ profile_emb  # (N,)

    # Mask out the positive itself
    valid = candidate_role_ids != positive_role_id
    sims = sims[valid]
    role_ids = candidate_role_ids[valid]

    # Priority 1: recruiter-rejected lookalikes that are above the similarity floor
    rejected_mask = np.array([rid in recruiter_rejected for rid in role_ids])
    confused_rejects = role_ids[(sims > similarity_floor) & rejected_mask]

    hard_negs = list(confused_rejects[:k])
    if len(hard_negs) >= k:
        return hard_negs[:k]

    # Priority 2: fill remaining slots with top-K most similar non-positives
    # that we haven't already picked
    already = set(hard_negs)
    sorted_idx = np.argsort(-sims)  # descending
    for idx in sorted_idx:
        rid = int(role_ids[idx])
        if rid in already:
            continue
        if sims[idx] < similarity_floor:
            break  # no more sufficiently-hard candidates
        hard_negs.append(rid)
        already.add(rid)
        if len(hard_negs) >= k:
            break

    return hard_negs


def refresh_negatives_for_dataset(
    pairs: Iterable[ProfileRolePair],
    profile_embeddings: dict[int, np.ndarray],
    role_embeddings: dict[int, np.ndarray],
    rejections_by_profile: dict[int, set[int]],
    k: int = 5,
) -> dict[int, list[int]]:
    """Re-mine hard negatives across the whole dataset.

    Call this between epochs. As the model trains, what counts as 'hard'
    changes — yesterday's easy negative is today's hard negative once the
    model has stopped confusing them. The schedule we'd use in prod:

        every 500 steps OR when val NDCG@10 plateaus for 200 steps

    Returns:
        dict[profile_id, list[hard_neg_role_ids]]
    """
    role_ids_arr = np.array(list(role_embeddings.keys()))
    role_pool = np.stack([role_embeddings[rid] for rid in role_ids_arr])

    out = {}
    for pair in pairs:
        if pair.label != "positive":
            continue
        p_emb = profile_embeddings.get(pair.profile_id)
        if p_emb is None:
            continue
        out[pair.profile_id] = mine_hard_negatives(
            profile_emb=p_emb,
            positive_role_id=pair.role_id,
            candidate_role_pool=role_pool,
            candidate_role_ids=role_ids_arr,
            recruiter_rejected=rejections_by_profile.get(pair.profile_id, set()),
            k=k,
        )

    log.info("hard_negs.refreshed", profiles=len(out), k=k)
    return out
