"""
rerank.py
---------
k-Reciprocal re-ranking for re-ID (Zhong et al., CVPR 2017, simplified).

Given L2-normalised embeddings, re-scores gallery candidates using the
Jaccard distance between k-reciprocal nearest-neighbour sets.  The final
distance is a weighted blend of the original cosine distance and the
Jaccard-based distance.

Usage:
    from scripts.rerank import rerank

    # distances/indices from an initial FAISS search (cosine / inner-product)
    new_distances, new_indices = rerank(
        query_embs, gallery_embs, initial_indices, initial_distances,
        k1=20, k2=6, lambda_value=0.3,
    )
"""

import numpy as np
import faiss


def _k_reciprocal_neighbours(index: faiss.IndexFlatIP, embs: np.ndarray,
                              k: int) -> list[set[int]]:
    """For each vector, compute its k-reciprocal neighbour set."""
    _, indices = index.search(embs, k + 1)  # +1 because self is included
    forward = [set(row[1:].tolist()) for row in indices]

    reciprocal = []
    for i, fwd_set in enumerate(forward):
        r_set = set()
        for j in fwd_set:
            if j < len(forward) and i in forward[j]:
                r_set.add(j)
        reciprocal.append(r_set)
    return reciprocal


def rerank(
    query_embs: np.ndarray,
    gallery_embs: np.ndarray,
    initial_indices: np.ndarray,
    initial_distances: np.ndarray,
    k1: int = 20,
    k2: int = 6,
    lambda_value: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Re-rank gallery candidates using k-reciprocal Jaccard distance.

    Args:
        query_embs:         (Nq, D) L2-normed query embeddings
        gallery_embs:       (Ng, D) L2-normed gallery embeddings
        initial_indices:    (Nq, K) indices from initial FAISS search
        initial_distances:  (Nq, K) cosine similarities from initial search
        k1:                 neighbourhood size for reciprocal check
        k2:                 expansion neighbourhood size (set to 0 to skip)
        lambda_value:       weight for original distance (0 = pure Jaccard)

    Returns:
        reranked_distances: (Nq, K) re-ranked similarity scores
        reranked_indices:   (Nq, K) re-ranked gallery indices
    """
    n_query = query_embs.shape[0]
    n_gallery = gallery_embs.shape[0]
    k_ret = initial_indices.shape[1]

    # Build a joint index over gallery for reciprocal-neighbour computation
    dim = gallery_embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(gallery_embs)

    # Compute k-reciprocal sets for all gallery vectors
    gallery_reciprocal = _k_reciprocal_neighbours(index, gallery_embs, k1)

    # Optionally expand reciprocal sets with k2-neighbours' reciprocals
    if k2 > 0:
        expanded = []
        for r_set in gallery_reciprocal:
            exp = set(r_set)
            for j in list(r_set):
                if j < len(gallery_reciprocal):
                    r_j = gallery_reciprocal[j]
                    # Only expand if overlap is significant (> half)
                    if len(r_set & r_j) > len(r_j) / 2:
                        exp |= r_j
            expanded.append(exp)
        gallery_reciprocal = expanded

    # For each query, compute k-reciprocal set against gallery
    _, q_nn = index.search(query_embs, k1)
    query_reciprocal = []
    for i in range(n_query):
        fwd = set(q_nn[i].tolist())
        r_set = set()
        for j in fwd:
            # Check if query i is in gallery j's neighbourhood
            # Approximate: check if j's reciprocal set shares enough with query's forward set
            if j < n_gallery and len(fwd & gallery_reciprocal[j]) > len(gallery_reciprocal[j]) / 2:
                r_set.add(j)
        if not r_set:
            # Fallback: use top-k2 neighbours
            r_set = set(q_nn[i, :max(k2, 3)].tolist())
        query_reciprocal.append(r_set)

    # Compute Jaccard distance for each query-candidate pair
    reranked_distances = np.zeros_like(initial_distances)
    reranked_indices = np.zeros_like(initial_indices)

    for i in range(n_query):
        q_rset = query_reciprocal[i]
        candidates = initial_indices[i]
        orig_sims = initial_distances[i]

        jaccard_sims = np.zeros(k_ret, dtype=np.float32)
        for j_idx, g_idx in enumerate(candidates):
            g_rset = gallery_reciprocal[g_idx] if g_idx < n_gallery else set()
            intersection = len(q_rset & g_rset)
            union = len(q_rset | g_rset)
            jaccard_sims[j_idx] = intersection / max(union, 1)

        # Blend: final_sim = lambda * original + (1 - lambda) * jaccard
        final_sims = lambda_value * orig_sims + (1 - lambda_value) * jaccard_sims

        # Re-sort by final similarity (descending)
        order = np.argsort(-final_sims)
        reranked_distances[i] = final_sims[order]
        reranked_indices[i] = candidates[order]

    return reranked_distances, reranked_indices
