"""Group camera-local tracklets into global identities, allowing overlapping views."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .models import Tracklet


def contained(a: Sequence[float], b: Sequence[float]) -> float:
    """Share of the smaller box that lies inside the other one."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return max(width, 0) * max(height, 0) / smaller if smaller > 0 else 0.0


def seen_together(
    sightings: dict[str, dict[float, Sequence[float]]], same_box: float = 0.7
) -> set[frozenset[str]]:
    """Pairs from one camera shown as two separate boxes in the same frame."""
    pairs = set()
    ids = sorted(sightings)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if a.split(":")[0] != b.split(":")[0]:
                continue
            shared = sightings[a].keys() & sightings[b].keys()
            if any(contained(sightings[a][t], sightings[b][t]) < same_box for t in shared):
                pairs.add(frozenset((a, b)))
    return pairs


def cannot_link(
    a: Tracklet, b: Tracklet, max_gap_seconds: float,
    conflicts: set[frozenset[str]] | None = None,
) -> bool:
    """One camera cannot show one person twice at once. Other cameras may."""
    gap = max(a.start_time, b.start_time) - min(a.end_time, b.end_time)
    if a.camera_id == b.camera_id:
        if conflicts is None:
            if gap <= 0:
                return True
        elif frozenset((a.tracklet_id, b.tracklet_id)) in conflicts:
            return True
    return gap > max_gap_seconds


def group_identities(
    tracklets: Sequence[Tracklet], threshold: float, max_gap_seconds: float = 180.0,
    conflicts: set[frozenset[str]] | None = None,
) -> dict[str, int]:
    """Average-linkage clustering on cosine similarity with cannot-link constraints."""
    if not tracklets:
        return {}
    vectors = np.asarray([t.embedding for t in tracklets], dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(norms > 0):
        raise ValueError("every tracklet needs a non-zero embedding")
    vectors /= norms
    similarity = vectors @ vectors.T
    size = len(tracklets)
    blocked = [
        [cannot_link(a, b, max_gap_seconds, conflicts) for b in tracklets] for a in tracklets
    ]
    clusters = [[i] for i in range(size)]
    while True:
        best, pair = threshold, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if any(blocked[a][b] for a in clusters[i] for b in clusters[j]):
                    continue
                score = float(similarity[np.ix_(clusters[i], clusters[j])].mean())
                if score >= best:
                    best, pair = score, (i, j)
        if pair is None:
            break
        clusters[pair[0]].extend(clusters.pop(pair[1]))
    clusters.sort(key=lambda c: min((tracklets[i].start_time, tracklets[i].tracklet_id) for i in c))
    return {tracklets[i].tracklet_id: n for n, c in enumerate(clusters, 1) for i in c}


def pairwise_scores(
    predicted: dict[str, int], truth: dict[str, str], cross_camera_only: bool = False
) -> dict[str, float | int]:
    """Score same-person decisions over all pairs of hand-labelled tracklets."""
    ids = sorted(set(predicted) & set(truth))
    tp = fp = fn = 0
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if cross_camera_only and a.split(":")[0] == b.split(":")[0]:
                continue
            said, real = predicted[a] == predicted[b], truth[a] == truth[b]
            tp += said and real
            fp += said and not real
            fn += real and not said
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"labelled": len(ids), "correct": tp, "wrong_merges": fp, "missed": fn,
            "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}
