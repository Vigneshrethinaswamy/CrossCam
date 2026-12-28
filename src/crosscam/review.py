"""Rank possible sightings of a watched person and keep the reviewer's decisions."""
from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import datetime

import numpy as np

from .identity import cannot_link
from .models import Tracklet

SCHEMA = """CREATE TABLE IF NOT EXISTS reviews(
  run_id INTEGER, anchor TEXT, tracklet_id TEXT, decision TEXT, decided TEXT,
  PRIMARY KEY(run_id, anchor, tracklet_id))"""


def decisions(db: sqlite3.Connection, run_id: int, anchor: str) -> dict[str, str]:
    db.execute(SCHEMA)
    return dict(db.execute("SELECT tracklet_id, decision FROM reviews "
                           "WHERE run_id=? AND anchor=?", (run_id, anchor)))


def decide(db, run_id: int, anchor: str, tracklet_id: str, decision: str | None) -> None:
    """Save "yes" or "no"; None withdraws an earlier answer."""
    with db:
        db.execute(SCHEMA)
        db.execute("DELETE FROM reviews WHERE run_id=? AND anchor=? AND tracklet_id=?",
                   (run_id, anchor, tracklet_id))
        if decision:
            db.execute("INSERT INTO reviews VALUES(?,?,?,?,?)", (
                run_id, anchor, tracklet_id, decision,
                datetime.now().isoformat(timespec="seconds")))


def similarity(a: Sequence[float], b: Sequence[float]) -> float:
    first, second = np.asarray(a, float), np.asarray(b, float)
    scale = np.linalg.norm(first) * np.linalg.norm(second)
    return float(first @ second / scale) if scale > 0 else 0.0


def candidates(
    tracklets: dict[str, Tracklet], groups: dict[str, int], anchor: str,
    answers: dict[str, str], conflicts: set[frozenset[str]] | None = None,
    minimum: float = 0.6, max_gap_seconds: float = 180.0,
) -> list[dict]:
    """Unreviewed tracks that could be the anchor person, strongest first.

    The gallery is the anchor plus tracks the reviewer confirmed, never the
    model's own guesses. A track is offered if it looks similar enough or the
    model already grouped it with the anchor.
    """
    gallery = [anchor] + [k for k, v in answers.items() if v == "yes" and k != anchor]
    found = []
    for key, track in tracklets.items():
        if key in gallery or key in answers:
            continue
        if any(cannot_link(track, tracklets[g], float("inf"), conflicts) for g in gallery):
            continue
        nearest = min(
            max(track.start_time, tracklets[g].start_time)
            - min(track.end_time, tracklets[g].end_time) for g in gallery)
        score, best = max((similarity(track.embedding, tracklets[g].embedding), g)
                          for g in gallery)
        grouped = groups.get(key) == groups.get(anchor)
        if score < minimum and not grouped:
            continue
        checks = {"looks alike": score >= minimum, "model grouped": grouped,
                  "timing plausible": nearest <= max_gap_seconds}
        found.append({"track": key, "score": score, "closest": best, "gap": nearest,
                      "checks": checks, "passed": sum(checks.values())})
    return sorted(found, key=lambda c: (-c["passed"], -c["score"], c["track"]))
