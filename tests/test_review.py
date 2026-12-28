import sqlite3

from crosscam.models import Tracklet
from crosscam.review import candidates, decide, decisions


def test_reviewer_answers_drive_the_queue():
    tracks = {k: Tracklet(k, k.split(":")[0], s, s + 5, v) for k, s, v in [
        ("G506:1", 0, [1, 0]), ("G508:1", 3, [1, 0.1]), ("G509:1", 9, [0, 1])]}
    groups = {"G506:1": 1, "G508:1": 1, "G509:1": 2}
    db = sqlite3.connect(":memory:")
    first = candidates(tracks, groups, "G506:1", decisions(db, 1, "G506:1"))
    assert [c["track"] for c in first] == ["G508:1"] and first[0]["passed"] == 3
    decide(db, 1, "G506:1", "G508:1", "no")
    assert not candidates(tracks, groups, "G506:1", decisions(db, 1, "G506:1"))
    decide(db, 1, "G506:1", "G508:1", None)
    assert decisions(db, 1, "G506:1") == {}
