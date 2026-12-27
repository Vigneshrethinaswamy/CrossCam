from crosscam.identity import group_identities, pairwise_scores, seen_together
from crosscam.models import Tracklet


def track(name, camera, start, end, vector):
    return Tracklet(name, camera, start, end, vector)


def test_overlapping_cameras_can_share_an_identity():
    ids = group_identities([track("a", "G508", 86, 95, [1, 0]),
                            track("b", "G509", 83, 90, [1, 0.01])], 0.8)
    assert ids["a"] == ids["b"]


def test_same_camera_at_the_same_time_never_merges():
    ids = group_identities([track("a", "G506", 176, 201, [1, 0]),
                            track("b", "G506", 176, 201, [1, 0])], 0.8)
    assert ids["a"] != ids["b"]


def test_broken_track_is_rejoined_and_stranger_kept_apart():
    ids = group_identities([track("a", "G506", 0, 5, [1, 0]),
                            track("b", "G506", 7, 9, [1, 0]),
                            track("c", "G508", 8, 12, [0, 1])], 0.8)
    assert ids["a"] == ids["b"] != ids["c"]


def test_pairwise_scores_count_wrong_merges():
    result = pairwise_scores({"a": 1, "b": 1, "c": 1}, {"a": "A", "b": "A", "c": "B"})
    assert (result["correct"], result["wrong_merges"], result["missed"]) == (1, 2, 0)


def test_duplicate_boxes_on_one_person_are_not_a_conflict():
    duplicate = {"G506:1": {1.0: (0, 0, 50, 100)}, "G506:2": {1.0: (0, 0, 50, 60)}}
    two_people = {"G506:1": {1.0: (0, 0, 50, 100)}, "G506:2": {1.0: (80, 0, 130, 100)}}
    assert not seen_together(duplicate)
    assert seen_together(two_people) == {frozenset(("G506:1", "G506:2"))}
