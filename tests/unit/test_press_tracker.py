from guitarcv_restapi.ml.models.press_tracker import PressTracker


def test_press_tracker_emits_independent_note_durations() -> None:
    tracker = PressTracker(
        min_stable=2,
        grace=1,
        min_event_sec=0.08,
        merge_gap_sec=0,
    )

    tracker.update(0.0, {(1, 2), (2, 3)})
    tracker.update(0.04, {(1, 2), (2, 3)})
    tracker.update(0.08, {(1, 2)})
    tracker.update(0.12, {(1, 2)})
    tracker.update(0.16, set())
    tracker.update(0.20, set())
    tracker.finish(0.24)

    assert tracker.events == [
        {
            "start_sec": 0.0,
            "end_sec": 0.08,
            "pressed": [{"string": 2, "fret": 3}],
        },
        {
            "start_sec": 0.0,
            "end_sec": 0.16,
            "pressed": [{"string": 1, "fret": 2}],
        },
    ]


def test_grace_cannot_confirm_sparse_candidates():
    tracker = PressTracker(3)
    for i in range(10):
        tracker.update(i / 30, {(2, 4)} if i in (0, 3, 6) else set())
    tracker.finish(10 / 30)
    assert not tracker.events


def test_confirmed_higher_fret_and_return_do_not_overlap_or_merge():
    tracker = PressTracker(2)
    for i in range(12):
        keys = {(1, 2)}
        if 4 <= i < 8:
            keys.add((1, 5))
        tracker.update(i / 40, keys)
    tracker.finish(.3)
    assert [(e["pressed"][0]["fret"], e["start_sec"], e["end_sec"])
            for e in tracker.events] == [(2, 0, .1), (5, .1, .2), (2, .2, .3)]


def test_end_during_grace_and_reset_between_shots():
    tracker = PressTracker(2)
    for i in range(8):
        if i == 4:
            tracker.finish(.16)
        tracker.update(i * .04, set() if i == 3 else {(1, 2)})
    tracker.finish(.32)
    assert [(e["start_sec"], e["end_sec"]) for e in tracker.events] == [(0, .12), (.16, .32)]
