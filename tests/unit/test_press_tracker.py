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
            "end_sec": 0.12,
            "pressed": [{"string": 2, "fret": 3}],
        },
        {
            "start_sec": 0.0,
            "end_sec": 0.2,
            "pressed": [{"string": 1, "fret": 2}],
        },
    ]
