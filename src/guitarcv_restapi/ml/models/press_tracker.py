"""Convert visual contact candidates into non-overlapping intervals per string."""
from dataclasses import dataclass
from typing import Iterable


@dataclass
class Held:
    fret: int
    start: float
    misses: int = 0
    absent_since: float | None = None


class PressTracker:
    def __init__(self, min_stable, grace=2, min_event_sec=0.08, merge_gap_sec=0.15):
        self.min_stable = min_stable
        self.grace = grace
        self.min_event_sec = min_event_sec
        self.merge_gap_sec = merge_gap_sec
        self.pending: dict[tuple[int, int], tuple[int, float]] = {}
        self.active: dict[int, Held] = {}
        self.events: list[dict] = []
        self.last_events: dict[int, dict] = {}
        self.last_end: dict[int, float] = {}

    def update(self, t: float, keys: Iterable[tuple[int, int]]) -> None:
        keys = set(keys)
        consecutive = {}
        winners = {}
        for key in keys:
            count, first = self.pending.get(key, (0, t))
            consecutive[key] = (count + 1, first)
            string, fret = key
            # Only confirmed contacts compete. The bridge-side contact wins.
            if count + 1 >= self.min_stable and fret > winners.get(string, -1):
                winners[string] = fret
        self.pending = consecutive

        for string, held in list(self.active.items()):
            if (string, held.fret) in keys:
                held.misses = 0
                held.absent_since = None
            else:
                if not held.misses:
                    held.absent_since = t
                held.misses += 1

            winner = winners.get(string)
            if held.misses > self.grace:
                self._close(string, t)
            elif winner is not None and winner > held.fret:
                self._close(string, consecutive[string, winner][1])

        for string, fret in sorted(winners.items()):
            if string not in self.active:
                first = consecutive[string, fret][1]
                # A lower finger may have remained in place under a higher one.
                self.active[string] = Held(fret, max(first, self.last_end.get(string, first)))

    def _close(self, string: int, t: float) -> None:
        held = self.active.pop(string)
        end = t if held.absent_since is None else min(t, held.absent_since)
        self.last_end[string] = end
        previous = self.last_events.get(string)
        if previous and previous["pressed"][0]["fret"] != held.fret:
            self.last_events.pop(string)
            previous = None
        if end - held.start + 1e-9 < self.min_event_sec:
            return
        if previous and held.start - previous["end_sec"] <= self.merge_gap_sec:
            previous["end_sec"] = round(end, 3)
            return
        event = {
            "start_sec": round(held.start, 3),
            "end_sec": round(end, 3),
            "pressed": [{"string": string, "fret": held.fret}],
        }
        self.events.append(event)
        self.last_events[string] = event

    def finish(self, t: float) -> None:
        """Close a shot or video without carrying candidates across the boundary."""
        for string in list(self.active):
            self._close(string, t)
        self.pending.clear()
        self.last_events.clear()
        self.last_end.clear()
