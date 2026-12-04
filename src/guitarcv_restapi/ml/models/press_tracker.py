class PressTracker:
    """Track each pressed string/fret independently after it remains stable."""

    def __init__(self, min_stable, grace=2, min_event_sec=0.08, merge_gap_sec=0.15):
        self.min_stable = min_stable
        self.grace = grace
        self.min_event_sec = min_event_sec
        self.merge_gap_sec = merge_gap_sec
        self.streak, self.first_seen, self.miss = {}, {}, {}
        self.active, self.events, self.last_events = {}, [], {}

    def update(self, t, keys):
        keys = set(keys)

        for k in list(self.streak):
            if k in keys:
                self.streak[k] += 1
                self.miss[k] = 0
            else:
                self.miss[k] = self.miss.get(k, 0) + 1
                if self.miss[k] > self.grace:
                    self._close(k, t)
                    del self.streak[k], self.first_seen[k], self.miss[k]

        for k in sorted(keys):
            if k not in self.streak:
                self.streak[k] = 1
                self.first_seen[k] = t
                self.miss[k] = 0

        for k, count in self.streak.items():
            if count >= self.min_stable and k not in self.active:
                self.active[k] = self.first_seen[k]

    def _close(self, key, t):
        start = self.active.pop(key, None)
        if start is None:
            return

        dur = t - start
        if dur >= self.min_event_sec:
            pressed = [{"string": key[0], "fret": key[1]}]
            previous = self.last_events.get(key)
            if previous and (start - previous["end_sec"]) <= self.merge_gap_sec:
                previous["end_sec"] = round(t, 3)
            else:
                event = {
                    "start_sec": round(start, 3),
                    "end_sec": round(t, 3),
                    "pressed": pressed,
                }
                self.events.append(event)
                self.last_events[key] = event

    def finish(self, t):
        for key in list(self.active):
            self._close(key, t)
