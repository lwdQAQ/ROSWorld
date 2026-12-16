"""Buffer actual device events until a complete, released gesture is known."""

import math


DEFAULT_TIMING_LIMITS = {
    "absolute_error_s": 0.05,
    "relative_error": 0.2,
    "absolute_error_policy": "warn",
    "relative_error_policy": "warn",
}


class InputTimingError(RuntimeError):
    """Fatal episode quality error; retrying a GUI action cannot repair it."""

    fatal_episode = True


def check_receipt(events, receipt, limits, allow_open=False):
    """Check paired holds and adjacent intervals, including dispatch uncertainty.

    These are guest dispatch measurements, not application-consumption timestamps.
    A common delay before the first event is intentionally not an error.
    allow_open: a freeze-point flush may end with keys/buttons still held, and may
    release holds whose down was delivered by an earlier flush.
    """
    failures, warnings = [], []
    try:
        starts = receipt["guest_started_offsets_s"]
        ends = receipt["guest_offsets_s"]
        count = len(events)
        if (
            receipt["event_count"] != count
            or len(starts) != count
            or len(ends) != count
        ):
            raise ValueError("Receipt event count mismatch")
        if not all(
            type(t) in (int, float) and math.isfinite(t) and t >= 0
            for t in [*starts, *ends]
        ):
            raise ValueError("Invalid receipt timestamps")
        if any(a > b for a, b in zip(starts, ends)) or any(
            ends[i - 1] > starts[i] for i in range(1, count)
        ):
            raise ValueError("Non-monotonic receipt timestamps")
        pairs = [(i - 1, i, "interval") for i in range(1, count)]
        held = {}
        for i, event in enumerate(events):
            if ends[i] - starts[i] > limits["absolute_error_s"]:
                target = warnings if limits.get("absolute_error_policy", "hard") == "warn" else failures
                target.append(
                    {
                        "kind": "dispatch_uncertainty",
                        "event": i,
                        "duration_s": ends[i] - starts[i],
                    }
                )
            if event["kind"] in {"key", "button"}:
                identity = (event["kind"], event.get("key") or event.get("button"))
                if event["down"]:
                    held[identity] = i
                elif identity in held:
                    pairs.append((held.pop(identity), i, "hold"))
                elif not allow_open:
                    raise ValueError("Release without down in gesture receipt")
                # else: the down was delivered by an earlier freeze-point flush.
        if held and not allow_open:
            raise ValueError("Incomplete gesture receipt")
        for first, last, kind in pairs:
            expected = events[last]["sim_time"] - events[first]["sim_time"]
            tolerance = limits["absolute_error_s"]
            if kind == "hold" and limits.get("relative_error_policy", "hard") == "hard":
                tolerance = min(tolerance, expected * limits["relative_error"])
            # Simultaneous edges still incur sequential dispatch overhead.
            if expected == 0:
                tolerance = limits["absolute_error_s"]
            # Bound the duration using both sides of each dispatch call.
            low, high = starts[last] - ends[first], ends[last] - starts[first]
            if max(abs(low - expected), abs(high - expected)) > tolerance + 1e-9:
                target = warnings if limits.get("absolute_error_policy", "hard") == "warn" else failures
                target.append(
                    {
                        "kind": kind,
                        "first": first,
                        "last": last,
                        "expected_s": expected,
                        "actual_bounds_s": [low, high],
                        "tolerance_s": tolerance,
                        "error_bound_s": max(abs(low - expected), abs(high - expected)),
                    }
                )
            if kind == "hold" and expected > 0 and limits.get("relative_error_policy", "hard") == "warn":
                error = max(abs(low - expected), abs(high - expected))
                if error > expected * limits["relative_error"] + 1e-9:
                    warnings.append({
                        "kind": "relative_hold_error", "first": first, "last": last,
                        "expected_s": expected, "actual_bounds_s": [low, high],
                        "error_bound_s": error, "relative_error_bound": error / expected,
                        "relative_tolerance": limits["relative_error"],
                    })
    except (KeyError, TypeError, ValueError) as error:
        failures.append({"kind": "invalid_receipt", "error": str(error)})
    return {
        "passed": not failures, "within_limits": not failures and not warnings,
        "failures": failures, "warnings": warnings,
    }


class CompletedGesture:
    def __init__(self):
        self.events = []
        self.held = set()
        self.last_time = -math.inf

    def push(self, event):
        stamp = event["sim_time"]
        if not math.isfinite(stamp) or stamp < self.last_time:
            raise ValueError("Input timestamps must be finite and monotonic")
        if event["kind"] in {"key", "button"}:
            identity = event.get("key") or event.get("button")
            if event["down"]:
                if identity in self.held:
                    raise ValueError("Duplicate input down")
                self.held.add(identity)
            else:
                if identity not in self.held:
                    raise ValueError("Input release without down")
                self.held.remove(identity)
        self.last_time = stamp
        self.events.append(dict(event))
        if self.held:
            return None
        ready, self.events = self.events, []
        return ready

    def clear(self):
        self.events.clear()
        self.held.clear()


class InputStream:
    """One ordered stream of guest-level edges for keyboard AND mouse.

    Events are buffered in true physical order (sim time) and delivered only at
    freeze points (observation snapshots), as one timed replay. A held key or
    button never withholds other events past a freeze point: the flushed prefix
    delivers its down and the guest keeps it held until a later flush delivers
    the up. Identities are (kind, name) so arrow keys never alias buttons.
    """

    def __init__(self):
        self.events = []          # undelivered guest events, physical order
        self.held = set()         # physically held identities (delivered or not)
        self.guest_held = set()   # identities whose down has reached the guest
        self.guest_since = {}     # guest key name -> sim time of its delivered down
        self.last_flush_time = None  # sim time of the last freeze-point flush
        self.last_time = -math.inf

    def copy(self):
        other = InputStream()
        other.events = [dict(e) for e in self.events]
        other.held = set(self.held)
        other.guest_held = set(self.guest_held)
        other.guest_since = dict(self.guest_since)
        other.last_flush_time = self.last_flush_time
        other.last_time = self.last_time
        return other

    def push(self, event):
        stamp = event["sim_time"]
        if not math.isfinite(stamp) or stamp < self.last_time:
            raise ValueError("Input timestamps must be finite and monotonic")
        if event["kind"] in {"key", "button"}:
            identity = (event["kind"], event.get("key") or event.get("button"))
            if event["down"]:
                if identity in self.held:
                    raise ValueError("Duplicate input down")
                self.held.add(identity)
            else:
                if identity not in self.held:
                    raise ValueError("Input release without down")
                self.held.remove(identity)
        self.last_time = stamp
        self.events.append(dict(event))

    def delivered(self, events):
        """Commit a successfully delivered prefix."""
        if self.events[: len(events)] != events:
            raise ValueError("Delivered events are not the buffered prefix")
        for event in events:
            if event["kind"] in {"key", "button"}:
                identity = (event["kind"], event.get("key") or event.get("button"))
                (self.guest_held.add if event["down"] else self.guest_held.discard)(identity)
                if event["kind"] == "key":
                    if event["down"]:
                        self.guest_since[event["key"]] = event["sim_time"]
                    else:
                        self.guest_since.pop(event["key"], None)
        self.events = self.events[len(events):]

    def clear(self):
        self.events.clear()
        self.held.clear()
        self.guest_held.clear()
        self.guest_since.clear()


def migrate_legacy_gestures(key_gesture, mouse_gesture):
    """Pre-2026-11-06 checkpoints: per-device CompletedGesture buffers -> one stream.

    Completed gestures were dispatched whole, so nothing buffered had reached the
    guest (guest_held is empty). Same-tick ties keep keyboard before mouse, which
    is the order robot_env generated them in.
    """
    stream = InputStream()
    tagged = [(e["sim_time"], 0, i, e) for i, e in enumerate(key_gesture.get("events", []))]
    tagged += [(e["sim_time"], 1, i, e) for i, e in enumerate(mouse_gesture.get("events", []))]
    stream.events = [dict(e) for *_, e in sorted(tagged, key=lambda t: t[:3])]
    stream.held = {("key", k) for k in key_gesture.get("held", ())} | {
        ("button", b) for b in mouse_gesture.get("held", ())
    }
    times = [g.get("last_time", -math.inf) for g in (key_gesture, mouse_gesture)]
    stream.last_time = max(t if isinstance(t, (int, float)) else -math.inf for t in times)
    return stream
