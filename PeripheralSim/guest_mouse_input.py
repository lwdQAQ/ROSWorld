"""Ubuntu/X11 guest input: relative core-pointer offsets and independent buttons."""

from __future__ import annotations

import ctypes as C
import ctypes.util
import math
import time

BUTTONS = {"left": 1, "middle": 2, "right": 3}


AUTOREPEAT_STATE = "/tmp/peripheralsim_autorepeat.json"


class _KeyboardState(C.Structure):
    _fields_ = [("key_click_percent", C.c_int), ("bell_percent", C.c_int),
                ("bell_pitch", C.c_uint), ("bell_duration", C.c_uint),
                ("led_mask", C.c_ulong), ("global_auto_repeat", C.c_int),
                ("auto_repeats", C.c_ubyte * 32)]


def _autorepeat_policy(x11, display):
    """Keep X autorepeat inside replay windows (which run in simulation time).

    The server arms a key's repeat timer at press time and re-arms it with the
    current interval; neither per-key nor RepeatKeys control stops a running
    timer (measured on the OSWorld image). So: replays run at the guest's
    original delay/interval, and a replay that ends with a repeatable key still
    held pushes delay/interval to the protocol maximum (65.535 s). The guest
    then cannot autorepeat while frozen-but-running (before QMP stop, after
    cont, while Isaac simulates); at most the one already-scheduled repeat fires.
    """
    import json, os

    x11.XGetKeyboardControl.argtypes = [C.c_void_p, C.c_void_p]
    x11.XkbGetAutoRepeatRate.argtypes = [C.c_void_p, C.c_uint, C.POINTER(C.c_uint), C.POINTER(C.c_uint)]
    x11.XkbGetAutoRepeatRate.restype = C.c_int
    x11.XkbSetAutoRepeatRate.argtypes = [C.c_void_p, C.c_uint, C.c_uint, C.c_uint]
    x11.XkbSetAutoRepeatRate.restype = C.c_int
    x11.XAutoRepeatOn.argtypes = [C.c_void_p]
    x11.XAutoRepeatOn(display)
    state = None
    if os.path.exists(AUTOREPEAT_STATE):
        with open(AUTOREPEAT_STATE) as stream:
            state = json.load(stream)
        if len(state.get("mask", [])) != 32:
            state = None
    if state is None:
        kb = _KeyboardState()
        x11.XGetKeyboardControl(display, C.byref(kb))
        delay, interval = C.c_uint(), C.c_uint()
        if not x11.XkbGetAutoRepeatRate(display, 0x0100, C.byref(delay), C.byref(interval)):
            delay.value, interval.value = 660, 40
        if delay.value >= 65535:  # our own setting without its state file: image defaults
            delay.value, interval.value = 500, 30
        state = {"global": bool(kb.global_auto_repeat), "delay_ms": delay.value,
                 "interval_ms": interval.value, "mask": list(kb.auto_repeats)}
        with open(AUTOREPEAT_STATE + ".tmp", "w") as stream:
            json.dump(state, stream)
        os.replace(AUTOREPEAT_STATE + ".tmp", AUTOREPEAT_STATE)
    if state["global"]:
        x11.XkbSetAutoRepeatRate(display, 0x0100, state["delay_ms"], state["interval_ms"])
    x11.XSync(display, 0)
    return state


def dispatch(events: list[dict], timed=False, keep_held=False, carry=None):
    """keep_held: a freeze-point flush leaves physically held keys/buttons down.

    carry: keys already held in the guest from an earlier flush, as
    [{"key": name, "since": sim_time_of_down}]; used for autorepeat suspension.
    """
    carry = list(carry or [])
    key_events = [e for e in events if e["kind"] == "key"] + [
        {"kind": "key", "key": c["key"]} for c in carry
    ]
    if timed:
        stamps = [e["sim_time"] for e in events]
        if (
            not stamps
            or not all(math.isfinite(t) for t in stamps)
            or stamps != sorted(stamps)
        ):
            raise ValueError("Require a finite monotonic completed gesture")
    keyboard = None
    if key_events:
        import pyautogui as keyboard

        keyboard.FAILSAFE = False
        keyboard.PAUSE = 0
    x11 = C.CDLL(ctypes.util.find_library("X11") or "libX11.so.6")
    xtest = C.CDLL(ctypes.util.find_library("Xtst") or "libXtst.so.6")
    x11.XOpenDisplay.argtypes = [C.c_char_p]
    x11.XOpenDisplay.restype = C.c_void_p
    x11.XCloseDisplay.argtypes = [C.c_void_p]
    x11.XSync.argtypes = [C.c_void_p, C.c_int]
    x11.XStringToKeysym.argtypes = [C.c_char_p]
    x11.XStringToKeysym.restype = C.c_ulong
    x11.XKeysymToKeycode.argtypes = [C.c_void_p, C.c_ulong]
    x11.XKeysymToKeycode.restype = C.c_ubyte
    # ABI from X11/extensions/XTest.h: display, dx, dy, delay (no screen arg).
    xtest.XTestFakeRelativeMotionEvent.argtypes = [
        C.c_void_p,
        C.c_int,
        C.c_int,
        C.c_ulong,
    ]
    xtest.XTestFakeRelativeMotionEvent.restype = C.c_int
    xtest.XTestFakeButtonEvent.argtypes = [C.c_void_p, C.c_uint, C.c_int, C.c_ulong]
    xtest.XTestFakeButtonEvent.restype = C.c_int
    xtest.XTestFakeKeyEvent.argtypes = [C.c_void_p, C.c_uint, C.c_int, C.c_ulong]
    xtest.XTestFakeKeyEvent.restype = C.c_int
    xtest.XTestQueryExtension.argtypes = [C.c_void_p] + [C.POINTER(C.c_int)] * 4
    xtest.XTestQueryExtension.restype = C.c_int
    key_codes = {}
    if keyboard is not None:
        # Preserve the existing physical-key mapping, resolved before the clock starts.
        platform = getattr(keyboard, "platformModule", None)
        if platform is None:
            platform = keyboard._platformModule
        mapping = platform.keyboardMapping
        for event in key_events:
            if event["kind"] == "key":
                if event["key"].startswith("KP_"):
                    continue
                code = mapping.get(event["key"])
                if not isinstance(code, int) or not 8 <= code <= 255:
                    raise ValueError(f"Unmapped guest key: {event['key']}")
                key_codes[event["key"]] = code
    display = x11.XOpenDisplay(None)
    if not display:
        raise RuntimeError("Cannot connect to the guest X11 display")
    event_base, error_base, major, minor = (C.c_int() for _ in range(4))
    if not xtest.XTestQueryExtension(
        display, C.byref(event_base), C.byref(error_base), C.byref(major), C.byref(minor)
    ):
        x11.XCloseDisplay(display)
        raise RuntimeError("Guest X11 display does not support XTEST")
    try:
        for event in key_events:
            if event["kind"] == "key" and event["key"].startswith("KP_"):
                key = event["key"]
                code = x11.XKeysymToKeycode(
                    display, x11.XStringToKeysym(key.encode("ascii"))
                )
                if not 8 <= code <= 255:
                    raise ValueError(f"Unmapped guest key: {key}")
                key_codes[key] = code
    except Exception:
        x11.XCloseDisplay(display)
        raise
    policy = _autorepeat_policy(x11, display) if timed and keep_held else None
    # Presses that are still held at the freeze but shorter than the repeat delay
    # must never repeat while frozen: arm their timer with the maximal delay.
    quiet_press = set()
    if policy and policy["global"]:
        last_down = {}
        for i, e in enumerate(events):
            if e["kind"] == "key":
                if e["down"]:
                    last_down[e["key"]] = i
                else:
                    last_down.pop(e["key"], None)
        quiet_press = {i for key, i in last_down.items()
                       if stamps[-1] - events[i]["sim_time"] < policy["delay_ms"] / 1000}
    x11.XSync(display, 0)
    started = time.monotonic()
    offsets, started_offsets, held_keys, held_buttons = [], [], set(), set()
    completed = False
    released = set()
    try:
        for index, event in enumerate(events):
            if timed:
                remaining = started + event["sim_time"] - stamps[0] - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
            if timed:
                started_offsets.append(time.monotonic() - started)
            kind = event["kind"]
            if kind == "key":
                if event["down"]:
                    held_keys.add(event["key"])
                # Use the same native XTEST connection as mouse input. Avoid a
                # second Python-Xlib round trip inside a measured key edge.
                quiet = event["down"] and index in quiet_press
                if quiet:
                    x11.XkbSetAutoRepeatRate(display, 0x0100, 65535, 65535)
                    x11.XSync(display, 0)
                ok = xtest.XTestFakeKeyEvent(
                    display, key_codes[event["key"]], int(event["down"]), 0
                )
                if quiet:
                    x11.XSync(display, 0)
                    x11.XkbSetAutoRepeatRate(display, 0x0100, policy["delay_ms"], policy["interval_ms"])
                if not event["down"]:
                    held_keys.discard(event["key"])
                    released.add(event["key"])
            elif kind == "move":
                ok = xtest.XTestFakeRelativeMotionEvent(
                    display, event["dx"], event["dy"], 0
                )
            elif kind == "button":
                if event["down"]:
                    held_buttons.add(event["button"])
                ok = xtest.XTestFakeButtonEvent(
                    display, BUTTONS[event["button"]], int(event["down"]), 0
                )
                if not event["down"]:
                    held_buttons.discard(event["button"])
            elif kind == "sync":
                ok = 1  # freeze instant: keeps the replay clock aligned to sim time
            elif kind == "scroll":
                button = 4 if event["ticks"] > 0 else 5
                ok = 1
                for _ in range(abs(event["ticks"])):
                    ok &= xtest.XTestFakeButtonEvent(display, button, 1, 0)
                    ok &= xtest.XTestFakeButtonEvent(display, button, 0, 0)
            else:
                raise ValueError(f"Unsupported mouse event: {kind}")
            if not ok:
                raise RuntimeError(f"XTEST rejected input: {event}")
            x11.XSync(display, 0)
            if timed:
                offsets.append(time.monotonic() - started)
        completed = True
        still = held_keys | {c["key"] for c in carry if c["key"] not in released}
        repeatable_held = [
            key for key in still
            if (policy["mask"][key_codes[key] // 8] >> (key_codes[key] % 8)) & 1
        ] if policy and policy["global"] else []
        if repeatable_held:
            x11.XkbSetAutoRepeatRate(display, 0x0100, 65535, 65535)
            x11.XSync(display, 0)
        if timed:
            return {
                "event_count": len(events),
                "sim_duration_s": stamps[-1] - stamps[0],
                "guest_offsets_s": offsets,
                "guest_started_offsets_s": started_offsets,
                "repeat_suspended_for": sorted(repeatable_held),
                "max_lateness_s": max(
                    actual - (stamp - stamps[0])
                    for actual, stamp in zip(offsets, stamps)
                ),
            }
    finally:
        try:
            if timed and not (keep_held and completed):
                for key in held_keys:
                    xtest.XTestFakeKeyEvent(display, key_codes[key], 0, 0)
                for button in held_buttons:
                    xtest.XTestFakeButtonEvent(display, BUTTONS[button], 0, 0)
                x11.XSync(display, 0)
        finally:
            x11.XCloseDisplay(display)
