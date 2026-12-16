"""Small OSWorld guest HTTP adapter; independent key-down/up and desktop capture."""

from __future__ import annotations

import json
import os
import time
from copy import copy
from http.client import IncompleteRead
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from input_timing import (
    DEFAULT_TIMING_LIMITS,
    InputStream,
    InputTimingError,
    check_receipt,
)

# Guest /execute on restored guests caps one command near 120 s; keep each timed
# replay well below that. Longer spans are delivered as consecutive chunks.
MAX_REPLAY_SPAN_S = 60.0
from keyboard import KeyEvent
from recovery import CaptureUnavailable


def vm_http_timeout():
    return float(os.getenv("ROSWORLD_VM_HTTP_TIMEOUT_S", "60"))

if TYPE_CHECKING:
    from mouse import MouseEvent


def guest_key(key_id: str) -> str:
    # Explicit first-lane mapping. Unsupported keys fail before any input is sent.
    if len(key_id) == 1 and "A" <= key_id <= "Z":
        return key_id.lower()
    if key_id.startswith("Digit") and len(key_id) == 6 and key_id[-1].isdigit():
        return key_id[-1]
    aliases = {
        "Space": "space",
        "Enter": "enter",
        "Escape": "esc",
        "Backspace": "backspace",
        "Tab": "tab",
        "ShiftLeft": "shiftleft",
        "ShiftRight": "shiftright",
        "ControlLeft": "ctrlleft",
        "ControlRight": "ctrlright",
        "AltLeft": "altleft",
        "AltRight": "altright",
    }
    if key_id in aliases:
        return aliases[key_id]
    other = {
        "Minus": "-",
        "Equal": "=",
        "BracketLeft": "[",
        "BracketRight": "]",
        "Backslash": "\\",
        "Semicolon": ";",
        "Quote": "'",
        "Comma": ",",
        "Period": ".",
        "Slash": "/",
        "Grave": "`",
        "CapsLock": "capslock",
        "MetaLeft": "winleft",
        "MetaRight": "winright",
        "ContextMenu": "apps",
        "Menu": "apps",
        "PrintScreen": "printscreen",
        "ScrollLock": "scrolllock",
        "Pause": "pause",
        "Insert": "insert",
        "Delete": "delete",
        "Home": "home",
        "End": "end",
        "PageUp": "pageup",
        "PageDown": "pagedown",
        "ArrowUp": "up",
        "ArrowDown": "down",
        "ArrowLeft": "left",
        "ArrowRight": "right",
        "NumLock": "numlock",
        "NumpadDivide": "divide",
        "NumpadMultiply": "multiply",
        "NumpadSubtract": "subtract",
        "NumpadAdd": "add",
        "NumpadEnter": "KP_Enter",
        "NumpadDecimal": "decimal",
    }
    if key_id in other:
        return other[key_id]
    if key_id.startswith("F") and key_id[1:].isdigit() and 1 <= int(key_id[1:]) <= 12:
        return key_id.lower()
    if (
        key_id.startswith("Numpad")
        and key_id[6:].isdigit()
        and 0 <= int(key_id[6:]) <= 9
    ):
        return "KP_" + key_id[6:]
    raise ValueError(f"Key {key_id!r} is not mapped in this prototype")


class VMBridge:
    def __init__(
        self,
        base_url: str,
        episode_id: str = "single-key",
        input_timing="live",
        timing_limits=None,
        timing_audit_path=None,
    ) -> None:
        if input_timing not in {"live", "completed_gesture"}:
            raise ValueError("Unknown VM input timing mode")
        self.input_timing = input_timing
        self.timing_limits = dict(
            DEFAULT_TIMING_LIMITS if timing_limits is None else timing_limits
        )
        self.timing_audit_path = Path(timing_audit_path) if timing_audit_path else None
        self.timing_quality = {
            "passed": True,
            "within_limits": True,
            "warning_count": 0,
            "mode": input_timing,
            "limits": self.timing_limits,
            "gestures": [],
        }
        # One ordered stream for keyboard and mouse, flushed at freeze points.
        self.stream = InputStream()
        self.base_url = base_url.rstrip("/")
        self.episode_id = episode_id
        self.last_seq = 0
        self.held: set[str] = set()
        # Physical contacts own guest keys; true aliases release on the last up.
        self.key_sources: dict[str, str] = {}
        self.mouse_seq = 0
        self.mouse_held: set[str] = set()
        self.mouse_ready = False

    def execute(self, code: str, timeout_s=None) -> dict:
        if timeout_s is None:
            timeout_s = vm_http_timeout()
        command = ["python", "-c", code]
        if len(code.encode()) >= 64 * 1024:
            # Long buffered gestures can exceed the kernel's per-argument
            # limit. Upload the complete program before executing it once.
            import uuid

            identity = uuid.uuid4().hex
            boundary = "rosworld-" + identity
            filename = f"/tmp/peripheralsim-command-{identity}.py"
            body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file_path"\r\n\r\n'
                f"{filename}\r\n"
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file_data"; filename="command.py"\r\n'
                "Content-Type: text/plain; charset=utf-8\r\n\r\n"
                f"{code}\r\n--{boundary}--\r\n"
            ).encode()
            upload = Request(
                self.base_url + "/setup/upload",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            with urlopen(upload, timeout=timeout_s) as response:
                response.read()
            command = ["python", filename]
        payload = json.dumps(
            {"command": command, "shell": False}
        ).encode()
        request = Request(
            self.base_url + "/execute",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        # Do not retry input after a timeout: execution may already have occurred.
        with urlopen(request, timeout=timeout_s) as response:
            result = json.load(response)
        if result.get("status") != "success" or result.get("returncode") != 0:
            raise RuntimeError(f"Guest command failed: {result}")
        return result

    def cursor_position(self) -> list[int]:
        """Read cursor coordinates from the guest; never issue an input command."""
        with urlopen(self.base_url + "/cursor_position", timeout=vm_http_timeout()) as response:
            position = json.load(response)
        if (
            not isinstance(position, list)
            or len(position) != 2
            or any(type(value) is not int for value in position)
        ):
            raise RuntimeError("Invalid VM cursor position response")
        return position

    def send(self, event: KeyEvent) -> dict:
        self.require_valid_timing()
        if event.episode_id != self.episode_id:
            raise ValueError("Event belongs to a different episode")
        if event.event_seq <= self.last_seq:
            raise ValueError("Duplicate or out-of-order event")
        if event.event_seq != self.last_seq + 1:
            raise ValueError("Missing input event")
        sources = dict(self.key_sources)
        if event.down:
            if event.key_id in sources:
                raise ValueError("Duplicate physical input down")
            key = guest_key(event.key_id)
            edge = key not in sources.values()
            sources[event.key_id] = key
        else:
            if event.key_id not in sources:
                raise ValueError("Physical input release without down")
            key = sources.pop(event.key_id)
            edge = key not in sources.values()
        if not edge:
            self.key_sources = sources
            self.last_seq = event.event_seq
            return {
                "delivery": "shared_contact",
                "guest_key": key,
                "sent_at": None,
                "acknowledged_at": None,
            }
        sent = time.monotonic()
        if self.input_timing == "completed_gesture":
            if not self.mouse_ready:
                raise RuntimeError("Install the input backend before sending events")
            # Buffer only (no IO): the edge reaches the guest at the next freeze
            # point, in physical order with the mouse. Commit after validation.
            stream = self.stream.copy()
            stream.push(
                {
                    "kind": "key",
                    "key": key,
                    "down": event.down,
                    "sim_time": event.sim_time,
                }
            )
            self.stream = stream
            self.key_sources = sources
            self.last_seq = event.event_seq
            return {"delivery": "buffered", "guest_key": key, "sent_at": None,
                    "acknowledged_at": None}
        operation = "keyDown" if event.down else "keyUp"
        # Record potentially held keys before IO so cleanup includes ambiguous failures.
        if event.down:
            self.held.add(key)
        try:
            if key.startswith("KP_"):
                self._dispatch_mouse([{"kind": "key", "key": key, "down": event.down}])
            else:
                self.execute(
                    f"import pyautogui; pyautogui.FAILSAFE=False; pyautogui.PAUSE=0; "
                    f"pyautogui.{operation}({key!r})"
                )
        except Exception as error:
            # A live edge may already have reached the VM; never retry it blindly.
            self.timing_quality["passed"] = False
            self.timing_quality["gestures"].append({
                "passed": False,
                "failures": [{"kind": "unverified_delivery", "error": str(error)}],
            })
            self.require_valid_timing()
        self.key_sources = sources
        if not event.down:
            self.held.discard(key)
        self.last_seq = event.event_seq
        return {"sent_at": sent, "acknowledged_at": time.monotonic()}

    def release_all(self) -> None:
        # Cancel undelivered input; never replay it during cleanup.
        self.stream.clear()
        if self.held:
            keypad = sorted(key for key in self.held if key.startswith("KP_"))
            keys = sorted(self.held - set(keypad))
            if keypad:
                self._dispatch_mouse(
                    [{"kind": "key", "key": key, "down": False} for key in keypad]
                )
            if keys:
                self.execute(
                    "import pyautogui; pyautogui.FAILSAFE=False; pyautogui.PAUSE=0; "
                    f"[pyautogui.keyUp(key) for key in {keys!r}]"
                )
            self.held.clear()
        self.key_sources.clear()
        self.release_mouse_buttons()

    def release_mouse_buttons(self, buttons: list[str] | None = None) -> None:
        buttons = sorted(self.mouse_held) if buttons is None else buttons
        if any(button not in {"left", "right", "middle"} for button in buttons):
            raise ValueError("Invalid mouse button for cleanup")
        if buttons:
            self._dispatch_mouse(
                [
                    {"kind": "button", "button": button, "down": False}
                    for button in buttons
                ]
            )
            self.mouse_held.difference_update(buttons)

    def install_mouse_backend(self) -> None:
        source = Path(__file__).with_name("guest_mouse_input.py").read_text()
        self.execute(
            "from pathlib import Path; "
            f"Path('/tmp/peripheralsim_mouse_input.py').write_text({source!r})"
        )
        delivery_source = Path(__file__).with_name("guest_delivery.py").read_text()
        self.execute(
            "from pathlib import Path; "
            + f"Path('/tmp/peripheralsim_delivery.py').write_text({delivery_source!r})"
        )
        self._dispatch_mouse([])  # Check the actual guest display and libraries now.
        self.mouse_ready = True

    def _dispatch_mouse(self, payload: list[dict]) -> None:
        self.execute(
            "import sys; sys.path.insert(0, '/tmp'); "
            "from peripheralsim_mouse_input import dispatch; "
            f"dispatch({payload!r})"
        )

    @property
    def input_pending(self):
        return bool(self.stream.events)

    def guest_held(self):
        """Guest-side held identities implied by delivered edges (for audits)."""
        return set(self.stream.guest_held)

    def flush(self, until_sim_time=None) -> dict | None:
        """Deliver every buffered edge up to a freeze point as timed replay(s).

        The replay ends with a "sync" event at until_sim_time, so holds still
        active at the freeze have lasted exactly as long in the guest as in the
        simulation. Delivery identities are content-addressed: after a cold
        restore the same undelivered buffer maps to the same guest ledger entry,
        so delivery is at most once (a completed entry is not replayed; an
        uncertain one invalidates the episode).
        """
        if self.input_timing != "completed_gesture":
            return None
        previous = self.stream.last_flush_time
        # A key held across freezes keeps repeating in sim time even when no new
        # edge occurred: replay the elapsed interval with only sync events.
        idle_hold = (not self.stream.events and self.stream.guest_since
                     and until_sim_time is not None and previous is not None
                     and until_sim_time > previous)
        if not self.stream.events and not idle_hold:
            return None
        self.require_valid_timing()
        import hashlib

        receipts, delivered = [], 0
        while self.stream.events or idle_hold:
            events = self.stream.events
            if idle_hold:
                chunk, final = [], True
                payload = [{"kind": "sync", "sim_time": max(previous, until_sim_time - MAX_REPLAY_SPAN_S)}]
                idle_hold = False
            else:
                start = events[0]["sim_time"]
                chunk = [e for e in events if e["sim_time"] - start <= MAX_REPLAY_SPAN_S]
                final = len(chunk) == len(events)
                payload = [dict(e) for e in chunk]
            carry = [{"key": k, "since": t} for k, t in sorted(self.stream.guest_since.items())]
            previous = self.stream.last_flush_time
            if chunk and carry and previous is not None and previous <= payload[0]["sim_time"]:
                # Keys held across the freeze: replay the frozen-then-resumed gap in
                # sim time too, so their hold (and autorepeat) is exact.
                payload.insert(0, {"kind": "sync", "sim_time": previous})
            if final and until_sim_time is not None and until_sim_time >= payload[-1]["sim_time"]:
                payload.append({"kind": "sync", "sim_time": until_sim_time})
            identity = hashlib.sha256(
                json.dumps([self.episode_id, payload, carry], sort_keys=True).encode()
            ).hexdigest()[:32]
            # Potentially-held guest inputs for cleanup, before IO (ambiguous failures).
            for e in chunk:
                if e["kind"] == "key" and e["down"]:
                    self.held.add(e["key"])
                elif e["kind"] == "button" and e["down"]:
                    self.mouse_held.add(e["button"])
            receipts.append(self._dispatch_timed(payload, identity=identity, keep_held=True, carry=carry))
            stream = self.stream.copy()
            stream.delivered(chunk)
            stream.last_flush_time = payload[-1]["sim_time"]
            self.stream = stream
            for e in chunk:
                if e["kind"] == "key" and not e["down"]:
                    self.held.discard(e["key"])
                elif e["kind"] == "button" and not e["down"]:
                    self.mouse_held.discard(e["button"])
            delivered += len(chunk)
        return {"delivered_events": delivered, "chunks": len(receipts),
                "until_sim_time": until_sim_time,
                "guest_held": sorted(map(list, self.stream.guest_held))}

    def _dispatch_timed(self, payload, identity=None, keep_held=False, carry=None):
        self.require_valid_timing()
        receipt = None
        try:
            import uuid

            identity = identity or uuid.uuid4().hex
            deliver_args = f"{identity!r},{payload!r}" + (
                f", keep_held=True, carry={list(carry or [])!r}" if keep_held else ""
            )
            deliver = (
                "import sys,json; sys.path.insert(0, '/tmp'); "
                "from peripheralsim_delivery import deliver; "
                f"print(json.dumps(deliver({deliver_args})))"
            )
            for attempt in range(2):
                try:
                    result = self.execute(
                        deliver,
                        timeout_s=max(600, payload[-1]["sim_time"] - payload[0]["sim_time"] + 600),
                    )
                    receipt = json.loads(result["output"])
                    break
                except Exception:  # noqa: BLE001 - resolved through the guest ledger below
                    # Query the receiver ledger only. Re-sending the SAME identity is
                    # safe: the guest serialises deliveries per identity and never
                    # replays a started/completed one (guest_delivery.deliver).
                    result = self.execute(
                        "import sys,json; sys.path.insert(0, '/tmp'); from peripheralsim_delivery import receipt; "
                        + f"print(json.dumps(receipt({identity!r})))",
                        timeout_s=600,
                    )
                    recovered = json.loads(result["output"])
                    if recovered and recovered.get("phase") == "completed":
                        receipt = recovered["receipt"]
                        break
                    if recovered is None and attempt == 0:
                        continue  # never started in the guest: one retry, same identity
                    raise RuntimeError(
                        "Input outcome is uncertain; physical replay is forbidden"
                    )
            quality = check_receipt(payload, receipt, self.timing_limits, allow_open=keep_held)
        except Exception as error:  # noqa: BLE001 - uncertain delivery must invalidate timing
            quality = {
                "passed": False,
                "failures": [{"kind": "unverified_delivery", "error": str(error)}],
            }
        self.timing_quality["gestures"].append(
            {"events": payload, "receipt": receipt, **quality}
        )
        self.timing_quality["passed"] &= quality["passed"]
        self.timing_quality["within_limits"] = (
            self.timing_quality.get("within_limits", True)
            and quality.get("within_limits", quality["passed"])
        )
        self.timing_quality["warning_count"] = (
            self.timing_quality.get("warning_count", 0) + len(quality.get("warnings", []))
        )
        if self.timing_audit_path:
            self.timing_audit_path.write_text(
                json.dumps(self.timing_quality, indent=2) + "\n"
            )
        self.require_valid_timing()
        return receipt

    def require_valid_timing(self):
        if not self.timing_quality["passed"]:
            raise InputTimingError(
                "VM input timing invalid; episode must be discarded (see timing_quality.json)"
            )

    def _check_mouse_event(self, event, seq):
        if event.episode_id != self.episode_id or event.event_seq != seq + 1:
            raise ValueError("Mouse event is stale, missing, duplicated or out of order")
        if event.kind not in ("button", "move", "scroll"):
            raise ValueError("Unsupported mouse event kind")
        if event.kind == "button" and (
            event.button not in {"left", "right", "middle"} or type(event.down) is not bool
        ):
            raise ValueError("Invalid mouse button event")
        if any(type(v) is not int for v in (event.dx, event.dy, event.ticks)):
            raise ValueError("Mouse offsets and wheel ticks must be integers")

    def send_mouse(self, event: MouseEvent) -> dict:
        """completed_gesture: buffer one mouse event in the shared ordered stream.

        No IO happens here, so a transport failure can never leave this event
        half-delivered; delivery (and its uncertainty handling) is flush()'s job.
        """
        self.require_valid_timing()
        if not self.mouse_ready:
            raise RuntimeError("Install the mouse backend before sending events")
        if self.input_timing != "completed_gesture":
            return self.send_mouse_batch([event])
        self._check_mouse_event(event, self.mouse_seq)
        stream = self.stream.copy()
        stream.push({"kind": event.kind, "button": event.button, "down": event.down,
                     "dx": event.dx, "dy": event.dy, "ticks": event.ticks,
                     "sim_time": event.sim_time})
        self.stream = stream
        self.mouse_seq = event.event_seq
        return {"delivery": "buffered"}

    def send_mouse_batch(self, events: list[MouseEvent]) -> dict:
        """Preserve every edge/motion in order; acknowledge a whole transport batch."""
        self.require_valid_timing()
        if not self.mouse_ready:
            raise RuntimeError("Install the mouse backend before sending events")
        if self.input_timing == "completed_gesture":
            for event in events:
                self.send_mouse(event)
            return {"count": len(events), "buffered": self.input_pending}
        seq = self.mouse_seq
        for event in events:
            if event.episode_id != self.episode_id or event.event_seq != seq + 1:
                raise ValueError(
                    "Mouse event is stale, missing, duplicated or out of order"
                )
            if event.kind not in ("button", "move", "scroll"):
                raise ValueError("Unsupported mouse event kind")
            if event.kind == "button" and (
                event.button not in {"left", "right", "middle"}
                or type(event.down) is not bool
            ):
                raise ValueError("Invalid mouse button event")
            if any(type(v) is not int for v in (event.dx, event.dy, event.ticks)):
                raise ValueError("Mouse offsets and wheel ticks must be integers")
            seq += 1
        if not events:
            return {}
        payload = [
            {
                "kind": e.kind,
                "button": e.button,
                "down": e.down,
                "dx": e.dx,
                "dy": e.dy,
                "ticks": e.ticks,
                "sim_time": e.sim_time,
            }
            for e in events
        ]
        # Include ambiguous downs in cleanup if the request times out mid-batch.
        for event in events:
            if event.kind == "button" and event.down:
                self.mouse_held.add(event.button)
        sent = time.monotonic()
        receipts = []
        try:
            self._dispatch_mouse(payload)
        except Exception as error:
            # Live edges may already have reached the VM: never resend blindly.
            self.timing_quality["passed"] = False
            self.timing_quality["gestures"].append({
                "passed": False,
                "failures": [{"kind": "unverified_delivery", "error": str(error)}],
            })
            self.require_valid_timing()
        for event in events:
            if event.kind == "button":
                if event.down:
                    self.mouse_held.add(event.button)
                else:
                    self.mouse_held.discard(event.button)
        self.mouse_seq = seq
        return {
            "sent_at": sent,
            "acknowledged_at": time.monotonic(),
            "first_seq": events[0].event_seq,
            "last_seq": events[-1].event_seq,
            "count": len(events),
            "input_timing": self.input_timing,
            "buffered": self.input_pending,
            "gesture_receipts": receipts,
        }

    def install_capture_service(self):
        """Repair a newly allocated guest before task setup; never invoked on resume."""
        import hashlib

        source = Path(__file__).resolve().parents[1] / "OSWorld/desktop_env/server"
        for name in ["screen_capture.py", "pyxcursor.py"]:
            code = (source / name).read_text()
            for attempt in range(5):
                try:
                    self.execute(
                        "from pathlib import Path; "
                        + f"Path('/home/user/server/{name}').write_text({code!r})"
                    )
                    break
                except (OSError, URLError, IncompleteRead):
                    if attempt == 4:
                        raise
                    time.sleep(1)
        insert = (
            "    if platform.system() == 'Linux':\n"
            "        import io\n        from screen_capture import capture_png\n"
            "        try:\n            reply=send_file(io.BytesIO(capture_png()), mimetype='image/png', max_age=0)\n            reply.headers['X-ROSWorld-Capture']='isolated-v1'\n            return reply\n"
            "        except (RuntimeError, subprocess.SubprocessError, OSError) as error:\n"
            "            return jsonify({'status':'error','kind':'capture_unavailable','message':str(error)}), 503\n\n"
        )
        repair = r"""from pathlib import Path
import hashlib,json,os
path=Path('/home/user/server/main.py')
text=path.read_text()
needle='def capture_screen_with_cursor():\n'
if 'from screen_capture import capture_png' not in text:
    if text.count(needle)!=1: raise RuntimeError('Unknown guest capture service version')
    text=text.replace(needle,needle+INSERT,1)
text=text.replace('app.run(debug=True, host="0.0.0.0")','app.run(debug=False, use_reloader=False, threaded=True, host="0.0.0.0")')
compile(text,str(path),'exec')
if text != path.read_text():
    temporary=path.with_suffix('.repair.tmp');temporary.write_text(text);os.replace(temporary,path)
print(json.dumps({'main_sha256':hashlib.sha256(text.encode()).hexdigest(),'debug_reloader_disabled': 'app.run(debug=True' not in text}))
""".replace("INSERT", repr(insert))
        try:
            result = self.execute(repair)
        except (OSError, URLError, IncompleteRead) as error:
            # Activation may close this HTTP response after the atomic file replacement.
            # Verify installed code after health recovery rather than executing the patch again.
            result = {"activation_disconnect": type(error).__name__}
        # The original reloader can restart once to activate the repaired main.
        deadline = time.monotonic() + 600
        while True:
            try:
                with urlopen(self.base_url + "/screenshot", timeout=600) as response:
                    if response.headers.get("X-ROSWorld-Capture") != "isolated-v1":
                        raise RuntimeError(
                            "Waiting for the repaired capture process to activate"
                        )
                    response.read()
                verification = self.execute(
                    "from pathlib import Path;import json; text=Path('/home/user/server/main.py').read_text(); print(json.dumps({'isolated':'from screen_capture import capture_png' in text,'reloader_disabled':'app.run(debug=True' not in text}))"
                )
                installed = json.loads(verification["output"])
                if not installed["isolated"] or not installed["reloader_disabled"]:
                    raise RuntimeError("Guest capture repair did not activate")
                return {
                    "result": result,
                    "capture_sha256": hashlib.sha256(
                        (source / "screen_capture.py").read_bytes()
                    ).hexdigest(),
                }
            except (OSError, RuntimeError, URLError, IncompleteRead):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.5)

    def install_capture_backend(self):
        source = Path(__file__).resolve().parents[1] / "OSWorld/desktop_env/server"
        for name in ["screen_capture.py", "pyxcursor.py"]:
            code = (source / name).read_text()
            self.execute(
                "from pathlib import Path; "
                + f"Path('/tmp/{name}').write_text({code!r})",
                timeout_s=600,
            )
        self.capture_ready = True

    def isolated_screenshot(self):
        """Fresh capture in a disposable native-code process, independent of Flask's capture route."""
        import base64

        if not getattr(self, "capture_ready", False):
            self.install_capture_backend()
        # A restored guest still has its old server code (/execute caps a
        # foreground command at 120s). Keep capture outside that deadline,
        # without restarting the guest or its HTTP service.
        capture = (
            "import sys,base64,json,os; from pathlib import Path; "
            "sys.path.insert(0, '/tmp'); from screen_capture import capture_png\n"
            "try:\n"
            " result={'png':base64.b64encode(capture_png(timeout=600)).decode()}\n"
            "except Exception as error:\n"
            " result={'error':repr(error)}\n"
            "path=Path(sys.argv[1]); tmp=path.with_suffix('.partial'); "
            "tmp.write_text(json.dumps(result)); os.replace(tmp,path)\n"
        )
        result = self.execute(
            "import subprocess,sys,uuid; "
            "path='/tmp/rosworld-capture-'+uuid.uuid4().hex+'.json'; "
            f"subprocess.Popen([sys.executable,'-c',{capture!r},path],"
            "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,"
            "stderr=subprocess.DEVNULL,start_new_session=True); print(path)",
            timeout_s=600,
        )
        path = result["output"].strip()
        deadline = time.monotonic() + 600
        while True:
            result = self.execute(
                f"from pathlib import Path; import time; path=Path({path!r}); "
                "deadline=time.monotonic()+20\n"
                "while not path.exists() and time.monotonic()<deadline: time.sleep(.2)\n"
                "if path.exists():\n"
                " print(path.read_text()); path.unlink()\n"
                "else: print('{}')\n",
                timeout_s=600,
            )
            value = json.loads(result["output"])
            if value:
                break
            if time.monotonic() >= deadline:
                raise CaptureUnavailable("Isolated capture did not finish within 600 seconds")
        if "error" in value:
            raise CaptureUnavailable(value["error"])
        data = base64.b64decode(value["png"], validate=True)
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise CaptureUnavailable("Isolated capture returned invalid data")
        return data

    def boot_id(self):
        return self.execute(
            "from pathlib import Path; print(Path('/proc/sys/kernel/random/boot_id').read_text().strip())"
        )["output"].strip()

    def recoverable_screenshot(self):
        try:
            return self.screenshot()
        except (
            URLError,
            HTTPError,
            TimeoutError,
            ConnectionError,
            IncompleteRead,
            RuntimeError,
        ) as primary:
            # A different capture implementation is a recovery, not additional identical retries.
            try:
                return self.isolated_screenshot()
            except (
                URLError,
                HTTPError,
                TimeoutError,
                ConnectionError,
                IncompleteRead,
                RuntimeError,
            ) as fallback:
                raise CaptureUnavailable(
                    f"Primary: {primary}; isolated capture: {fallback}"
                ) from fallback

    def screenshot(
        self, retries: int = 3, retry_delay_s: float = 0.1, timeout_s=600
    ) -> bytes:
        """Read-only capture may be retried; input transmission is never retried."""
        if retries < 1:
            raise ValueError("Screenshot retries must be positive")
        for attempt in range(retries):
            try:
                with urlopen(
                    self.base_url + "/screenshot", timeout=timeout_s
                ) as response:
                    data = response.read()
                if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise RuntimeError("Guest screenshot is not a PNG")
                return data
            except HTTPError as error:
                if (
                    error.code not in {408, 429, 500, 502, 503, 504}
                    or attempt == retries - 1
                ):
                    raise
            except (URLError, TimeoutError, ConnectionError, IncompleteRead):
                if attempt == retries - 1:
                    raise
            time.sleep(retry_delay_s * (attempt + 1))
        raise AssertionError("Unreachable screenshot retry state")
