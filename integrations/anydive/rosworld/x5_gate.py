from types import SimpleNamespace as CameraFrame, SimpleNamespace as VideoFramePacket

def compute_frame_diff(prev_frames: list[CameraFrame] | None, curr_frames: list[CameraFrame] | None) -> float:
    if not prev_frames or not curr_frames or len(prev_frames) != len(curr_frames):
        return 1.0

    diffs: list[float] = []
    for pf, cf in zip(prev_frames, curr_frames):
        p_sig = _thumbnail_signature(pf)
        c_sig = _thumbnail_signature(cf)
        if p_sig is None or c_sig is None or len(p_sig) != len(c_sig) or not p_sig:
            diffs.append(1.0)
            continue
        mad = sum(abs(a - b) for a, b in zip(p_sig, c_sig)) / (len(p_sig) * 255.0)
        diffs.append(min(1.0, max(0.0, mad)))
    return max(diffs) if diffs else 0.0


def _thumbnail_signature(frame: CameraFrame) -> bytes | None:
    cached = getattr(frame, "_thumb_sig", None)
    if cached is not None:
        return cached
    img = frame.image
    if img is None:
        if frame.png_base64:
            raw = frame.png_base64.encode("ascii")
            step = max(1, len(raw) // 256)
            sig = raw[::step][:256]
            setattr(frame, "_thumb_sig", sig)
            return sig
        return None
    if hasattr(img, "resize") and hasattr(img, "tobytes"):
        small = img.resize((16, 16))
        sig = small.tobytes()
        setattr(frame, "_thumb_sig", sig)
        return sig
    if isinstance(img, (bytes, bytearray)):
        step = max(1, len(img) // 256)
        sig = bytes(img[::step][:256])
        setattr(frame, "_thumb_sig", sig)
        return sig
    return None


class AdaptiveFrameGate:
    def __init__(
        self,
        *,
        motion_threshold: float = 0.012,
        interrupt_threshold: float = 0.06,
        heartbeat_s: float = 1.5,
    ) -> None:
        self.motion_threshold = motion_threshold
        self.interrupt_threshold = interrupt_threshold
        self.heartbeat_s = heartbeat_s
        self._last_admitted_frames: list[CameraFrame] | None = None
        self._last_admitted_t_sim: float = -1e9
        self.admitted_count = 0
        self.skipped_count = 0

    def evaluate(self, pkt: VideoFramePacket) -> tuple[bool, bool, float]:
        diff = compute_frame_diff(self._last_admitted_frames, pkt.frames)
        pkt.diff_score = diff

        force_admit = (
            self._last_admitted_frames is None
            or pkt.done
            or pkt.action_phase in ("reached", "stopped", "preempted", "done")
            or (pkt.t_sim - self._last_admitted_t_sim) >= self.heartbeat_s
        )
        admit = force_admit or diff >= self.motion_threshold
        should_interrupt = (
            self._last_admitted_frames is not None
            and not pkt.done
            and diff >= self.interrupt_threshold
        )

        if admit:
            self._last_admitted_frames = pkt.frames
            self._last_admitted_t_sim = pkt.t_sim
            self.admitted_count += 1
        else:
            self.skipped_count += 1
        return admit, should_interrupt, diff
