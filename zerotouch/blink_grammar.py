"""Dual-eye blink grammar classifier using MediaPipe face blendshapes (eyeBlinkLeft / eyeBlinkRight)."""

from dataclasses import dataclass
from enum import Enum
import time


class BlinkEvent(str, Enum):
    NONE = "NONE"
    DELIBERATE_BLINK = "DELIBERATE_BLINK"
    LONG_CLOSE = "LONG_CLOSE"


@dataclass
class BlinkState:
    event: BlinkEvent = BlinkEvent.NONE
    left_score: float = 0.0
    right_score: float = 0.0
    eyes_closed: bool = False
    closed_duration: float = 0.0
    long_close_progress: float = 0.0   # 0..1 build-up while eyes held closed
    cooldown_remaining: float = 0.0
    face_present: bool = False


class BlinkGrammar:
    """
    Classifies dual-eye closures from MediaPipe blendshapes:
      - Both eyes must close (winks ignored)
      - Hysteresis: closed >= closed_thresh (0.50), open <= open_thresh (0.30)
      - Dropouts tolerated up to 100 ms; longer loss cancels the timer
      - < 0.30s: natural blink (ignored)
      - 0.45..1.20s: DELIBERATE_BLINK (fires on reopen)
      - 0.30..0.45s and 1.20..2.00s: ignored
      - >= 2.00s: LONG_CLOSE (fires once; reveal_on_open=True fires on reopen)
      - Requires reopen + 1.0s cooldown after any trigger
    """

    def __init__(
        self,
        closed_thresh: float = 0.50,
        open_thresh: float = 0.30,
        dropout_tol_s: float = 0.10,
        delib_min_s: float = 0.45,
        delib_max_s: float = 1.20,
        long_close_s: float = 2.00,
        cooldown_s: float = 1.00,
        reveal_on_open: bool = True,
    ):
        self.closed_thresh = closed_thresh
        self.open_thresh = open_thresh
        self.dropout_tol_s = dropout_tol_s
        self.delib_min_s = delib_min_s
        self.delib_max_s = delib_max_s
        self.long_close_s = long_close_s
        self.cooldown_s = cooldown_s
        self.reveal_on_open = reveal_on_open

        self._eyes_closed = False
        self._close_start_t: float | None = None
        self._last_seen_t: float | None = None
        self._last_trigger_t: float = -100.0
        self._require_reopen = False
        self._long_armed = False
        self._pending_event: BlinkEvent | None = None

        # Optional calibration samples
        self._cal_open: list[float] = []
        self._cal_closed: list[float] = []

    def inject_event(self, event: BlinkEvent) -> None:
        """Debug trigger to fire DELIBERATE_BLINK or LONG_CLOSE without using eyes."""
        self._pending_event = event

    def calibrate_sample(self, left: float, right: float, eyes_are_closed: bool) -> None:
        avg = (left + right) * 0.5
        if eyes_are_closed:
            self._cal_closed.append(avg)
        else:
            self._cal_open.append(avg)
        if self._cal_open and self._cal_closed:
            o_mean = sum(self._cal_open[-20:]) / len(self._cal_open[-20:])
            c_mean = sum(self._cal_closed[-20:]) / len(self._cal_closed[-20:])
            span = max(0.20, c_mean - o_mean)
            self.open_thresh = max(0.15, min(0.55, o_mean + span * 0.30))
            self.closed_thresh = max(self.open_thresh + 0.12, min(0.85, o_mean + span * 0.65))

    def update(
        self,
        left_blink: float | None,
        right_blink: float | None,
        now: float | None = None,
    ) -> BlinkState:
        t = time.monotonic() if now is None else float(now)
        ev = BlinkEvent.NONE
        if self._pending_event is not None:
            ev = self._pending_event
            self._pending_event = None
            return BlinkState(event=ev, face_present=left_blink is not None)

        cooldown_rem = max(0.0, self.cooldown_s - (t - self._last_trigger_t))

        if left_blink is None or right_blink is None:
            if self._last_seen_t is not None and (t - self._last_seen_t) > self.dropout_tol_s:
                # Face lost > 100ms: cancel active timer
                self._eyes_closed = False
                self._close_start_t = None
                self._long_armed = False
            return BlinkState(
                event=BlinkEvent.NONE,
                eyes_closed=self._eyes_closed,
                closed_duration=0.0 if self._close_start_t is None else max(0.0, t - self._close_start_t),
                cooldown_remaining=cooldown_rem,
                face_present=False,
            )

        self._last_seen_t = t
        l_val = float(left_blink)
        r_val = float(right_blink)

        # Dual-eye hysteresis (a wink leaves one eye open and does nothing)
        both_closed_now = (l_val >= self.closed_thresh) and (r_val >= self.closed_thresh)
        both_open_now = (l_val <= self.open_thresh) and (r_val <= self.open_thresh)

        dur = 0.0
        if not self._eyes_closed:
            if both_closed_now and not self._require_reopen:
                self._eyes_closed = True
                self._close_start_t = t
                self._long_armed = False
            elif both_open_now:
                self._require_reopen = False
        else:
            dur = max(0.0, t - (self._close_start_t if self._close_start_t is not None else t))
            if dur >= self.long_close_s and not self._long_armed:
                self._long_armed = True
                if not self.reveal_on_open and cooldown_rem <= 0.0:
                    ev = BlinkEvent.LONG_CLOSE
                    self._last_trigger_t = t
                    self._require_reopen = True

            if both_open_now:
                # Eyes reopened: classify duration
                if cooldown_rem <= 0.0 and not self._require_reopen:
                    if self._long_armed and self.reveal_on_open:
                        ev = BlinkEvent.LONG_CLOSE
                        self._last_trigger_t = t
                    elif self.delib_min_s <= dur <= self.delib_max_s:
                        ev = BlinkEvent.DELIBERATE_BLINK
                        self._last_trigger_t = t
                self._eyes_closed = False
                self._close_start_t = None
                self._long_armed = False
                self._require_reopen = False
                dur = 0.0

        progress = min(1.0, dur / max(0.1, self.long_close_s)) if self._eyes_closed else 0.0
        return BlinkState(
            event=ev,
            left_score=l_val,
            right_score=r_val,
            eyes_closed=self._eyes_closed,
            closed_duration=dur,
            long_close_progress=progress,
            cooldown_remaining=max(0.0, self.cooldown_s - (t - self._last_trigger_t)),
            face_present=True,
        )
