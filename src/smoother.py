"""Temporal smoothing and sustained-away alert state machine for FocusCam.

Both smoothers are strictly causal (online) so offline LOPO evaluation and the
live 5 fps Pomodoro desktop app produce identical predictions frame-for-frame.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple


class MovingWindowSmoother:
    """Rolling-mean smoother over the last W frames (window_sec * fps)."""

    def __init__(
        self,
        window_sec: float = 5.0,
        threshold: float = 0.60,
        fps: float = 5.0,
    ) -> None:
        self.window_sec = float(window_sec)
        self.threshold = float(threshold)
        self.fps = float(fps)
        self.window_frames = max(1, int(round(self.window_sec * self.fps)))
        self._buf: Deque[float] = deque(maxlen=self.window_frames)

    def reset(self) -> None:
        self._buf.clear()

    def update(self, prob_away: float) -> Tuple[int, float]:
        """Ingest one frame's P(away) and return (smoothed_away, smoothed_prob)."""
        p = float(min(max(prob_away, 0.0), 1.0))
        self._buf.append(p)
        mean_p = sum(self._buf) / len(self._buf)
        smoothed = 1 if mean_p >= self.threshold else 0
        return smoothed, float(mean_p)


class HMMSmoother:
    """Causal online 2-state Hidden Markov Model forward filter.

    Hidden states:
        0 = attending
        1 = away

    At each 5 fps step, performs exact Bayesian forward filtering:
        pred_t  = alpha_{t-1} @ A
        alpha_t = normalize(pred_t * emission_likelihood(p_t))

    Because it uses only frames up to time t (no future Viterbi lookahead),
    offline evaluation matches live runtime behavior identically.
    """

    def __init__(
        self,
        stay_attending: Optional[float] = None,
        stay_away: Optional[float] = None,
        window_sec: float = 5.0,
        threshold: float = 0.50,
        fps: float = 5.0,
        prior_away: float = 0.15,
        emission_clip: float = 0.15,
    ) -> None:
        self.window_sec = float(window_sec)
        self.threshold = float(threshold)
        self.fps = float(fps)
        self.prior_away = float(prior_away)
        # Bound single-frame emission likelihood so an overconfident outlier frame
        # (e.g., MLP outputting 0.0001 on a blink) cannot reset a sustained streak.
        self.emission_clip = float(emission_clip)

        # Default sticky self-transition probability derived from desired smoothing timescale
        default_stay = 1.0 - 1.0 / max(2.0, self.window_sec * self.fps)
        self.stay_attending = (
            float(stay_attending) if stay_attending is not None else default_stay
        )
        self.stay_away = (
            float(stay_away) if stay_away is not None else default_stay
        )

        # Transition probabilities A[prev_state][next_state]
        self._a00 = self.stay_attending
        self._a01 = 1.0 - self.stay_attending
        self._a10 = 1.0 - self.stay_away
        self._a11 = self.stay_away

        self._p0 = 1.0 - self.prior_away
        self._p1 = self.prior_away

    def reset(self) -> None:
        self._p0 = 1.0 - self.prior_away
        self._p1 = self.prior_away

    def update(self, prob_away: float) -> Tuple[int, float]:
        """Causal forward step returning (smoothed_away, posterior_prob_away)."""
        p_obs = float(min(max(prob_away, self.emission_clip), 1.0 - self.emission_clip))

        # Predict step: propagate belief through transition matrix
        pred0 = self._p0 * self._a00 + self._p1 * self._a10
        pred1 = self._p0 * self._a01 + self._p1 * self._a11

        # Update step: weight by classifier likelihood
        post0 = pred0 * (1.0 - p_obs)
        post1 = pred1 * p_obs
        norm = post0 + post1
        if norm <= 0.0:
            self._p0, self._p1 = 0.5, 0.5
        else:
            self._p0 = post0 / norm
            self._p1 = post1 / norm

        smoothed = 1 if self._p1 >= self.threshold else 0
        return smoothed, float(self._p1)


def create_smoother(
    smoother_type: str = "moving_window",
    window_sec: float = 5.0,
    threshold: float = 0.60,
    fps: float = 5.0,
) -> MovingWindowSmoother | HMMSmoother:
    """Factory creating either a MovingWindowSmoother or causal HMMSmoother."""
    kind = smoother_type.lower()
    if kind in ("moving_window", "window", "mw"):
        return MovingWindowSmoother(window_sec=window_sec, threshold=threshold, fps=fps)
    if kind in ("hmm", "hmm_online", "hmm_causal"):
        return HMMSmoother(window_sec=window_sec, threshold=threshold, fps=fps)
    raise ValueError(f"Unknown smoother_type: {smoother_type}")


class AlertTracker:
    """Tracks consecutive smoothed-away seconds and enforces alert cooldown.

    Increments consecutive_away_sec by dt (0.2s at 5 fps) while smoothed_away == 1,
    resets to 0 on smoothed_away == 0, and triggers an alert once consecutive time
    reaches away_threshold_sec (default 60s), followed by cooldown_sec (default 60s).
    """

    def __init__(
        self,
        away_threshold_sec: float = 60.0,
        cooldown_sec: float = 60.0,
        fps: float = 5.0,
    ) -> None:
        self.away_threshold_sec = float(away_threshold_sec)
        self.cooldown_sec = float(cooldown_sec)
        self.dt = 1.0 / float(fps)
        self.consecutive_away_sec: float = 0.0
        self.cooldown_remaining_sec: float = 0.0
        self.alert_count: int = 0

    def reset(self) -> None:
        self.consecutive_away_sec = 0.0
        self.cooldown_remaining_sec = 0.0
        self.alert_count = 0

    def update(self, smoothed_away: int, dt: Optional[float] = None) -> bool:
        """Advance state by one step; returns True iff an alert fires now."""
        step = self.dt if dt is None else float(dt)
        if self.cooldown_remaining_sec > 0.0:
            self.cooldown_remaining_sec = max(0.0, self.cooldown_remaining_sec - step)

        if int(smoothed_away) == 1:
            self.consecutive_away_sec += step
        else:
            self.consecutive_away_sec = 0.0

        # Tiny float tolerance (1e-6) so 300 * 0.2s triggers cleanly at 60.0s
        if (
            self.consecutive_away_sec + 1e-6 >= self.away_threshold_sec
            and self.cooldown_remaining_sec <= 1e-6
        ):
            self.alert_count += 1
            self.cooldown_remaining_sec = self.cooldown_sec
            return True
        return False
