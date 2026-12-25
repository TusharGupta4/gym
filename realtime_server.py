#!/usr/bin/env python3
"""
FastAPI backend for TRUE 1x real-time browser playback on port 8000.
Matches port 7860 (app.py) in UI layout, categorization, exact Python MediaPipe
landmarks, SkelGym-Aug classification, smoothing, segment merging, rep counting,
and downloadable H.264 MP4 export — without modifying app.py at all.

Video Upload flow:
  - Browser uploads the video to POST /api/analyze_stream (NDJSON stream).
  - Server runs single-pass Python MediaPipe Pose (same as 7860, ~19 FPS Full on CPU)
    and streams per-frame skeleton + live exercise + live reps immediately.
  - Browser buffers briefly, then plays the native HTML5 <video> smoothly at 1x speed
    drawing the exact Python landmarks/HUD on a synced <canvas> (60 Hz, zero lag!).
  - When analysis finishes, server emits exact 7860-parity finalized report (centered
    9-window smoothing + merge < 3 s + per-segment rep_engine) and per-frame arrays.
  - Replay or seeking anywhere reads from the cached per-frame arrays -> exact reps
    (0 -> 1 -> 2 -> 3 -> 4), NEVER stacking (4 -> 5, 6, 7, 8)!
  - POST /api/render_mp4 encodes the downloadable H.264 MP4 from the cached session.

Live Webcam flow:
  - Browser runs MediaPipe Pose JS (on resized 480px offscreen canvas) and streams
    new world landmarks to POST /api/stream_step.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Read-only reuse of port 7860's exact model, smoothing, merging, catalog & video renderer
from app import (
    ACTIONS,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_STRIDE,
    FEATURE_METHOD,
    MIN_SEGMENT_SEC,
    SEQ_LEN,
    SMOOTH_WINDOW,
    build_frame_predictions,
    format_exercise_name,
    format_ts,
    load_categorized_exercises,
    load_model,
    make_sliding_windows,
    merge_short_segments,
    render_annotated_video,
    smooth_probabilities_centered,
)
from rep_engine import count_segment_reps
from src.constants import RAW_POINTS_33
from src.data.extractor import _ensure_task_model, _interpolate_missing_coords
from src.data.features import extract_features_by_method

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORM_PATH = PROJECT_ROOT / "artifacts" / "reference" / "seed42" / "normalization_mix_v2.npz"
_STATS = np.load(NORM_PATH)
_MEAN = _STATS["mean"]
_STD = _STATS["std"]

_LM_COUNT = len(RAW_POINTS_33) * 4  # 33 * 4 = 132
_ROW_COLS: List[str] = []
for _pt in RAW_POINTS_33:
    _ROW_COLS.extend([f"{_pt}_x", f"{_pt}_y", f"{_pt}_z", f"{_pt}_visibility"])
_DF_COLS: List[str] = ["Frame"] + _ROW_COLS

_SESSION_TTL_SEC = 30 * 60
_VIDEO_TTL_SEC = 60 * 60
_LOCK = threading.Lock()
_SESSIONS: Dict[str, "StreamSession"] = {}
_VIDEOS: Dict[str, Tuple[Path, float]] = {}

# Cached MediaPipe detectors (avoids 3-5s LiteRT startup delay on every video!)
_DETECTOR_LOCK = threading.Lock()
_DETECTORS: Dict[int, object] = {}
_DETECTOR_TS: Dict[int, int] = {}


def _get_cached_detector(complexity: int):
    import mediapipe as mp  # noqa: F401
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    with _DETECTOR_LOCK:
        det = _DETECTORS.get(complexity)
        if det is None:
            task_path = _ensure_task_model(model_complexity=complexity)
            options = mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=task_path),
                output_segmentation_masks=False,
                min_pose_detection_confidence=0.5,
                min_tracking_confidence=0.5,
                running_mode=mp_vision.RunningMode.VIDEO,
            )
            det = mp_vision.PoseLandmarker.create_from_options(options)
            _DETECTORS[complexity] = det
            _DETECTOR_TS[complexity] = 0
        return det


def _next_detector_ts(complexity: int, step_ms: int) -> int:
    ts = _DETECTOR_TS.get(complexity, 0) + max(1, step_ms)
    _DETECTOR_TS[complexity] = ts
    return ts


# --------------------------------------------------------------------------- #
# Stable Exercise Tracker (hysteresis + min switch duration + no rep wipes)
# --------------------------------------------------------------------------- #

@dataclass
class StableExerciseTracker:
    """Provisional -> Confirmed exercise tracker (prevents lost initial reps & mid-set resets).

    Rules:
      - Provisional phase (confirmed=False): immediately displays the latest confident
        prediction (badge: CHECKING) with NO 1.5s hysteresis so early mistakes like
        Hip Thrust -> Bench Press self-correct right away. Once the same label wins
        ``confirm_updates`` consecutive updates, it becomes confirmed (badge: LIVE).
      - Confirmed phase (confirmed=True): brief "Uncertain" dips keep the active exercise
        and rep state. Switching requires the SAME competing label to persist for at least
        ``min_switch_sec`` AND ``min_switch_updates`` AND beat ``cur_prob + switch_margin``.
    """

    conf_thr: float = DEFAULT_CONF_THRESHOLD
    confirm_updates: int = 3
    min_confirm_sec: float = 2.0
    min_switch_sec: float = 1.5
    switch_margin: float = 0.08
    min_switch_updates: int = 3
    min_switch_conf: float = 0.55

    confirmed: bool = False
    cur_raw: str = ""
    cur_label: str = "Detecting..."
    cur_conf: float = 0.0
    hud_label: str = "Detecting..."
    hud_conf: float = 0.0

    pending_raw: str = ""
    pending_since_t: float = 0.0
    pending_seg_idx: int = 0
    pending_count: int = 0
    last_switch_seg_idx: int = 0

    def update(self, probs: np.ndarray, t_sec: float, seg_len: int = 0) -> bool:
        """Processes smoothed probability vector at timestamp ``t_sec``.

        Returns True ONLY when a genuine exercise switch occurred AFTER confirmation
        (caller should advance ``seg_offset`` to ``self.last_switch_seg_idx`` to preserve
        landmarks recorded while the new exercise was being confirmed).
        """
        best_i = int(np.argmax(probs))
        avg_conf = float(probs[best_i])
        new_raw = "Uncertain" if avg_conf < self.conf_thr else ACTIONS[best_i]

        # ------------------------------------------------------------------ #
        # Phase 1: Provisional (NOT yet confirmed — self-correct immediately)
        # ------------------------------------------------------------------ #
        if not self.confirmed:
            if new_raw == "Uncertain":
                self.hud_label = "Uncertain" if self.cur_raw == "" else self.cur_label
                self.hud_conf = avg_conf
                self.pending_raw = ""
                self.pending_count = 0
                return False

            # Update displayed provisional label immediately (no 1.5s lock!)
            self.cur_raw = new_raw
            self.cur_label = format_exercise_name(new_raw)
            self.cur_conf = avg_conf
            self.hud_label = self.cur_label
            self.hud_conf = avg_conf

            if new_raw == self.pending_raw:
                self.pending_count += 1
            else:
                self.pending_raw = new_raw
                self.pending_since_t = t_sec
                self.pending_seg_idx = seg_len
                self.pending_count = 1

            held_sec = max(0.0, t_sec - self.pending_since_t)
            if self.pending_count >= self.confirm_updates and held_sec >= self.min_confirm_sec:
                self.confirmed = True
                self.pending_raw = ""
                self.pending_count = 0
            return False

        # ------------------------------------------------------------------ #
        # Phase 2: Confirmed (hysteresis protects active exercise & reps)
        # ------------------------------------------------------------------ #
        if new_raw == "Uncertain":
            self.hud_label = self.cur_label
            self.hud_conf = avg_conf
            self.pending_raw = ""
            self.pending_count = 0
            return False

        if new_raw == self.cur_raw:
            self.cur_conf = avg_conf
            self.hud_label = self.cur_label
            self.hud_conf = avg_conf
            self.pending_raw = ""
            self.pending_count = 0
            return False

        cur_prob_now = float(probs[ACTIONS.index(self.cur_raw)]) if self.cur_raw in ACTIONS else 0.0
        switch_thr = max(self.conf_thr, self.min_switch_conf)
        beats_margin = (avg_conf >= switch_thr) and (avg_conf >= cur_prob_now + self.switch_margin)

        if beats_margin:
            if new_raw == self.pending_raw:
                self.pending_count += 1
            else:
                self.pending_raw = new_raw
                self.pending_since_t = t_sec
                self.pending_seg_idx = seg_len
                self.pending_count = 1

            held_sec = max(0.0, t_sec - self.pending_since_t)
            if self.pending_count >= self.min_switch_updates and held_sec >= self.min_switch_sec:
                self.cur_raw = new_raw
                self.cur_label = format_exercise_name(new_raw)
                self.cur_conf = avg_conf
                self.hud_label = self.cur_label
                self.hud_conf = avg_conf
                self.last_switch_seg_idx = self.pending_seg_idx
                self.pending_raw = ""
                self.pending_count = 0
                return True
        else:
            self.pending_raw = ""
            self.pending_count = 0

        self.hud_label = self.cur_label
        self.hud_conf = self.cur_conf
        return False


def bridge_uncertain_gaps(
    frame_labels: List[str],
    probs: np.ndarray,
    spans: List[Tuple[int, int]],
    fps: float,
    max_gap_sec: float = 6.0,
    min_flank_prob: float = 0.25,
    max_other_prob: float = 0.50,
) -> List[str]:
    """Bridges short Uncertain gaps between IDENTICAL flanking exercises only if:
      1. left_label == right_label and left_label != "Uncertain"
      2. gap duration <= max_gap_sec
      3. mean prob of left_label inside gap >= min_flank_prob AND no other class >= max_other_prob
    """
    n = len(frame_labels)
    if n == 0 or fps <= 0:
        return frame_labels
    max_gap_frames = int(round(max_gap_sec * fps))

    # Build contiguous segments [label, start, end)
    segs: List[List] = []
    s = 0
    for i in range(1, n):
        if frame_labels[i] != frame_labels[s]:
            segs.append([frame_labels[s], s, i])
            s = i
    segs.append([frame_labels[s], s, n])

    out = list(frame_labels)
    for idx in range(1, len(segs) - 1):
        lbl, gs, ge = segs[idx]
        if lbl != "Uncertain":
            continue
        left_lbl = segs[idx - 1][0]
        right_lbl = segs[idx + 1][0]
        if left_lbl != right_lbl or left_lbl == "Uncertain" or left_lbl not in ACTIONS:
            continue
        if (ge - gs) > max_gap_frames:
            continue

        # Collect window indices whose midpoint lies inside [gs, ge)
        gap_w = [wi for wi, (ws, we) in enumerate(spans) if gs <= ((ws + we) // 2) < ge]
        if not gap_w:
            continue
        gap_mean = probs[gap_w].mean(axis=0)
        flank_idx = ACTIONS.index(left_lbl)
        flank_prob = float(gap_mean[flank_idx])
        other_probs = np.delete(gap_mean, flank_idx)
        max_other = float(other_probs.max()) if len(other_probs) > 0 else 0.0

        if flank_prob >= min_flank_prob and max_other < max_other_prob:
            for i in range(gs, ge):
                out[i] = left_lbl
    return out

app = FastAPI(title="SkelGym — Real-Time Web App (Port 8000)")


@app.on_event("startup")
def _prewarm_mediapipe_detector():
    """Pre-warm MediaPipe PoseLandmarker (complexity=1) at startup to avoid first-upload delay."""
    try:
        _get_cached_detector(1)
    except Exception as exc:
        print(f"[startup] MediaPipe pre-warm skipped: {exc}")
STATIC_DIR = PROJECT_ROOT / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@dataclass
class StreamSession:
    session_id: str
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)

    # Rolling live state (for Live Webcam tab)
    window_world: Deque[List[float]] = field(default_factory=lambda: deque(maxlen=SEQ_LEN))
    prob_buf: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=5))
    seg_world_rows: List[List[float]] = field(default_factory=list)
    seg_timestamps: List[float] = field(default_factory=list)
    cur_raw_label: str = ""
    cur_label: str = "Detecting..."
    cur_conf: float = 0.0
    cur_reps: int = 0
    cur_hold_s: float = 0.0
    pending_raw_label: str = ""
    pending_count: int = 0
    hud_label: str = "Detecting..."
    hud_conf: float = 0.0
    frame_counter: int = 0

    # Cached video analysis for zero-reupload H.264 MP4 rendering
    temp_input_path: Optional[Path] = None
    finalized: Optional[Dict[str, object]] = None


def _remove_file_quiet(path: Optional[Path]) -> None:
    if path and path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def _cleanup_stale_locked(now: float) -> None:
    stale_sids = [sid for sid, s in _SESSIONS.items() if (now - s.last_active) > _SESSION_TTL_SEC]
    for sid in stale_sids:
        old = _SESSIONS.pop(sid, None)
        if old:
            _remove_file_quiet(old.temp_input_path)

    stale_vids = [vid for vid, (_, ts) in _VIDEOS.items() if (now - ts) > _VIDEO_TTL_SEC]
    for vid in stale_vids:
        path, _ = _VIDEOS.pop(vid, (None, 0.0))
        _remove_file_quiet(path)


def _get_or_create_session(session_id: str) -> StreamSession:
    now = time.time()
    with _LOCK:
        _cleanup_stale_locked(now)
        sess = _SESSIONS.get(session_id)
        if sess is None:
            sess = StreamSession(session_id=session_id, created_at=now, last_active=now)
            _SESSIONS[session_id] = sess
        else:
            sess.last_active = now
        return sess


def _estimate_fps(timestamps: List[float], fallback: float = 30.0) -> float:
    if len(timestamps) >= 3:
        diffs = np.diff(np.asarray(timestamps, dtype=np.float64))
        valid = diffs[(diffs > 1e-4) & (diffs < 1.0)]
        if len(valid) > 0:
            return float(np.clip(1.0 / float(np.median(valid)), 5.0, 120.0))
    if len(timestamps) >= 2:
        span = timestamps[-1] - timestamps[0]
        if span > 0.05:
            return float(np.clip((len(timestamps) - 1) / span, 5.0, 120.0))
    return float(np.clip(fallback if fallback > 0 else 30.0, 5.0, 120.0))


def _sanitize_row(row: Optional[List[float]]) -> List[float]:
    if not row or len(row) != _LM_COUNT:
        return [0.0] * _LM_COUNT
    return [float(v) if np.isfinite(v) else 0.0 for v in row]


def _run_model_probs(window_rows: List[List[float]]) -> np.ndarray:
    model, _ = load_model()
    df_w = pd.DataFrame(window_rows, columns=_ROW_COLS)
    feats = extract_features_by_method(df_w, method=FEATURE_METHOD)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    feats = ((feats - _MEAN) / _STD).astype(np.float32)
    with torch.no_grad():
        x = torch.from_numpy(feats[np.newaxis, :, :]).to(DEVICE)
        return torch.softmax(model(x), dim=-1).cpu().numpy()[0]


def _ndjson(obj: Dict[str, object]) -> bytes:
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")


# --------------------------------------------------------------------------- #
# Pydantic Schemas
# --------------------------------------------------------------------------- #

class FrameSample(BaseModel):
    t: float
    world: Optional[List[float]] = None
    has_pose: bool = True


class ResetRequest(BaseModel):
    session_id: str


class StreamStepRequest(BaseModel):
    session_id: str
    frames: List[FrameSample] = []
    conf_threshold: float = DEFAULT_CONF_THRESHOLD
    video_fps: float = 30.0


class RenderFromSessionRequest(BaseModel):
    session_id: str


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

class IncrementalRepCounter:
    """O(1) per-frame rep counter with 3-frame median filter & occluded-limb filtering."""

    # MediaPipe 33-landmark indices
    L_SH, R_SH = 11, 12
    L_EL, R_EL = 13, 14
    L_WR, R_WR = 15, 16
    L_HP, R_HP = 23, 24
    L_KN, R_KN = 25, 26
    L_AN, R_AN = 27, 28

    FLEXION_EXERCISES = {
        "barbell biceps curl", "hammer curl", "lat pulldown", "pull up",
        "t bar row", "leg raises", "chest fly machine",
    }

    def __init__(self):
        self.reset()

    def reset(self):
        self.exercise: str = ""
        self.reps: int = 0
        self.state: str = "unknown"
        self.last_rep_t: float = -10.0
        self.min_ang: Optional[float] = None
        self.max_ang: Optional[float] = None
        self.median_buf: Deque[float] = deque(maxlen=3)
        self.left_hist: Deque[Tuple[float, float]] = deque(maxlen=8)
        self.right_hist: Deque[Tuple[float, float]] = deque(maxlen=8)
        # Biomechanics & telemetry state
        self.prev_ang: Optional[float] = None
        self.prev_t: Optional[float] = None
        self.ang_vel: float = 0.0
        self.phase: str = "start"
        self.raise_start_t: Optional[float] = None
        self.peak_start_t: Optional[float] = None
        self.lower_start_t: Optional[float] = None
        self.cur_peak_deg: float = 0.0
        self.cur_peak_vel: float = 0.0
        self.hold_start_t: Optional[float] = None
        self.rep_scores: List[Dict[str, object]] = []
        self.last_metrics: Dict[str, object] = {}

    @staticmethod
    def _pt(row: List[float], idx: int) -> Tuple[np.ndarray, float]:
        base = idx * 4
        return np.array([row[base], row[base + 1], row[base + 2]], dtype=np.float32), float(row[base + 3])

    @staticmethod
    def _ang(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ba = a - b
        bc = c - b
        denom = max(float(np.linalg.norm(ba) * np.linalg.norm(bc)), 1e-8)
        cos_v = max(-1.0, min(1.0, float(np.dot(ba, bc) / denom)))
        return float(np.degrees(np.arccos(cos_v)))

    @staticmethod
    def _jitter(hist: Deque[Tuple[float, float]]) -> float:
        if len(hist) < 3:
            return 0.0
        vals = [h[0] for h in hist]
        vis = max(float(np.mean([h[1] for h in hist])), 0.1)
        var = float(np.var(vals))
        return var / vis

    def _extract_bilateral(self, row: List[float], l_trip: Tuple[int, int, int], r_trip: Tuple[int, int, int]) -> float:
        la, lva = self._pt(row, l_trip[0])
        lb, lvb = self._pt(row, l_trip[1])
        lc, lvc = self._pt(row, l_trip[2])
        ra, rva = self._pt(row, r_trip[0])
        rb, rvb = self._pt(row, r_trip[1])
        rc, rvc = self._pt(row, r_trip[2])

        l_ang = self._ang(la, lb, lc)
        r_ang = self._ang(ra, rb, rc)
        l_vis = min(lva, lvb, lvc)
        r_vis = min(rva, rvb, rvc)

        self.left_hist.append((l_ang, l_vis))
        self.right_hist.append((r_ang, r_vis))

        lj = self._jitter(self.left_hist)
        rj = self._jitter(self.right_hist)
        if lj > 0 and rj > 0:
            if lj > 4.0 * rj:
                return r_ang
            if rj > 4.0 * lj:
                return l_ang
        return r_ang if r_vis > l_vis + 0.15 else (l_ang if l_vis > r_vis + 0.15 else 0.5 * (l_ang + r_ang))

    def update(self, exercise_label: str, row: List[float], t_sec: float) -> int:
        norm = exercise_label.strip().lower().replace("_", " ")
        if norm in ("uncertain", "unknown", ""):
            return self.reps

        if norm == "plank":
            if self.exercise != "plank":
                self.exercise = "plank"
                self.hold_start_t = t_sec
            hold_s = round(max(0.0, t_sec - (self.hold_start_t or t_sec)), 1)
            l_align = self._ang(self._pt(row, self.L_SH)[0], self._pt(row, self.L_HP)[0], self._pt(row, self.L_AN)[0])
            r_align = self._ang(self._pt(row, self.R_SH)[0], self._pt(row, self.R_HP)[0], self._pt(row, self.R_AN)[0])
            align = 0.5 * (l_align + r_align)
            l_el = self._ang(self._pt(row, self.L_SH)[0], self._pt(row, self.L_EL)[0], self._pt(row, self.L_WR)[0])
            r_el = self._ang(self._pt(row, self.R_SH)[0], self._pt(row, self.R_EL)[0], self._pt(row, self.R_WR)[0])
            score = max(40, min(100, int(100 - max(0.0, 168.0 - align) * 1.5)))
            self.last_metrics = {
                "exercise": "plank",
                "phase": "hold",
                "angle": round(align, 1),
                "vel": 0.0,
                "l_sh": round(l_align, 1),
                "r_sh": round(r_align, 1),
                "l_el": round(l_el, 1),
                "r_el": round(r_el, 1),
                "hold_s": hold_s,
                "sym_diff": round(abs(l_align - r_align), 1),
                "rep_scores": [{"rep": 1, "score": score, "peak_deg": round(align, 1), "raise_s": hold_s, "lower_s": 0.0, "sym_diff": round(abs(l_align - r_align), 1)}],
            }
            return self.reps

        if norm != self.exercise:
            self.exercise = norm
            self.state = "unknown"
            self.min_ang = None
            self.max_ang = None
            self.median_buf.clear()
            self.left_hist.clear()
            self.right_hist.clear()

        if norm == "chest fly machine":
            l_wr, _ = self._pt(row, self.L_WR)
            r_wr, _ = self._pt(row, self.R_WR)
            l_sh, _ = self._pt(row, self.L_SH)
            r_sh, _ = self._pt(row, self.R_SH)
            sh_w = max(abs(float(l_sh[0] - r_sh[0])), 0.15)
            wrist_dist = float(np.linalg.norm(l_wr[:2] - r_wr[:2]))
            raw_ang = min(180.0, 120.0 * (wrist_dist / sh_w))
        elif norm == "russian twist":
            l_hp, _ = self._pt(row, self.L_HP)
            r_hp, _ = self._pt(row, self.R_HP)
            l_wr, _ = self._pt(row, self.L_WR)
            r_wr, _ = self._pt(row, self.R_WR)
            l_sh, _ = self._pt(row, self.L_SH)
            r_sh, _ = self._pt(row, self.R_SH)
            sh_w = max(abs(float(l_sh[0] - r_sh[0])), 0.15)
            twist_dx = 0.5 * (float(l_wr[0] + r_wr[0]) - float(l_hp[0] + r_hp[0]))
            raw_ang = max(0.0, min(180.0, 90.0 + 60.0 * (twist_dx / sh_w)))
        elif norm in ("squat", "leg extension"):
            raw_ang = self._extract_bilateral(row, (self.L_HP, self.L_KN, self.L_AN), (self.R_HP, self.R_KN, self.R_AN))
        elif norm in ("deadlift", "romanian deadlift", "hip thrust", "leg raises"):
            raw_ang = self._extract_bilateral(row, (self.L_SH, self.L_HP, self.L_KN), (self.R_SH, self.R_HP, self.R_KN))
        elif norm == "lateral raise":
            raw_ang = self._extract_bilateral(row, (self.L_HP, self.L_SH, self.L_EL), (self.R_HP, self.R_SH, self.R_EL))
        else:
            raw_ang = self._extract_bilateral(row, (self.L_SH, self.L_EL, self.L_WR), (self.R_SH, self.R_EL, self.R_WR))

        # 3-frame median filter to eliminate 1-frame MediaPipe spikes
        self.median_buf.append(raw_ang)
        ang = float(np.median(self.median_buf)) if len(self.median_buf) == 3 else raw_ang
        sig = -ang if norm in self.FLEXION_EXERCISES else ang

        if self.min_ang is None or sig < self.min_ang:
            self.min_ang = sig
        if self.max_ang is None or sig > self.max_ang:
            self.max_ang = sig

        rng = self.max_ang - self.min_ang
        min_rng = 15.0 if norm == "russian twist" else (22.0 if norm == "hip thrust" else 35.0)
        if rng < min_rng:
            return self.reps

        low_thr = self.min_ang + 0.35 * rng
        high_thr = self.min_ang + 0.65 * rng
        min_gap = 0.25 if norm == "russian twist" else 0.8

        if sig <= low_thr:
            if norm == "russian twist" and self.state == "unknown":
                if (t_sec - self.last_rep_t) >= min_gap:
                    self.reps += 1
                    self.last_rep_t = t_sec
            if self.state == "UP" and self.lower_start_t is not None:
                lower_s = max(0.1, round(t_sec - self.lower_start_t, 2))
                if self.rep_scores:
                    self.rep_scores[-1]["lower_s"] = lower_s
            self.state = "DOWN"
            self.phase = "start"
            self.raise_start_t = None
            self.peak_start_t = None
            self.lower_start_t = None
            self.cur_peak_deg = ang
            self.cur_peak_vel = 0.0
        elif sig >= high_thr and self.state in ("DOWN", "unknown"):
            if (t_sec - self.last_rep_t) >= min_gap:
                self.reps += 1
                raise_s = round(t_sec - self.raise_start_t, 2) if self.raise_start_t is not None else 0.8
                self.last_rep_t = t_sec
                # Compute form score (0-100) for Lateral Raise
                l_sh = self._ang(self._pt(row, self.L_HP)[0], self._pt(row, self.L_SH)[0], self._pt(row, self.L_EL)[0])
                r_sh = self._ang(self._pt(row, self.R_HP)[0], self._pt(row, self.R_SH)[0], self._pt(row, self.R_EL)[0])
                sym_diff = abs(l_sh - r_sh)
                score = 100
                if norm == "hip thrust":
                    if self.cur_peak_deg < 160:
                        score -= min(20, int((160 - self.cur_peak_deg) * 0.8))
                else:
                    if self.cur_peak_deg < 75:
                        score -= min(20, int((75 - self.cur_peak_deg) * 0.8))
                if sym_diff > 12:
                    score -= min(15, int((sym_diff - 12) * 0.8))
                if raise_s < 0.5:
                    score -= 10
                score = max(40, min(100, score))
                self.rep_scores.append({
                    "rep": self.reps,
                    "score": score,
                    "peak_deg": round(self.cur_peak_deg, 1),
                    "raise_s": raise_s,
                    "lower_s": 0.0,
                    "hold_s": 0.0,
                    "sym_diff": round(sym_diff, 1),
                    "peak_vel": round(self.cur_peak_vel, 1),
                })
                if len(self.rep_scores) > 6:
                    self.rep_scores.pop(0)
            self.state = "UP"
            self.phase = "peak"
            self.peak_start_t = t_sec
        else:
            if self.state == "DOWN":
                self.phase = "raise"
                if self.raise_start_t is None:
                    self.raise_start_t = t_sec
            elif self.state == "UP":
                self.phase = "lower"
                if self.lower_start_t is None:
                    self.lower_start_t = t_sec

        # Update live velocity & joint angles
        if self.prev_ang is not None and self.prev_t is not None and t_sec > self.prev_t:
            self.ang_vel = (ang - self.prev_ang) / (t_sec - self.prev_t)
        else:
            self.ang_vel = 0.0
        self.prev_ang = ang
        self.prev_t = t_sec
        if ang > self.cur_peak_deg:
            self.cur_peak_deg = ang
        if abs(self.ang_vel) > self.cur_peak_vel:
            self.cur_peak_vel = abs(self.ang_vel)

        l_sh_ang = self._ang(self._pt(row, self.L_HP)[0], self._pt(row, self.L_SH)[0], self._pt(row, self.L_EL)[0])
        r_sh_ang = self._ang(self._pt(row, self.R_HP)[0], self._pt(row, self.R_SH)[0], self._pt(row, self.R_EL)[0])
        l_el_ang = self._ang(self._pt(row, self.L_SH)[0], self._pt(row, self.L_EL)[0], self._pt(row, self.L_WR)[0])
        r_el_ang = self._ang(self._pt(row, self.R_SH)[0], self._pt(row, self.R_EL)[0], self._pt(row, self.R_WR)[0])
        if norm == "hip thrust":
            l_hp = self._ang(self._pt(row, self.L_SH)[0], self._pt(row, self.L_HP)[0], self._pt(row, self.L_KN)[0])
            r_hp = self._ang(self._pt(row, self.R_SH)[0], self._pt(row, self.R_HP)[0], self._pt(row, self.R_KN)[0])
            l_kn = self._ang(self._pt(row, self.L_HP)[0], self._pt(row, self.L_KN)[0], self._pt(row, self.L_AN)[0])
            r_kn = self._ang(self._pt(row, self.R_HP)[0], self._pt(row, self.R_KN)[0], self._pt(row, self.R_AN)[0])
            self.last_metrics = {
                "exercise": norm,
                "phase": self.phase,
                "angle": round(ang, 1),
                "vel": round(self.ang_vel, 1),
                "l_sh": round(l_hp, 1),
                "r_sh": round(r_hp, 1),
                "l_el": round(l_kn, 1),
                "r_kn": round(r_kn, 1),
                "r_el": round(r_kn, 1),
                "sym_diff": round(abs(l_hp - r_hp), 1),
                "rep_scores": self.rep_scores,
            }
        else:
            self.last_metrics = {
                "exercise": norm,
                "phase": self.phase,
                "angle": round(ang, 1),
                "vel": round(self.ang_vel, 1),
                "l_sh": round(l_sh_ang, 1),
                "r_sh": round(r_sh_ang, 1),
                "l_el": round(l_el_ang, 1),
                "r_el": round(r_el_ang, 1),
                "sym_diff": round(abs(l_sh_ang - r_sh_ang), 1),
                "rep_scores": self.rep_scores,
            }

        return self.reps


@app.websocket("/ws/pose")
async def ws_pose(websocket: WebSocket):
    """Real-time browser MediaPipe -> WebSocket pose inference & O(1) rep counting."""
    await websocket.accept()
    world_buf: Deque[List[float]] = deque(maxlen=SEQ_LEN)
    seg_world_rows: List[Tuple[List[float], float]] = []
    was_confirmed = False
    selected_ex = ""
    rep_counter = IncrementalRepCounter()
    tracker = StableExerciseTracker(
        conf_thr=DEFAULT_CONF_THRESHOLD,
        confirm_updates=3,
        min_confirm_sec=2.0,
        min_switch_sec=1.5,
        switch_margin=0.08,
        min_switch_updates=3,
        min_switch_conf=0.55,
    )

    def _reset_state():
        nonlocal tracker, was_confirmed
        world_buf.clear()
        seg_world_rows.clear()
        was_confirmed = False
        rep_counter.reset()
        tracker = StableExerciseTracker(
            conf_thr=DEFAULT_CONF_THRESHOLD,
            confirm_updates=3,
            min_confirm_sec=2.0,
            min_switch_sec=1.5,
            switch_margin=0.08,
            min_switch_updates=3,
            min_switch_conf=0.55,
        )

    try:
        while True:
            msg = await websocket.receive_json()
            if msg.get("type") == "reset" or msg.get("reset"):
                _reset_state()
                selected_ex = str(msg.get("selected_exercise") or "").strip()
                await websocket.send_json({"type": "reset", "ok": True})
                continue

            lms = msg.get("world_landmarks") or []
            t_sec = float(msg.get("t_sec") or 0.0)

            if len(lms) == 33 and isinstance(lms[0], dict):
                row = []
                for lm in lms:
                    row.extend([
                        float(lm.get("x", 0.0)),
                        float(lm.get("y", 0.0)),
                        float(lm.get("z", 0.0)),
                        float(lm.get("visibility", 0.0)),
                    ])
            elif len(lms) == 132:
                row = [float(v) for v in lms]
            else:
                await websocket.send_json({
                    "lbl": format_exercise_name(tracker.cur_raw) if tracker.cur_raw else "Uncertain",
                    "conf": 0.0,
                    "reps": rep_counter.reps,
                    "hold": not tracker.confirmed,
                    "ok": False,
                    "t_sec": t_sec,
                })
                continue

            world_buf.append(row)
            seg_world_rows.append((row, t_sec))

            lbl = format_exercise_name(tracker.cur_raw) if tracker.cur_raw else "Uncertain"
            conf = 0.0
            hold = not tracker.confirmed
            ok = False

            if len(world_buf) < SEQ_LEN and selected_ex:
                rep_counter.update(selected_ex, row, t_sec)

            if len(world_buf) == SEQ_LEN:
                probs = _run_model_probs(list(world_buf))
                switched = tracker.update(probs, t_sec, seg_len=len(seg_world_rows) - 1)
                lbl = selected_ex if selected_ex else (format_exercise_name(tracker.cur_raw) if tracker.cur_raw else "Uncertain")
                conf = float(tracker.cur_conf)
                hold = not tracker.confirmed
                ok = lbl != "Uncertain"
                if switched and not selected_ex:
                    # If an early misclassification (e.g. Decline Bench Press -> Hip Thrust)
                    # happened within the first 6s, replay from frame 0 so Rep 1 isn't lost.
                    if t_sec > 6.0:
                        seg_world_rows = seg_world_rows[tracker.last_switch_seg_idx :]
                    rep_counter.reset()
                    if ok:
                        for r, ts in seg_world_rows:
                            rep_counter.update(lbl, r, ts)
                elif not was_confirmed and tracker.confirmed and not selected_ex:
                    lbl_norm = lbl.strip().lower().replace("_", " ")
                    if ok and rep_counter.exercise != lbl_norm:
                        rep_counter.reset()
                        for r, ts in seg_world_rows:
                            rep_counter.update(lbl, r, ts)
                    elif ok:
                        rep_counter.update(lbl, row, t_sec)
                elif ok or selected_ex:
                    rep_ex = selected_ex or lbl
                    rep_counter.update(rep_ex, row, t_sec)
                was_confirmed = tracker.confirmed

            await websocket.send_json({
                "lbl": lbl,
                "conf": round(float(conf), 4),
                "reps": int(rep_counter.reps),
                "hold": bool(hold),
                "ok": bool(ok),
                "t_sec": round(t_sec, 3),
                "metrics": rep_counter.last_metrics,
            })
    except WebSocketDisconnect:
        return


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/config")
def get_config() -> Dict[str, object]:
    return {
        "categories": load_categorized_exercises(),
        "supported_exercises": [format_exercise_name(e) for e in ACTIONS],
        "seq_len": SEQ_LEN,
        "stride": DEFAULT_STRIDE,
        "smooth_window": SMOOTH_WINDOW,
        "min_segment_sec": MIN_SEGMENT_SEC,
        "default_conf_threshold": int(DEFAULT_CONF_THRESHOLD * 100),
        "device": str(DEVICE),
    }


@app.post("/api/reset")
def reset_session(req: ResetRequest) -> Dict[str, object]:
    now = time.time()
    with _LOCK:
        _cleanup_stale_locked(now)
        old = _SESSIONS.pop(req.session_id, None)
        if old:
            _remove_file_quiet(old.temp_input_path)
        _SESSIONS[req.session_id] = StreamSession(
            session_id=req.session_id,
            created_at=now,
            last_active=now,
        )
    return {"ok": True, "session_id": req.session_id}


@app.post("/api/analyze_stream")
async def analyze_stream(
    session_id: str = Form(...),
    model_quality: str = Form("full"),
    conf_threshold: float = Form(DEFAULT_CONF_THRESHOLD),
    selected_exercise: str = Form(""),
    video: UploadFile = File(...),
):
    """Runs single-pass Python MediaPipe Pose (100% parity with port 7860) and streams NDJSON."""
    suffix = Path(video.filename or "input.mp4").suffix or ".mp4"
    tmp_in = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_in_path = Path(tmp_in.name)
    content = await video.read()
    tmp_in.write(content)
    tmp_in.close()

    complexity = 2 if model_quality == "heavy" else (0 if model_quality == "lite" else 1)
    conf_thr = float(np.clip(conf_threshold, 0.0, 0.99))

    now = time.time()
    with _LOCK:
        _cleanup_stale_locked(now)
        old = _SESSIONS.pop(session_id, None)
        if old:
            _remove_file_quiet(old.temp_input_path)
        sess = StreamSession(session_id=session_id, created_at=now, last_active=now, temp_input_path=tmp_in_path)
        _SESSIONS[session_id] = sess

    def event_generator() -> Iterator[bytes]:
        import queue
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        cap = cv2.VideoCapture(str(tmp_in_path))
        if not cap.isOpened():
            yield _ndjson({"type": "error", "message": "Could not open uploaded video file."})
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        max_width = 640

        yield _ndjson({
            "type": "meta",
            "fps": float(fps),
            "total_frames": total_video_frames,
            "width": width,
            "height": height,
            "quality": model_quality,
        })

        detector = _get_cached_detector(complexity)

        img_records: List[List[float]] = []
        world_records: List[List[float]] = []
        world_buf: Deque[List[float]] = deque(maxlen=SEQ_LEN)
        seg_world_rows: List[List[float]] = []
        frame_idx = 0
        frame_stride = max(1, int(round(fps / 12.0)))  # Adaptive ~12 Hz sampling for 24/30/60 FPS videos
        step_ms = max(1, int(round(1000.0 * frame_stride / max(1.0, fps))))
        t_start = time.perf_counter()

        # Decoupled background worker for Transformer + rep_engine (zero spikes in MediaPipe loop!)
        infer_queue: "queue.Queue[Optional[Tuple[List[List[float]], List[List[float]], float]]]" = queue.Queue(maxsize=16)
        live_lock = threading.Lock()
        live_state = {"lbl": "Detecting...", "conf": 0.0, "reps": 0, "hold": 0.0, "confirmed": False}

        def _inference_worker() -> None:
            prob_buf: Deque[np.ndarray] = deque(maxlen=5)
            tracker = StableExerciseTracker(
                conf_thr=conf_thr, confirm_updates=3, min_confirm_sec=2.0,
                min_switch_sec=1.5, switch_margin=0.08, min_switch_updates=3,
            )
            cur_reps = 0
            cur_hold_s = 0.0
            seg_offset = 0

            while True:
                item = infer_queue.get()
                if item is None:
                    break
                win_snapshot, seg_snapshot, t_sec = item
                probs = _run_model_probs(win_snapshot)
                prob_buf.append(probs)
                avg_p = np.mean(list(prob_buf), axis=0)

                switched = tracker.update(avg_p, t_sec, seg_len=len(seg_snapshot))
                if switched:
                    # Genuine exercise switch: preserve landmarks captured since pending_since_t
                    seg_offset = tracker.last_switch_seg_idx
                    cur_reps = 0
                    cur_hold_s = 0.0

                # Only count reps once confirmed; ALWAYS recompute over complete active segment
                # from seg_offset (0 on initial confirm) and REPLACE cur_reps (never add!).
                active_seg = seg_snapshot[seg_offset:]
                if tracker.confirmed and tracker.cur_raw not in ("", "Uncertain") and len(active_seg) >= 6:
                    df_seg = pd.DataFrame(active_seg, columns=_ROW_COLS)
                    r_res = count_segment_reps(df_seg, tracker.cur_raw, fps=fps)
                    cur_reps = max(cur_reps, int(r_res["reps"]))
                    cur_hold_s = max(cur_hold_s, float(r_res["hold_seconds"]))

                with live_lock:
                    live_state["lbl"] = tracker.hud_label
                    live_state["conf"] = tracker.hud_conf
                    live_state["reps"] = cur_reps
                    live_state["hold"] = cur_hold_s
                    live_state["confirmed"] = tracker.confirmed

        worker_thread = threading.Thread(target=_inference_worker, daemon=True)
        worker_thread.start()

        chunk: List[Dict[str, object]] = []
        chunk_size = 4  # Smaller chunks = first skeleton hits browser in ~0.15s!
        last_img_row_no_frame: List[float] = [0.0] * _LM_COUNT
        last_pts_2d: List[Optional[List[float]]] = []
        last_w_no_frame: List[float] = [0.0] * _LM_COUNT
        last_has_world = False

        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1

                if (frame_idx % frame_stride == 1) or frame_idx == 1:
                    proc = frame
                    if width > max_width:
                        new_h = max(1, int(round(height * (max_width / width))))
                        proc = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)

                    rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    with _DETECTOR_LOCK:
                        ts_ms = _next_detector_ts(complexity, step_ms)
                        res = detector.detect_for_video(mp_img, ts_ms)

                    if res.pose_landmarks and len(res.pose_landmarks) > 0:
                        tmp_img: List[float] = []
                        tmp_pts: List[Optional[List[float]]] = []
                        for lm in res.pose_landmarks[0]:
                            vis = 1.0 if lm.visibility is None else float(lm.visibility)
                            tmp_img.extend([float(lm.x), float(lm.y), float(lm.z), vis])
                            tmp_pts.append([round(float(lm.x), 4), round(float(lm.y), 4)])
                        last_img_row_no_frame = tmp_img
                        last_pts_2d = tmp_pts
                    else:
                        last_img_row_no_frame = [0.0] * _LM_COUNT
                        last_pts_2d = []

                    if res.pose_world_landmarks and len(res.pose_world_landmarks) > 0:
                        tmp_w: List[float] = []
                        for lm in res.pose_world_landmarks[0]:
                            vis = 1.0 if lm.visibility is None else float(lm.visibility)
                            tmp_w.extend([float(lm.x), float(lm.y), float(lm.z), vis])
                        last_w_no_frame = tmp_w
                        last_has_world = True
                    else:
                        last_w_no_frame = [0.0] * _LM_COUNT
                        last_has_world = False

                img_records.append([float(frame_idx)] + list(last_img_row_no_frame))
                pts_2d = last_pts_2d
                world_records.append([float(frame_idx)] + list(last_w_no_frame))
                if last_has_world:
                    world_buf.append(list(last_w_no_frame))
                    seg_world_rows.append(list(last_w_no_frame))

                # Non-blocking enqueue to background Transformer + rep_engine thread
                if len(world_buf) == SEQ_LEN and frame_idx % 4 == 0:
                    try:
                        infer_queue.put_nowait((list(world_buf), list(seg_world_rows), frame_idx / max(1.0, fps)))
                    except queue.Full:
                        pass

                with live_lock:
                    hud_lbl = live_state["lbl"]
                    hud_conf = live_state["conf"]
                    cur_reps = live_state["reps"]
                    cur_hold_s = live_state["hold"]
                    is_confirmed = live_state["confirmed"]

                chunk.append({
                    "i": frame_idx - 1,
                    "pts": pts_2d,
                    "lbl": hud_lbl,
                    "conf": round(hud_conf * 100.0, 1),
                    "reps": cur_reps,
                    "hold": round(cur_hold_s, 1),
                    "ok": is_confirmed,
                })

                if len(chunk) >= chunk_size:
                    elapsed = max(0.05, time.perf_counter() - t_start)
                    yield _ndjson({
                        "type": "frames",
                        "frames": chunk,
                        "analyzed": frame_idx,
                        "total_frames": total_video_frames or frame_idx,
                        "proc_fps": round(frame_idx / elapsed, 1),
                    })
                    chunk = []
        finally:
            try:
                infer_queue.put(None, timeout=1.0)
            except Exception:
                pass
            worker_thread.join(timeout=2.0)
            cap.release()

        if chunk:
            elapsed = max(0.05, time.perf_counter() - t_start)
            yield _ndjson({
                "type": "frames",
                "frames": chunk,
                "analyzed": frame_idx,
                "total_frames": total_video_frames or frame_idx,
                "proc_fps": round(frame_idx / elapsed, 1),
            })

        total_frames = len(img_records)
        if total_frames == 0:
            yield _ndjson({"type": "error", "message": "Could not read any frames from the video."})
            return

        # ------------------------------------------------------------------ #
        # Exact port 7860 post-processing (100% parity!)
        # ------------------------------------------------------------------ #
        max_gap_frames = max(1, int(round(0.5 * fps)))
        df_img = _interpolate_missing_coords(pd.DataFrame(img_records, columns=_DF_COLS), max_gap_frames=max_gap_frames)
        df_world = _interpolate_missing_coords(pd.DataFrame(world_records, columns=_DF_COLS), max_gap_frames=max_gap_frames)

        vis_cols = [c for c in df_img.columns if c.endswith("_visibility")]
        detected_frames = int((df_img[vis_cols].mean(axis=1) > 0.05).sum()) if vis_cols else total_frames
        detect_pct = (detected_frames / max(1, total_frames)) * 100.0

        model, _ = load_model()
        features = extract_features_by_method(df_world, method=FEATURE_METHOD)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        features = ((features - _MEAN) / _STD).astype(np.float32)

        windows, spans = make_sliding_windows(features, seq_len=SEQ_LEN, stride=DEFAULT_STRIDE)
        with torch.no_grad():
            probs = torch.softmax(model(torch.from_numpy(windows).to(DEVICE)), dim=-1).cpu().numpy()

        win_labels, win_confs = smooth_probabilities_centered(probs, k=SMOOTH_WINDOW, conf_threshold=conf_thr)
        frame_labels, frame_confs = build_frame_predictions(total_frames, spans, win_labels, win_confs)
        frame_labels = merge_short_segments(frame_labels, fps=fps, min_sec=MIN_SEGMENT_SEC)
        frame_labels = bridge_uncertain_gaps(frame_labels, probs, spans, fps=fps, max_gap_sec=6.0)

        # Build segments and exact per-frame running rep/hold arrays
        segs: List[Tuple[str, int, int]] = []
        s = 0
        for i in range(1, total_frames):
            if frame_labels[i] != frame_labels[s]:
                segs.append((frame_labels[s], s, i))
                s = i
        segs.append((frame_labels[s], s, total_frames))

        frame_reps = [0] * total_frames
        frame_hold = [0.0] * total_frames
        timeline_rows: List[List[str]] = []
        total_reps_all = 0
        feedback_tips: List[str] = []

        for lbl, st, en in segs:
            res = count_segment_reps(df_world.iloc[st:en], lbl, fps=fps)
            seg_reps = int(res["reps"])
            hold_s = float(res["hold_seconds"])
            ev_frames = list(res["event_frames"])
            avg_conf = (sum(frame_confs[st:en]) / max(1, en - st)) * 100.0

            if hold_s > 0.0:
                for i in range(st, en):
                    frame_hold[i] = round((i - st + 1) / fps, 1)
                rep_display = f"{hold_s:.1f}s hold"
                feedback_tips.append(f"{format_exercise_name(lbl)}: held {hold_s:.1f} s")
            else:
                ev_set = {st + ev for ev in ev_frames}
                running = 0
                for i in range(st, en):
                    if i in ev_set:
                        running += 1
                    frame_reps[i] = running
                rep_display = str(seg_reps)
                total_reps_all += seg_reps

            timeline_rows.append([
                format_ts(st / fps),
                format_ts(en / fps),
                format_exercise_name(lbl),
                rep_display,
                f"{avg_conf:.1f}%",
            ])

        mean_probs = probs.mean(axis=0)
        top_idx = int(np.argmax(mean_probs))
        top_label = format_exercise_name(ACTIONS[top_idx])
        top_conf = float(mean_probs[top_idx]) * 100.0
        unique_exercises = len({r[2] for r in timeline_rows if r[2] != "Uncertain"})

        selected_line = f"- **Selected Exercise:** `{selected_exercise}`\n" if selected_exercise else ""
        fb_md = "\n".join(f"- {tip}" for tip in feedback_tips) if feedback_tips else "- None"
        details_md = (
            f"{selected_line}"
            f"- **Model:** `SkelGym-Aug Dual-Branch Transformer (mix_v2)`\n"
            f"- **Confidence Threshold:** `{int(round(conf_thr * 100))}%`\n"
            f"- **Frames Analyzed:** `{total_frames}` (`{detected_frames}` with pose, `{detect_pct:.1f}%`)\n"
            f"- **Sliding Windows:** `{len(windows)}` (`{SEQ_LEN}` frames/window, stride `{DEFAULT_STRIDE}`)\n"
            f"- **Device:** `{DEVICE}`\n"
            f"**Form Feedback Seen:**\n{fb_md}"
        )

        # Save finalized data for instant H.264 MP4 rendering
        with _LOCK:
            s_obj = _SESSIONS.get(session_id)
            if s_obj is not None:
                s_obj.last_active = time.time()
                s_obj.finalized = {
                    "df_img": df_img,
                    "df_world": df_world,
                    "frame_labels": frame_labels,
                    "frame_confs": frame_confs,
                    "fps": fps,
                }

        yield _ndjson({
            "type": "final",
            "primary_exercise": top_label,
            "primary_conf": round(top_conf, 1),
            "total_reps": total_reps_all,
            "unique_exercises": unique_exercises,
            "timeline": timeline_rows,
            "details_md": details_md,
            "frame_labels": [format_exercise_name(l) for l in frame_labels],
            "frame_confs": [round(float(c) * 100.0, 1) for c in frame_confs],
            "frame_reps": frame_reps,
            "frame_hold": frame_hold,
            "fps": float(fps),
            "total_frames": total_frames,
        })

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@app.post("/api/render_mp4")
def render_mp4(req: RenderFromSessionRequest) -> Dict[str, object]:
    """Renders universal H.264 MP4 from the already-uploaded session (no re-upload)."""
    with _LOCK:
        sess = _SESSIONS.get(req.session_id)
        if sess is None or sess.finalized is None or sess.temp_input_path is None or not sess.temp_input_path.exists():
            raise HTTPException(status_code=400, detail="Run video analysis before rendering MP4.")
        fin = sess.finalized
        in_path = str(sess.temp_input_path)

    out_path, timeline_rows, total_reps, _ = render_annotated_video(
        in_path, fin["df_img"], fin["df_world"], fin["frame_labels"], fin["frame_confs"]
    )
    video_id = uuid.uuid4().hex
    with _LOCK:
        _cleanup_stale_locked(time.time())
        _VIDEOS[video_id] = (Path(out_path), time.time())

    return {
        "video_id": video_id,
        "video_url": f"/api/video/{video_id}",
        "timeline": timeline_rows,
        "total_reps": total_reps,
    }


@app.get("/api/video/{video_id}")
def get_video(video_id: str):
    with _LOCK:
        entry = _VIDEOS.get(video_id)
    if not entry or not entry[0].exists():
        raise HTTPException(status_code=404, detail="Video not found or expired.")
    return FileResponse(str(entry[0]), media_type="video/mp4", filename="skelgym_analyzed.mp4")


# --------------------------------------------------------------------------- #
# Live Webcam Endpoint (browser WebGL MediaPipe -> tiny JSON landmarks)
# --------------------------------------------------------------------------- #

@app.post("/api/stream_step")
def stream_step(req: StreamStepRequest) -> Dict[str, object]:
    sess = _get_or_create_session(req.session_id)
    conf_threshold = float(np.clip(req.conf_threshold, 0.0, 0.99))

    with _LOCK:
        for sample in req.frames:
            t_val = float(sample.t) if np.isfinite(sample.t) and sample.t >= 0 else 0.0
            has_pose = bool(sample.has_pose and sample.world and len(sample.world) == _LM_COUNT)
            if has_pose:
                w_row = _sanitize_row(sample.world)
                sess.window_world.append(w_row)
                sess.seg_world_rows.append(w_row)
                sess.seg_timestamps.append(t_val)
            sess.frame_counter += 1

        if len(sess.window_world) == SEQ_LEN and len(req.frames) > 0:
            probs = _run_model_probs(list(sess.window_world))
            sess.prob_buf.append(probs)
            avg_p = np.mean(list(sess.prob_buf), axis=0)
            best_i = int(np.argmax(avg_p))
            avg_conf = float(avg_p[best_i])
            new_raw = "Uncertain" if avg_conf < conf_threshold else ACTIONS[best_i]

            if new_raw == "Uncertain":
                sess.hud_label = "Uncertain"
                sess.hud_conf = avg_conf
                sess.pending_raw_label = ""
                sess.pending_count = 0
            elif sess.cur_raw_label == "":
                sess.cur_raw_label = new_raw
                sess.cur_label = format_exercise_name(new_raw)
                sess.cur_conf = avg_conf
                sess.hud_label = sess.cur_label
                sess.hud_conf = avg_conf
                sess.pending_raw_label = ""
                sess.pending_count = 0
            elif new_raw != sess.cur_raw_label:
                if new_raw == sess.pending_raw_label:
                    sess.pending_count += 1
                else:
                    sess.pending_raw_label = new_raw
                    sess.pending_count = 1
                if sess.pending_count >= 3:
                    sess.cur_raw_label = new_raw
                    sess.cur_label = format_exercise_name(new_raw)
                    sess.cur_conf = avg_conf
                    sess.hud_label = sess.cur_label
                    sess.hud_conf = avg_conf
                    keep = min(len(sess.seg_world_rows), 8)
                    sess.seg_world_rows = sess.seg_world_rows[-keep:]
                    sess.seg_timestamps = sess.seg_timestamps[-keep:]
                    sess.cur_reps = 0
                    sess.cur_hold_s = 0.0
                    sess.pending_raw_label = ""
                    sess.pending_count = 0
                else:
                    sess.hud_label = sess.cur_label
                    sess.hud_conf = sess.cur_conf
            else:
                sess.cur_conf = avg_conf
                sess.hud_label = sess.cur_label
                sess.hud_conf = avg_conf
                sess.pending_raw_label = ""
                sess.pending_count = 0

        if sess.cur_raw_label not in ("", "Uncertain") and len(sess.seg_world_rows) >= 6:
            eff_fps = _estimate_fps(sess.seg_timestamps, fallback=req.video_fps)
            df_seg = pd.DataFrame(sess.seg_world_rows, columns=_ROW_COLS)
            rep_res = count_segment_reps(df_seg, sess.cur_raw_label, fps=eff_fps)
            sess.cur_reps = int(rep_res["reps"])
            sess.cur_hold_s = float(rep_res["hold_seconds"])

        return {
            "hud_label": sess.hud_label,
            "hud_conf": round(sess.hud_conf * 100.0, 1),
            "active_raw_label": sess.cur_raw_label,
            "active_label": sess.cur_label,
            "reps": sess.cur_reps,
            "hold_seconds": sess.cur_hold_s,
            "window_ready": len(sess.window_world) == SEQ_LEN,
            "frames_seen": sess.frame_counter,
        }


if __name__ == "__main__":
    import uvicorn

    load_model()
    print("SkelGym Real-Time Web App (port 7860 exact parity) running at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
