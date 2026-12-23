"""
Standalone per-segment repetition counter for all 22 SkelGym exercises.
Operates on 3D MediaPipe world landmarks (metric coordinates).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter


def _normalize_label(label: str) -> str:
    return label.lower().replace("-", " ").replace("_", " ").strip()


def _get_xyz(df: pd.DataFrame, joint: str) -> np.ndarray:
    cols = [f"{joint}_x", f"{joint}_y", f"{joint}_z"]
    arr = np.stack([df[c].to_numpy(dtype=np.float32) if c in df.columns else np.zeros(len(df), dtype=np.float32) for c in cols], axis=1)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _mean_vis(df: pd.DataFrame, joints: Tuple[str, ...]) -> float:
    vals = []
    for j in joints:
        c = f"{j}_visibility"
        if c in df.columns and len(df) > 0:
            vals.append(float(df[c].mean()))
    return float(np.mean(vals)) if vals else 0.0


def _angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Computes 3D angle (in degrees, [0, 180]) at vertex b between vectors ba and bc."""
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba, axis=1)
    norm_bc = np.linalg.norm(bc, axis=1)
    denom = np.maximum(norm_ba * norm_bc, 1e-8)
    cos_ang = np.clip(np.sum(ba * bc, axis=1) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos_ang)).astype(np.float32)


def _median_smooth(signal: np.ndarray, fps: float, win_sec: float = 0.35) -> np.ndarray:
    if len(signal) < 3:
        return signal
    k = max(3, int(round(win_sec * fps)))
    if k % 2 == 0:
        k += 1
    k = min(k, len(signal) if len(signal) % 2 == 1 else len(signal) - 1)
    if k < 3:
        return signal
    return median_filter(signal, size=k, mode="nearest")


def _count_low_to_high_events(
    signal: np.ndarray,
    fps: float,
    min_range: float = 40.0,
    min_gap_sec: float = 0.8,
) -> List[int]:
    """Counts low -> high crossings using 5th/95th percentile hysteresis thresholds.

    Thresholds:
      low_thr  = lo + 0.35 * rng
      high_thr = lo + 0.65 * rng
    Returns frame indices (relative to segment start) where each rep completes.
    """
    if len(signal) < 3 or fps <= 0:
        return []
    lo = float(np.percentile(signal, 5))
    hi = float(np.percentile(signal, 95))
    rng = hi - lo
    if rng < min_range:
        return []

    low_thr = lo + 0.35 * rng
    high_thr = lo + 0.65 * rng
    min_gap_frames = max(1, int(round(min_gap_sec * fps)))

    events: List[int] = []
    state = "unknown"
    last_event = -min_gap_frames

    for i, val in enumerate(signal):
        if val <= low_thr:
            state = "low"
        elif val >= high_thr and state == "low":
            if (i - last_event) >= min_gap_frames:
                events.append(i)
                last_event = i
            state = "high"
    return events


def _merge_events(events_a: List[int], events_b: List[int], fps: float, merge_sec: float = 0.4) -> List[int]:
    """Merges two arms' rep timestamps, collapsing events within merge_sec into one rep."""
    all_ev = sorted(events_a + events_b)
    if not all_ev:
        return []
    merge_frames = max(1, int(round(merge_sec * fps)))
    merged = [all_ev[0]]
    for ev in all_ev[1:]:
        if (ev - merged[-1]) > merge_frames:
            merged.append(ev)
    return merged


def _pick_more_visible_triplet(
    df: pd.DataFrame,
    left_triplet: Tuple[str, str, str],
    right_triplet: Tuple[str, str, str],
) -> Tuple[str, str, str]:
    lv = _mean_vis(df, left_triplet)
    rv = _mean_vis(df, right_triplet)
    return left_triplet if lv >= rv else right_triplet


def count_segment_reps(
    df_world_seg: pd.DataFrame,
    exercise_label: str,
    fps: float,
) -> Dict[str, object]:
    """Counts reps (or hold seconds for plank) for one contiguous exercise segment.

    Returns dict:
        {"reps": int, "hold_seconds": float, "event_frames": List[int], "signal_name": str}
    """
    if df_world_seg.empty or fps <= 0:
        return {"reps": 0, "hold_seconds": 0.0, "event_frames": [], "signal_name": "none"}

    norm = _normalize_label(exercise_label)
    if norm in ("uncertain", "unknown", ""):
        return {"reps": 0, "hold_seconds": 0.0, "event_frames": [], "signal_name": "none"}

    # Plank: hold timer in seconds, no reps
    if norm == "plank":
        return {
            "reps": 0,
            "hold_seconds": round(len(df_world_seg) / fps, 1),
            "event_frames": [],
            "signal_name": "hold_timer",
        }

    # Curls: count both arms independently, merge events within 0.4 s
    if norm in ("barbell biceps curl", "hammer curl"):
        l_ang = _median_smooth(
            _angle_3d(_get_xyz(df_world_seg, "LEFT_SHOULDER"), _get_xyz(df_world_seg, "LEFT_ELBOW"), _get_xyz(df_world_seg, "LEFT_WRIST")),
            fps,
        )
        r_ang = _median_smooth(
            _angle_3d(_get_xyz(df_world_seg, "RIGHT_SHOULDER"), _get_xyz(df_world_seg, "RIGHT_ELBOW"), _get_xyz(df_world_seg, "RIGHT_WRIST")),
            fps,
        )
        # Curl completes on flexion (high -> low), so invert signal to reuse low->high counter
        ev_l = _count_low_to_high_events(-l_ang, fps, min_range=40.0, min_gap_sec=0.8)
        ev_r = _count_low_to_high_events(-r_ang, fps, min_range=40.0, min_gap_sec=0.8)
        merged = _merge_events(ev_l, ev_r, fps, merge_sec=0.4)
        return {"reps": len(merged), "hold_seconds": 0.0, "event_frames": merged, "signal_name": "both_elbows"}

    # Elbow-driven moves (more visible side)
    # Presses/push-up/dips/pushdown complete on extension (low -> high).
    # Pulls (lat pulldown, pull up, t bar row) complete on flexion/pull peak (high -> low).
    if norm in (
        "bench press", "incline bench press", "decline bench press", "shoulder press",
        "push up", "tricep dips", "tricep pushdown", "lat pulldown", "pull up", "t bar row",
    ):
        triplet = _pick_more_visible_triplet(
            df_world_seg,
            ("LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"),
            ("RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST"),
        )
        sig = _median_smooth(_angle_3d(_get_xyz(df_world_seg, triplet[0]), _get_xyz(df_world_seg, triplet[1]), _get_xyz(df_world_seg, triplet[2])), fps)
        if norm in ("lat pulldown", "pull up", "t bar row"):
            sig = -sig
        events = _count_low_to_high_events(sig, fps, min_range=40.0, min_gap_sec=0.8)
        return {"reps": len(events), "hold_seconds": 0.0, "event_frames": events, "signal_name": "elbow_angle"}

    # Knee-driven moves (more visible side)
    if norm in ("squat", "leg extension"):
        triplet = _pick_more_visible_triplet(
            df_world_seg,
            ("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"),
            ("RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"),
        )
        sig = _median_smooth(_angle_3d(_get_xyz(df_world_seg, triplet[0]), _get_xyz(df_world_seg, triplet[1]), _get_xyz(df_world_seg, triplet[2])), fps)
        events = _count_low_to_high_events(sig, fps, min_range=40.0, min_gap_sec=0.8)
        return {"reps": len(events), "hold_seconds": 0.0, "event_frames": events, "signal_name": "knee_angle"}

    # Hip-driven moves (more visible side)
    # Leg raises finish at top (hip flexion: high -> low).
    if norm in ("deadlift", "romanian deadlift", "hip thrust", "leg raises"):
        triplet = _pick_more_visible_triplet(
            df_world_seg,
            ("LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"),
            ("RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE"),
        )
        sig = _median_smooth(_angle_3d(_get_xyz(df_world_seg, triplet[0]), _get_xyz(df_world_seg, triplet[1]), _get_xyz(df_world_seg, triplet[2])), fps)
        if norm == "leg raises":
            sig = -sig
        events = _count_low_to_high_events(sig, fps, min_range=40.0, min_gap_sec=0.8)
        return {"reps": len(events), "hold_seconds": 0.0, "event_frames": events, "signal_name": "hip_angle"}

    # Shoulder angle: lateral raise (hip-shoulder-elbow, more visible side)
    if norm == "lateral raise":
        triplet = _pick_more_visible_triplet(
            df_world_seg,
            ("LEFT_HIP", "LEFT_SHOULDER", "LEFT_ELBOW"),
            ("RIGHT_HIP", "RIGHT_SHOULDER", "RIGHT_ELBOW"),
        )
        sig = _median_smooth(_angle_3d(_get_xyz(df_world_seg, triplet[0]), _get_xyz(df_world_seg, triplet[1]), _get_xyz(df_world_seg, triplet[2])), fps)
        events = _count_low_to_high_events(sig, fps, min_range=40.0, min_gap_sec=0.8)
        return {"reps": len(events), "hold_seconds": 0.0, "event_frames": events, "signal_name": "shoulder_angle"}

    # Chest fly machine: wrist distance / shoulder width (inverted so squeeze counts)
    if norm == "chest fly machine":
        lw = _get_xyz(df_world_seg, "LEFT_WRIST")
        rw = _get_xyz(df_world_seg, "RIGHT_WRIST")
        ls = _get_xyz(df_world_seg, "LEFT_SHOULDER")
        rs = _get_xyz(df_world_seg, "RIGHT_SHOULDER")
        sw = np.maximum(np.linalg.norm(ls - rs, axis=1), 1e-4)
        ratio = _median_smooth(np.linalg.norm(lw - rw, axis=1) / sw, fps)
        events = _count_low_to_high_events(-ratio, fps, min_range=0.4, min_gap_sec=0.8)
        return {"reps": len(events), "hold_seconds": 0.0, "event_frames": events, "signal_name": "wrist_dist_ratio"}

    # Russian twist: side-to-side wrist movement relative to shoulder midpoint
    if norm == "russian twist":
        lw = _get_xyz(df_world_seg, "LEFT_WRIST")
        rw = _get_xyz(df_world_seg, "RIGHT_WRIST")
        ls = _get_xyz(df_world_seg, "LEFT_SHOULDER")
        rs = _get_xyz(df_world_seg, "RIGHT_SHOULDER")
        wrist_mid_x = ((lw[:, 0] + rw[:, 0]) * 0.5) - ((ls[:, 0] + rs[:, 0]) * 0.5)
        sig = _median_smooth(wrist_mid_x, fps)
        sw = max(float(np.median(np.linalg.norm(ls - rs, axis=1))), 1e-4)
        events = _count_low_to_high_events(sig / sw, fps, min_range=0.35, min_gap_sec=0.8)
        return {"reps": len(events), "hold_seconds": 0.0, "event_frames": events, "signal_name": "wrist_lateral_shift"}

    return {"reps": 0, "hold_seconds": 0.0, "event_frames": [], "signal_name": "unsupported"}
