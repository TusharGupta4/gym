#!/usr/bin/env python3
"""
SkelGym + PoseFit Video Exercise Analyzer — Gradio Web UI
Upload any workout video to:
  1. Automatically identify which of the 22 gym exercises is being performed throughout the video
     (with exercise-switch detection & timeline breakdown).
  2. Count repetitions and show form feedback (integrated from PoseFit's rep_counter.py).
  3. Watch the annotated output video with live Exercise / Reps / Stage overlay.
"""

import csv
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rep_engine import count_segment_reps
from src.constants import ACTIONS, NUM_CLASSES, POSE_CONNECTIONS_33, RAW_POINTS_33
from src.data.extractor import extract_both_landmarks_from_video
from src.data.features import extract_features_by_method
from src.models.transformer import TransformerModel

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "best_aug_skelgym.pt"
FEATURE_METHOD = "mix_v2"
SEQ_LEN = 32
DEFAULT_STRIDE = 8  # Smaller stride = sharper exercise-switch timing
SMOOTH_WINDOW = 9   # Centered probability averaging window (stride 8)
DEFAULT_CONF_THRESHOLD = 0.50
MIN_SEGMENT_SEC = 3.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_MODEL = None
_FEAT_DIM = None


def load_model() -> Tuple[TransformerModel, int]:
    """Lazily loads the pre-trained SkelGym-Aug dual-branch TransformerModel checkpoint."""
    global _MODEL, _FEAT_DIM
    if _MODEL is not None:
        return _MODEL, _FEAT_DIM

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {CHECKPOINT_PATH}. "
            "Please download it from Hugging Face (Cuong2004/gym-exercise-classification)."
        )

    ckpt = torch.load(str(CHECKPOINT_PATH), map_location=DEVICE, weights_only=False)
    sd = ckpt["model_state_dict"]

    if "proj_coord.weight" in sd:
        d_coord = int(sd["proj_coord.weight"].shape[1])
        d_angle = int(sd["proj_angle.weight"].shape[1])
        feat_dim = d_coord + d_angle
        d_model = int(sd["proj_coord.weight"].shape[0]) * 2
        variant = "dual_branch"
    else:
        feat_dim = int(sd["in_norm.weight"].shape[0])
        d_model = int(sd["input_proj.weight"].shape[0])
        variant = "standard"

    dim_ff = int(sd["transformer_encoder.layers.0.linear1.weight"].shape[0])
    n_layers = max(int(k.split(".")[2]) for k in sd if k.startswith("transformer_encoder.layers.")) + 1

    model = TransformerModel(
        feat_dim=feat_dim,
        num_classes=NUM_CLASSES,
        d_model=d_model,
        nhead=8,
        num_layers=n_layers,
        dim_feedforward=dim_ff,
        dropout=0.2,
        pos_type="learnable",
        variant=variant,
    ).to(DEVICE)
    model.load_state_dict(sd, strict=True)
    model.eval()

    _MODEL = model
    _FEAT_DIM = feat_dim
    return model, feat_dim


def make_sliding_windows(
    features: np.ndarray, seq_len: int = SEQ_LEN, stride: int = DEFAULT_STRIDE
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Returns windows (W, seq_len, D) and (start_frame, end_frame) spans."""
    n_frames, feat_dim = features.shape
    if n_frames == 0:
        return np.zeros((0, seq_len, feat_dim), dtype=np.float32), []

    if n_frames < seq_len:
        pad = np.repeat(features[-1:], seq_len - n_frames, axis=0)
        padded = np.concatenate([features, pad], axis=0)
        return padded[np.newaxis, :, :].astype(np.float32), [(0, n_frames - 1)]

    windows = []
    spans = []
    for start in range(0, n_frames - seq_len + 1, stride):
        windows.append(features[start : start + seq_len])
        spans.append((start, start + seq_len - 1))
    if (n_frames - seq_len) % stride != 0:
        windows.append(features[-seq_len:])
        spans.append((n_frames - seq_len, n_frames - 1))
    return np.stack(windows, axis=0).astype(np.float32), spans


def format_exercise_name(raw_name: str) -> str:
    return raw_name.replace("_", " ").strip().title()


def format_ts(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    return f"{s // 60:02d}:{s % 60:02d}"


def df_row_to_landmarks_px(row: pd.Series, width: int, height: int) -> List[List[int]]:
    """Converts one DataFrame landmark row to PoseFit's [[idx, x_px, y_px], ...] format."""
    landmarks = []
    for idx, pt in enumerate(RAW_POINTS_33):
        x = float(row.get(f"{pt}_x", 0.0))
        y = float(row.get(f"{pt}_y", 0.0))
        if math.isnan(x) or math.isnan(y):
            x, y = 0.0, 0.0
        landmarks.append([idx, int(x * width), int(y * height)])
    return landmarks


def smooth_probabilities_centered(
    probs: np.ndarray,
    k: int = SMOOTH_WINDOW,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
) -> Tuple[List[str], List[float]]:
    """Averages window probabilities with a centered window of k, then takes argmax.

    If max prob < conf_threshold, label is "Uncertain" with that same max probability.
    """
    n = len(probs)
    half = k // 2
    labels: List[str] = []
    confs: List[float] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        avg_p = probs[lo:hi].mean(axis=0)
        best_idx = int(np.argmax(avg_p))
        best_prob = float(avg_p[best_idx])
        if best_prob < conf_threshold:
            labels.append("Uncertain")
        else:
            labels.append(ACTIONS[best_idx])
        confs.append(best_prob)
    return labels, confs


def merge_short_segments(
    frame_labels: List[str],
    fps: float,
    min_sec: float = MIN_SEGMENT_SEC,
) -> List[str]:
    """Merges contiguous label segments shorter than min_sec into a neighbor."""
    n = len(frame_labels)
    if n == 0 or fps <= 0:
        return frame_labels
    min_frames = int(round(min_sec * fps))
    if min_frames <= 1:
        return frame_labels

    # Build list of [label, start, end)
    segs: List[List] = []
    start = 0
    for i in range(1, n):
        if frame_labels[i] != frame_labels[start]:
            segs.append([frame_labels[start], start, i])
            start = i
    segs.append([frame_labels[start], start, n])

    changed = True
    while changed and len(segs) > 1:
        changed = False
        for idx, (lbl, s, e) in enumerate(segs):
            if (e - s) < min_frames:
                # Merge into the longer neighbor (preferring next if first, prev if last)
                if idx == 0:
                    segs[1][1] = s
                elif idx == len(segs) - 1:
                    segs[idx - 1][2] = e
                else:
                    prev_len = segs[idx - 1][2] - segs[idx - 1][1]
                    next_len = segs[idx + 1][2] - segs[idx + 1][1]
                    if prev_len >= next_len:
                        segs[idx - 1][2] = e
                    else:
                        segs[idx + 1][1] = s
                segs.pop(idx)
                # Coalesce adjacent identical labels
                merged: List[List] = []
                for seg in segs:
                    if merged and merged[-1][0] == seg[0]:
                        merged[-1][2] = seg[2]
                    else:
                        merged.append(seg)
                segs = merged
                changed = True
                break

    out = list(frame_labels)
    for lbl, s, e in segs:
        for i in range(s, e):
            out[i] = lbl
    return out


def build_frame_predictions(
    n_frames: int,
    spans: List[Tuple[int, int]],
    smoothed_labels: List[str],
    window_confs: List[float],
) -> Tuple[List[str], List[float]]:
    """Maps per-window smoothed labels and confidences to every video frame."""
    frame_labels: List[Optional[str]] = [None] * n_frames
    frame_confs: List[float] = [0.0] * n_frames

    for (start, end), label, conf in zip(spans, smoothed_labels, window_confs):
        mid = (start + end) // 2
        if frame_labels[mid] is None:
            frame_labels[mid] = label
            frame_confs[mid] = conf

    # Nearest forward/backward fill across frames
    last_label = smoothed_labels[0] if smoothed_labels else "unknown"
    last_conf = window_confs[0] if window_confs else 0.0
    for i in range(n_frames):
        if frame_labels[i] is None:
            frame_labels[i] = last_label
            frame_confs[i] = last_conf
        else:
            last_label = frame_labels[i]
            last_conf = frame_confs[i]

    return [lbl or "unknown" for lbl in frame_labels], frame_confs


def render_annotated_video(
    input_path: str,
    df_img: pd.DataFrame,
    df_world: pd.DataFrame,
    frame_labels: List[str],
    frame_confs: List[float],
) -> Tuple[str, List[List], int, List[str]]:
    """Counts reps per segment with rep_engine.py, then renders the annotated video."""
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    # 1. Build contiguous segments and run rep_engine per segment
    n_frames = len(df_img)
    segs: List[Tuple[str, int, int]] = []
    if n_frames > 0:
        s = 0
        for i in range(1, n_frames):
            if frame_labels[i] != frame_labels[s]:
                segs.append((frame_labels[s], s, i))
                s = i
        segs.append((frame_labels[s], s, n_frames))

    frame_reps = [0] * n_frames
    frame_hold = [0.0] * n_frames
    timeline_segments: List[List] = []
    total_reps_all = 0
    seen_feedback: List[str] = []

    for lbl, s, e in segs:
        res = count_segment_reps(df_world.iloc[s:e], lbl, fps=fps)
        seg_reps = int(res["reps"])
        hold_s = float(res["hold_seconds"])
        ev_frames = list(res["event_frames"])
        avg_conf = (sum(frame_confs[s:e]) / max(1, e - s)) * 100.0

        # Running rep count per frame inside this segment
        if hold_s > 0.0:
            for i in range(s, e):
                frame_hold[i] = (i - s + 1) / fps
            rep_display = f"{hold_s:.1f}s hold"
            seen_feedback.append(f"{format_exercise_name(lbl)}: held {hold_s:.1f} s")
        else:
            ev_set = {s + ev for ev in ev_frames}
            running = 0
            for i in range(s, e):
                if i in ev_set:
                    running += 1
                frame_reps[i] = running
            rep_display = str(seg_reps)
            total_reps_all += seg_reps

        timeline_segments.append([
            format_ts(s / fps),
            format_ts(e / fps),
            format_exercise_name(lbl),
            rep_display,
            f"{avg_conf:.1f}%",
        ])

    # 2. Write temporary MP4 with OpenCV, then encode universal H.264 MP4 (works in browser, phone & WhatsApp)
    raw_file = tempfile.NamedTemporaryFile(suffix="_raw.mp4", delete=False)
    raw_path = raw_file.name
    raw_file.close()
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frame_idx = 0
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx < n_frames:
            label = frame_labels[frame_idx]
            conf = frame_confs[frame_idx]
            lm_px = df_row_to_landmarks_px(df_img.iloc[frame_idx], width, height)

            # Draw MediaPipe skeleton overlay
            for a_idx, b_idx in POSE_CONNECTIONS_33:
                if a_idx < len(lm_px) and b_idx < len(lm_px):
                    ax, ay = lm_px[a_idx][1], lm_px[a_idx][2]
                    bx, by = lm_px[b_idx][1], lm_px[b_idx][2]
                    if (ax > 0 or ay > 0) and (bx > 0 or by > 0):
                        cv2.line(frame, (ax, ay), (bx, by), (80, 230, 140), 2, cv2.LINE_AA)
            for idx_pt, px, py in lm_px:
                if px > 0 or py > 0:
                    cv2.circle(frame, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (px, py), 2, (0, 180, 255), -1, cv2.LINE_AA)

            # Draw translucent top overlay bar
            bar_h = min(92, max(64, int(height * 0.14)))
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, bar_h), (20, 24, 33), -1)
            cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

            font_scale = max(0.55, min(1.0, width / 900.0))
            ex_text = f"{format_exercise_name(label)}  ({conf * 100:.0f}%)"
            cv2.putText(
                frame, ex_text, (16, int(bar_h * 0.44)),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (80, 230, 140), 2, cv2.LINE_AA
            )
            if frame_hold[frame_idx] > 0.0:
                stats_text = f"Hold: {frame_hold[frame_idx]:.1f} s"
            else:
                stats_text = f"Segment Reps: {frame_reps[frame_idx]}"
            cv2.putText(
                frame, stats_text, (16, int(bar_h * 0.82)),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.72, (235, 238, 245), 1, cv2.LINE_AA
            )

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    out_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = out_file.name
    out_file.close()
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe, "-y",
            "-i", raw_path,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-preset", "ultrafast",
            "-crf", "23",
            out_path,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.remove(raw_path)
    except Exception:
        if os.path.exists(out_path):
            os.remove(out_path)
        out_path = raw_path

    return out_path, timeline_segments, total_reps_all, seen_feedback


def load_categorized_exercises() -> Dict[str, List[str]]:
    """Load all exercises from exercises_catalog.csv grouped by category."""
    catalog_path = PROJECT_ROOT / "exercises_catalog.csv"
    categories: Dict[str, List[str]] = {}
    if not catalog_path.exists():
        return {"Supported (22)": [format_exercise_name(e) for e in ACTIONS]}

    source_labels = {
        "gym_day_exercises": "Gym Day Exercises",
        "special_plan_template_exercises": "Special Plan Template",
        "pt_day_template_exercises": "PT Day Template",
        "signage_workout_exercises": "Signage Workout",
    }
    with catalog_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("name") or "").strip()
            if not name:
                continue
            cat = (row.get("category") or "").strip()
            if not cat:
                src = (row.get("source_table") or "").strip()
                cat = source_labels.get(src, src.replace("_", " ").title() or "Other")
            categories.setdefault(cat, [])
            if name not in categories[cat]:
                categories[cat].append(name)
    return categories


def predict_video(
    video_path: str,
    model_quality: str,
    conf_threshold_pct: float,
    selected_exercise: str = "",
):
    if not video_path:
        yield None, "Please upload a video first.", {}, [], "No video provided."
        return

    complexity = 2 if "Heavy" in model_quality else (0 if "Lite" in model_quality else 1)
    conf_threshold = float(conf_threshold_pct) / 100.0
    model, feat_dim = load_model()

    # Fast initial pass: read only the first SEQ_LEN frames for immediate identification
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    # 1. Extract landmarks from the video
    yield None, "### Identifying exercise from video start...", {}, [], "Extracting initial pose landmarks..."

    # 1. Extract BOTH image and world landmarks in a single MediaPipe pass
    df_img, df_world = extract_both_landmarks_from_video(video_path, model_complexity=complexity)
    total_frames = len(df_img)
    if total_frames == 0:
        yield None, "Could not read any frames from the video.", {}, [], "0 frames read."
        return

    cap_tmp = cv2.VideoCapture(video_path)
    fps = cap_tmp.get(cv2.CAP_PROP_FPS) or 30.0
    cap_tmp.release()

    vis_cols = [c for c in df_img.columns if c.endswith("_visibility")]
    detected_frames = int((df_img[vis_cols].mean(axis=1) > 0.05).sum()) if vis_cols else total_frames
    detect_pct = (detected_frames / total_frames) * 100.0 if total_frames > 0 else 0.0

    # 2. Extract 63-d mix_v2 features from world landmarks and apply training normalization
    features = extract_features_by_method(df_world, method=FEATURE_METHOD)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    norm_path = PROJECT_ROOT / "artifacts" / "reference" / "seed42" / "normalization_mix_v2.npz"
    stats = np.load(norm_path)
    features = ((features - stats["mean"]) / stats["std"]).astype(np.float32)
    if features.shape[1] != feat_dim:
        yield (
            None,
            f"Feature mismatch: got {features.shape[1]}, expected {feat_dim}.",
            {},
            [],
            "Error during feature extraction.",
        )
        return

    # 3. Sliding-window inference with confidence threshold gating
    windows, spans = make_sliding_windows(features, seq_len=SEQ_LEN, stride=DEFAULT_STRIDE)
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(windows).to(DEVICE)), dim=-1).cpu().numpy()

    # Immediate yield of identification before heavy video rendering
    mean_probs_early = probs.mean(axis=0)
    top_indices_early = np.argsort(mean_probs_early)[::-1]
    top_idx_early = int(top_indices_early[0])
    top_label_early = format_exercise_name(ACTIONS[top_idx_early])
    top_conf_early = float(mean_probs_early[top_idx_early]) * 100.0
    top5_early = {format_exercise_name(ACTIONS[int(i)]): float(mean_probs_early[int(i)]) for i in top_indices_early[:5]}
    yield (
        None,
        f"### Identified Exercise: **{top_label_early}** ({top_conf_early:.1f}%)\n*Counting reps & rendering annotated video...*",
        top5_early,
        [],
        "Rendering annotated video...",
    )

    # Centered probability average (window=9) -> argmax -> Uncertain if < threshold -> merge < 3 s
    win_labels, win_confs = smooth_probabilities_centered(
        probs, k=SMOOTH_WINDOW, conf_threshold=conf_threshold
    )
    frame_labels, frame_confs = build_frame_predictions(total_frames, spans, win_labels, win_confs)
    frame_labels = merge_short_segments(frame_labels, fps=fps, min_sec=MIN_SEGMENT_SEC)

    # 4. Count reps per segment with rep_engine.py & render annotated video
    out_video, timeline_rows, total_reps, feedback_tips = render_annotated_video(
        video_path, df_img, df_world, frame_labels, frame_confs
    )

    # Overall Top-5 consensus
    mean_probs = probs.mean(axis=0)
    top_indices = np.argsort(mean_probs)[::-1]
    top_idx = int(top_indices[0])
    top_label = format_exercise_name(ACTIONS[top_idx])
    top_conf = float(mean_probs[top_idx]) * 100.0
    top5 = {format_exercise_name(ACTIONS[int(i)]): float(mean_probs[int(i)]) for i in top_indices[:5]}

    unique_exercises = len({r[2] for r in timeline_rows if r[2] != "Uncertain"})
    headline = (
        f"### Primary Exercise: **{top_label}** ({top_conf:.1f}%)\n"
        f"**Total Reps Counted:** `{total_reps}`  |  **Exercises Detected in Video:** `{unique_exercises}`"
    )
    fb_md = "\n".join(f"- {tip}" for tip in feedback_tips) if feedback_tips else "- None"
    selected_line = f"- **Selected Exercise:** `{selected_exercise}`\n" if selected_exercise else ""
    details = (
        f"{selected_line}"
        f"- **Model:** `SkelGym-Aug Dual-Branch Transformer (mix_v2, 82.1% val acc)`\n"
        f"- **Confidence Threshold:** `{int(conf_threshold_pct)}%`\n"
        f"- **Frames Analyzed:** `{total_frames}` (`{detected_frames}` with pose, `{detect_pct:.1f}%`)\n"
        f"- **Sliding Windows:** `{len(windows)}` (`{SEQ_LEN}` frames/window, stride `{DEFAULT_STRIDE}`)\n"
        f"- **Device:** `{DEVICE}`\n"
        f"**Form Feedback Seen:**\n{fb_md}"
    )
    yield out_video, headline, top5, timeline_rows, details


def stream_video(video_path: str, model_quality: str, conf_threshold_pct: float):
    """Streams frames at 1x real-time video speed while analyzing pose, exercise & reps live."""
    if not video_path:
        yield None, "Please upload a video first."
        return

    import time
    import mediapipe as mp
    from collections import deque
    from src.data.extractor import _ensure_task_model

    complexity = 2 if "Heavy" in model_quality else (0 if "Lite" in model_quality else 1)
    conf_threshold = float(conf_threshold_pct) / 100.0
    model, _ = load_model()
    norm_path = PROJECT_ROOT / "artifacts" / "reference" / "seed42" / "normalization_mix_v2.npz"
    stats = np.load(norm_path)
    mean_v, std_v = stats["mean"], stats["std"]

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    disp_w = min(640, width)
    disp_h = max(1, int(round(height * (disp_w / width))))

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    task_path = _ensure_task_model(model_complexity=complexity)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=task_path),
        output_segmentation_masks=False,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=mp_vision.RunningMode.VIDEO,
    )
    detector = mp_vision.PoseLandmarker.create_from_options(options)

    world_buf: deque = deque(maxlen=SEQ_LEN)
    seg_world_rows: List[List[float]] = []
    prob_buf: deque = deque(maxlen=5)
    cur_label = "Detecting..."
    cur_raw_label = ""
    pending_raw_label = ""
    pending_count = 0
    cur_conf = 0.0
    cur_reps = 0
    cur_hold_s = 0.0
    seg_start_t = time.perf_counter()
    cur_frame_idx = 0
    proc_count = 0
    last_ts_ms = -1

    col_names = []
    for pt in RAW_POINTS_33:
        col_names.extend([f"{pt}_x", f"{pt}_y", f"{pt}_z", f"{pt}_visibility"])

    t0 = time.perf_counter()
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            cur_frame_idx += 1
            proc_count += 1

            if width > disp_w:
                frame = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(cur_frame_idx * 1000.0 / fps)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms
            res = detector.detect_for_video(mp_img, ts_ms)

            lm_px = []
            if res.pose_landmarks and len(res.pose_landmarks) > 0:
                for idx_pt, lm in enumerate(res.pose_landmarks[0]):
                    lm_px.append((idx_pt, int(lm.x * disp_w), int(lm.y * disp_h)))

            if res.pose_world_landmarks and len(res.pose_world_landmarks) > 0:
                row = []
                for lm in res.pose_world_landmarks[0]:
                    vis = 1.0 if lm.visibility is None else float(lm.visibility)
                    row.extend([float(lm.x), float(lm.y), float(lm.z), vis])
                world_buf.append(row)
                seg_world_rows.append(row)

            if len(world_buf) == SEQ_LEN and proc_count % 2 == 0:
                df_w = pd.DataFrame(list(world_buf), columns=col_names)
                feats = extract_features_by_method(df_w, method=FEATURE_METHOD)
                feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
                feats = ((feats - mean_v) / std_v).astype(np.float32)
                with torch.no_grad():
                    x = torch.from_numpy(feats[np.newaxis, :, :]).to(DEVICE)
                    p = torch.softmax(model(x), dim=-1).cpu().numpy()[0]
                prob_buf.append(p)
                avg_p = np.mean(list(prob_buf), axis=0)
                best_i = int(np.argmax(avg_p))
                cur_conf = float(avg_p[best_i])
                new_raw = "Uncertain" if cur_conf < conf_threshold else ACTIONS[best_i]
                if new_raw != cur_raw_label:
                    prev_raw = cur_raw_label
                    cur_raw_label = new_raw
                    cur_label = "Uncertain" if new_raw == "Uncertain" else format_exercise_name(new_raw)
                    # Keep full buffer on first detection so rep #1 isn't lost
                    if prev_raw not in ("", "Uncertain"):
                        seg_world_rows = seg_world_rows[-min(len(seg_world_rows), 8):]
                        seg_start_t = time.perf_counter()
                    cur_reps = 0
                    cur_hold_s = 0.0

                if cur_raw_label not in ("", "Uncertain") and len(seg_world_rows) >= 6:
                    elapsed_seg = max(0.2, time.perf_counter() - seg_start_t)
                    eff_fps = len(seg_world_rows) / elapsed_seg
                    df_seg = pd.DataFrame(seg_world_rows, columns=col_names)
                    rep_res = count_segment_reps(df_seg, cur_raw_label, fps=eff_fps)
                    cur_reps = int(rep_res["reps"])
                    cur_hold_s = float(rep_res["hold_seconds"])

            for a_idx, b_idx in POSE_CONNECTIONS_33:
                if a_idx < len(lm_px) and b_idx < len(lm_px):
                    _, ax, ay = lm_px[a_idx]
                    _, bx, by = lm_px[b_idx]
                    if (ax > 0 or ay > 0) and (bx > 0 or by > 0):
                        cv2.line(frame, (ax, ay), (bx, by), (80, 230, 140), 2, cv2.LINE_AA)
            for _, px, py in lm_px:
                if px > 0 or py > 0:
                    cv2.circle(frame, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (px, py), 2, (0, 180, 255), -1, cv2.LINE_AA)

            rep_txt = f"Hold: {cur_hold_s:.1f}s" if cur_hold_s > 0.0 else f"Reps: {cur_reps}"
            bar_h = min(68, max(52, int(disp_h * 0.16)))
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (disp_w, bar_h), (20, 24, 33), -1)
            cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
            cv2.putText(
                frame,
                f"{cur_label}  ({cur_conf * 100:.0f}%)",
                (12, int(bar_h * 0.44)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 230, 140), 2, cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                rep_txt,
                (12, int(bar_h * 0.84)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 238, 245), 1, cv2.LINE_AA,
            )

            status = f"### Live (1x): **{cur_label}** ({cur_conf * 100:.1f}%) | **{rep_txt}** — `{cur_frame_idx / fps:.1f}s`"
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), status
    finally:
        detector.close()
        cap.release()


def stream_webcam(model_quality: str, conf_threshold_pct: float, max_seconds: float = 300.0):
    """Streams live webcam (index 0) with real-time skeleton, exercise & rep count."""
    import time
    import mediapipe as mp
    from collections import deque
    from src.data.extractor import _ensure_task_model

    complexity = 2 if "Heavy" in model_quality else (0 if "Lite" in model_quality else 1)
    conf_threshold = float(conf_threshold_pct) / 100.0
    model, _ = load_model()
    norm_path = PROJECT_ROOT / "artifacts" / "reference" / "seed42" / "normalization_mix_v2.npz"
    stats = np.load(norm_path)
    mean_v, std_v = stats["mean"], stats["std"]

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        yield None, "### Could not open webcam (index 0). Make sure no other app is using it."
        return

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    task_path = _ensure_task_model(model_complexity=complexity)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=task_path),
        output_segmentation_masks=False,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=mp_vision.RunningMode.VIDEO,
    )
    detector = mp_vision.PoseLandmarker.create_from_options(options)

    world_buf: deque = deque(maxlen=SEQ_LEN)
    seg_world_rows: List[List[float]] = []
    prob_buf: deque = deque(maxlen=5)
    cur_label = "Detecting..."
    cur_raw_label = ""
    pending_raw_label = ""
    pending_count = 0
    cur_conf = 0.0
    cur_reps = 0
    cur_hold_s = 0.0
    seg_start_t = time.perf_counter()
    t0 = time.perf_counter()
    proc_count = 0
    last_ts_ms = -1

    col_names = []
    for pt in RAW_POINTS_33:
        col_names.extend([f"{pt}_x", f"{pt}_y", f"{pt}_z", f"{pt}_visibility"])

    try:
        while cap.isOpened() and (time.perf_counter() - t0) < max_seconds:
            ok, frame = cap.read()
            if not ok:
                break
            proc_count += 1
            h, w = frame.shape[:2]
            disp_w = min(640, w)
            disp_h = max(1, int(round(h * (disp_w / w))))
            if w > disp_w:
                frame = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

            # Mirror for natural selfie webcam feel
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int((time.perf_counter() - t0) * 1000.0)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms
            res = detector.detect_for_video(mp_img, ts_ms)

            lm_px = []
            if res.pose_landmarks and len(res.pose_landmarks) > 0:
                for idx_pt, lm in enumerate(res.pose_landmarks[0]):
                    lm_px.append((idx_pt, int(lm.x * disp_w), int(lm.y * disp_h)))

            if res.pose_world_landmarks and len(res.pose_world_landmarks) > 0:
                row = []
                for lm in res.pose_world_landmarks[0]:
                    vis = 1.0 if lm.visibility is None else float(lm.visibility)
                    row.extend([float(lm.x), float(lm.y), float(lm.z), vis])
                world_buf.append(row)
                seg_world_rows.append(row)

            if len(world_buf) == SEQ_LEN and proc_count % 2 == 0:
                df_w = pd.DataFrame(list(world_buf), columns=col_names)
                feats = extract_features_by_method(df_w, method=FEATURE_METHOD)
                feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
                feats = ((feats - mean_v) / std_v).astype(np.float32)
                with torch.no_grad():
                    x = torch.from_numpy(feats[np.newaxis, :, :]).to(DEVICE)
                    p = torch.softmax(model(x), dim=-1).cpu().numpy()[0]
                prob_buf.append(p)
                avg_p = np.mean(list(prob_buf), axis=0)
                best_i = int(np.argmax(avg_p))
                cur_conf = float(avg_p[best_i])
                new_raw = "Uncertain" if cur_conf < conf_threshold else ACTIONS[best_i]
                if new_raw == "Uncertain":
                    # Do NOT wipe out current reps/buffer on brief uncertain dips
                    pending_raw_label = ""
                    pending_count = 0
                elif cur_raw_label == "":
                    # First confident detection: keep full buffer so rep #1 isn't lost
                    cur_raw_label = new_raw
                    cur_label = format_exercise_name(new_raw)
                    pending_raw_label = ""
                    pending_count = 0
                elif new_raw != cur_raw_label:
                    # Require 3 consecutive updates before switching exercise & resetting reps
                    if new_raw == pending_raw_label:
                        pending_count += 1
                    else:
                        pending_raw_label = new_raw
                        pending_count = 1
                    if pending_count >= 3:
                        cur_raw_label = new_raw
                        cur_label = format_exercise_name(new_raw)
                        seg_world_rows = seg_world_rows[-min(len(seg_world_rows), 8):]
                        seg_start_t = time.perf_counter()
                        cur_reps = 0
                        cur_hold_s = 0.0
                        pending_raw_label = ""
                        pending_count = 0
                else:
                    pending_raw_label = ""
                    pending_count = 0

                if cur_raw_label not in ("", "Uncertain") and len(seg_world_rows) >= 6:
                    elapsed_seg = max(0.2, time.perf_counter() - seg_start_t)
                    eff_fps = len(seg_world_rows) / elapsed_seg
                    df_seg = pd.DataFrame(seg_world_rows, columns=col_names)
                    rep_res = count_segment_reps(df_seg, cur_raw_label, fps=eff_fps)
                    cur_reps = int(rep_res["reps"])
                    cur_hold_s = float(rep_res["hold_seconds"])

            for a_idx, b_idx in POSE_CONNECTIONS_33:
                if a_idx < len(lm_px) and b_idx < len(lm_px):
                    _, ax, ay = lm_px[a_idx]
                    _, bx, by = lm_px[b_idx]
                    if (ax > 0 or ay > 0) and (bx > 0 or by > 0):
                        cv2.line(frame, (ax, ay), (bx, by), (80, 230, 140), 2, cv2.LINE_AA)
            for _, px, py in lm_px:
                if px > 0 or py > 0:
                    cv2.circle(frame, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (px, py), 2, (0, 180, 255), -1, cv2.LINE_AA)

            rep_txt = f"Hold: {cur_hold_s:.1f}s" if cur_hold_s > 0.0 else f"Reps: {cur_reps}"
            bar_h = min(68, max(52, int(disp_h * 0.16)))
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (disp_w, bar_h), (20, 24, 33), -1)
            cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
            cv2.putText(frame, f"{cur_label}  ({cur_conf * 100:.0f}%)", (12, int(bar_h * 0.44)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 230, 140), 2, cv2.LINE_AA)
            cv2.putText(frame, rep_txt, (12, int(bar_h * 0.84)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 238, 245), 1, cv2.LINE_AA)

            status = f"### Webcam Live: **{cur_label}** ({cur_conf * 100:.1f}%) | **{rep_txt}**"
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), status
    finally:
        detector.close()
        cap.release()


def run_combined(
    video_path: str,
    model_quality: str,
    conf_threshold_pct: float,
    selected_exercise: str = "",
):
    """Single-pass Run button: streams live preview first, then outputs full report + H.264 MP4."""
    if not video_path:
        yield None, None, "Please upload a video first.", [], "No video provided."
        return

    import time
    import mediapipe as mp
    from collections import deque
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from src.data.extractor import _ensure_task_model, _interpolate_missing_coords

    complexity = 2 if "Heavy" in model_quality else (0 if "Lite" in model_quality else 1)
    conf_threshold = float(conf_threshold_pct) / 100.0
    model, feat_dim = load_model()
    norm_path = PROJECT_ROOT / "artifacts" / "reference" / "seed42" / "normalization_mix_v2.npz"
    stats = np.load(norm_path)
    mean_v, std_v = stats["mean"], stats["std"]

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    disp_w = min(640, width)
    disp_h = max(1, int(round(height * (disp_w / width))))

    task_path = _ensure_task_model(model_complexity=complexity)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=task_path),
        output_segmentation_masks=False,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=mp_vision.RunningMode.VIDEO,
    )
    detector = mp_vision.PoseLandmarker.create_from_options(options)

    col_names = ["Frame"]
    row_cols = []
    for pt in RAW_POINTS_33:
        col_names.extend([f"{pt}_x", f"{pt}_y", f"{pt}_z", f"{pt}_visibility"])
        row_cols.extend([f"{pt}_x", f"{pt}_y", f"{pt}_z", f"{pt}_visibility"])

    img_records: List[List[float]] = []
    world_records: List[List[float]] = []
    world_buf: deque = deque(maxlen=SEQ_LEN)
    seg_world_rows: List[List[float]] = []
    prob_buf: deque = deque(maxlen=5)
    cur_label = "Detecting..."
    cur_raw_label = ""
    pending_raw_label = ""
    pending_count = 0
    cur_conf = 0.0
    cur_reps = 0
    cur_hold_s = 0.0
    seg_start_t = time.perf_counter()
    frame_idx = 0
    last_ts_ms = -1

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            disp = frame
            if width > disp_w:
                disp = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(frame_idx * 1000.0 / fps)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms
            res = detector.detect_for_video(mp_img, ts_ms)

            lm_px = []
            img_row = [frame_idx]
            if res.pose_landmarks and len(res.pose_landmarks) > 0:
                for idx_pt, lm in enumerate(res.pose_landmarks[0]):
                    vis = 1.0 if lm.visibility is None else float(lm.visibility)
                    img_row.extend([float(lm.x), float(lm.y), float(lm.z), vis])
                    lm_px.append((idx_pt, int(lm.x * disp_w), int(lm.y * disp_h)))
            else:
                img_row.extend([0.0] * (len(RAW_POINTS_33) * 4))
            img_records.append(img_row)

            w_row_no_frame = []
            w_row = [frame_idx]
            if res.pose_world_landmarks and len(res.pose_world_landmarks) > 0:
                for lm in res.pose_world_landmarks[0]:
                    vis = 1.0 if lm.visibility is None else float(lm.visibility)
                    vals = [float(lm.x), float(lm.y), float(lm.z), vis]
                    w_row_no_frame.extend(vals)
                    w_row.extend(vals)
                world_buf.append(w_row_no_frame)
                seg_world_rows.append(w_row_no_frame)
            else:
                w_row.extend([0.0] * (len(RAW_POINTS_33) * 4))
            world_records.append(w_row)

            # Classify every 4 frames once buffer hits SEQ_LEN
            if len(world_buf) == SEQ_LEN and frame_idx % 4 == 0:
                df_w_buf = pd.DataFrame(list(world_buf), columns=row_cols)
                feats = extract_features_by_method(df_w_buf, method=FEATURE_METHOD)
                feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
                feats = ((feats - mean_v) / std_v).astype(np.float32)
                with torch.no_grad():
                    x = torch.from_numpy(feats[np.newaxis, :, :]).to(DEVICE)
                    p = torch.softmax(model(x), dim=-1).cpu().numpy()[0]
                prob_buf.append(p)
                avg_p = np.mean(list(prob_buf), axis=0)
                best_i = int(np.argmax(avg_p))
                cur_conf = float(avg_p[best_i])
                new_raw = "Uncertain" if cur_conf < conf_threshold else ACTIONS[best_i]
                if new_raw == "Uncertain":
                    # Do NOT wipe out current reps/buffer on brief uncertain dips
                    pending_raw_label = ""
                    pending_count = 0
                elif cur_raw_label == "":
                    # First confident detection: keep full buffer so rep #1 isn't lost
                    cur_raw_label = new_raw
                    cur_label = format_exercise_name(new_raw)
                    pending_raw_label = ""
                    pending_count = 0
                elif new_raw != cur_raw_label:
                    # Require 3 consecutive updates before switching exercise & resetting reps
                    if new_raw == pending_raw_label:
                        pending_count += 1
                    else:
                        pending_raw_label = new_raw
                        pending_count = 1
                    if pending_count >= 3:
                        cur_raw_label = new_raw
                        cur_label = format_exercise_name(new_raw)
                        seg_world_rows = seg_world_rows[-min(len(seg_world_rows), 8):]
                        seg_start_t = time.perf_counter()
                        cur_reps = 0
                        cur_hold_s = 0.0
                        pending_raw_label = ""
                        pending_count = 0
                else:
                    pending_raw_label = ""
                    pending_count = 0

                if cur_raw_label not in ("", "Uncertain") and len(seg_world_rows) >= 6:
                    df_seg = pd.DataFrame(seg_world_rows, columns=row_cols)
                    rep_res = count_segment_reps(df_seg, cur_raw_label, fps=fps)
                    cur_reps = int(rep_res["reps"])
                    cur_hold_s = float(rep_res["hold_seconds"])

            # Draw live skeleton + overlay bar
            for a_idx, b_idx in POSE_CONNECTIONS_33:
                if a_idx < len(lm_px) and b_idx < len(lm_px):
                    _, ax, ay = lm_px[a_idx]
                    _, bx, by = lm_px[b_idx]
                    if (ax > 0 or ay > 0) and (bx > 0 or by > 0):
                        cv2.line(disp, (ax, ay), (bx, by), (80, 230, 140), 2, cv2.LINE_AA)
            for _, px, py in lm_px:
                if px > 0 or py > 0:
                    cv2.circle(disp, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(disp, (px, py), 2, (0, 180, 255), -1, cv2.LINE_AA)

            rep_txt = f"Hold: {cur_hold_s:.1f}s" if cur_hold_s > 0.0 else f"Reps: {cur_reps}"
            bar_h = min(68, max(52, int(disp_h * 0.16)))
            overlay = disp.copy()
            cv2.rectangle(overlay, (0, 0), (disp_w, bar_h), (20, 24, 33), -1)
            cv2.addWeighted(overlay, 0.72, disp, 0.28, 0, disp)
            cv2.putText(disp, f"{cur_label}  ({cur_conf * 100:.0f}%)", (12, int(bar_h * 0.44)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 230, 140), 2, cv2.LINE_AA)
            cv2.putText(disp, rep_txt, (12, int(bar_h * 0.84)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 238, 245), 1, cv2.LINE_AA)

            if frame_idx % 3 == 0:
                status = f"### Live: **{cur_label}** ({cur_conf * 100:.1f}%) | **{rep_txt}** — `{frame_idx / fps:.1f}s`"
                yield cv2.cvtColor(disp, cv2.COLOR_BGR2RGB), None, status, [], "*Streaming live preview...*"
    finally:
        detector.close()
        cap.release()

    total_frames = len(img_records)
    if total_frames == 0:
        yield None, None, "Could not read any frames from the video.", [], "0 frames read."
        return

    # Full post-pass using the exact same landmarks (zero duplicate MediaPipe work!)
    yield None, None, "### Finalizing timeline, reps & H.264 MP4...", [], "Rendering annotated H.264 MP4..."

    max_gap_frames = max(1, int(round(0.5 * fps)))
    df_img = _interpolate_missing_coords(pd.DataFrame(img_records, columns=col_names), max_gap_frames=max_gap_frames)
    df_world = _interpolate_missing_coords(pd.DataFrame(world_records, columns=col_names), max_gap_frames=max_gap_frames)

    vis_cols = [c for c in df_img.columns if c.endswith("_visibility")]
    detected_frames = int((df_img[vis_cols].mean(axis=1) > 0.05).sum()) if vis_cols else total_frames
    detect_pct = (detected_frames / total_frames) * 100.0

    features = extract_features_by_method(df_world, method=FEATURE_METHOD)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    features = ((features - mean_v) / std_v).astype(np.float32)

    windows, spans = make_sliding_windows(features, seq_len=SEQ_LEN, stride=DEFAULT_STRIDE)
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(windows).to(DEVICE)), dim=-1).cpu().numpy()

    win_labels, win_confs = smooth_probabilities_centered(probs, k=SMOOTH_WINDOW, conf_threshold=conf_threshold)
    frame_labels, frame_confs = build_frame_predictions(total_frames, spans, win_labels, win_confs)
    frame_labels = merge_short_segments(frame_labels, fps=fps, min_sec=MIN_SEGMENT_SEC)

    out_video, timeline_rows, total_reps, feedback_tips = render_annotated_video(
        video_path, df_img, df_world, frame_labels, frame_confs
    )

    mean_probs = probs.mean(axis=0)
    top_indices = np.argsort(mean_probs)[::-1]
    top_idx = int(top_indices[0])
    top_label = format_exercise_name(ACTIONS[top_idx])
    top_conf = float(mean_probs[top_idx]) * 100.0
    top5 = {format_exercise_name(ACTIONS[int(i)]): float(mean_probs[int(i)]) for i in top_indices[:5]}

    unique_exercises = len({r[2] for r in timeline_rows if r[2] != "Uncertain"})
    headline = (
        f"### Primary Exercise: **{top_label}** ({top_conf:.1f}%)\n"
        f"**Total Reps Counted:** `{total_reps}`  |  **Exercises Detected in Video:** `{unique_exercises}`"
    )
    fb_md = "\n".join(f"- {tip}" for tip in feedback_tips) if feedback_tips else "- None"
    selected_line = f"- **Selected Exercise:** `{selected_exercise}`\n" if selected_exercise else ""
    details = (
        f"{selected_line}"
        f"- **Model:** `SkelGym-Aug Dual-Branch Transformer (mix_v2)`\n"
        f"- **Confidence Threshold:** `{int(conf_threshold_pct)}%`\n"
        f"- **Frames Analyzed:** `{total_frames}` (`{detected_frames}` with pose, `{detect_pct:.1f}%`)\n"
        f"- **Sliding Windows:** `{len(windows)}` (`{SEQ_LEN}` frames/window, stride `{DEFAULT_STRIDE}`)\n"
        f"- **Device:** `{DEVICE}`\n"
        f"**Form Feedback Seen:**\n{fb_md}"
    )
    yield None, out_video, headline, timeline_rows, details


def build_ui() -> gr.Blocks:
    exercises_md = ", ".join(f"`{format_exercise_name(e)}`" for e in ACTIONS)
    categorized_exercises = load_categorized_exercises()

    with gr.Blocks(title="SkelGym — Exercise & Rep Analyzer") as demo:
        gr.Markdown(
            "# SkelGym — Exercise & Rep Analyzer\n"
            "Use **Video Upload** for categorized selection + live preview + full report (H.264 `.mp4`), "
            "or **Live Webcam** for real-time camera tracking."
        )

        with gr.Tabs():
            with gr.Tab("Video Upload (Preview + Full Report)"):
                gr.Markdown("### Step 1: Select Exercise (Categorized)")
                selected_exercise_box = gr.Textbox(
                    label="Selected Exercise",
                    value="",
                    interactive=False,
                    placeholder="Choose an exercise from any category tab below...",
                )

                category_radios = []
                with gr.Tabs():
                    for cat_name, items in categorized_exercises.items():
                        with gr.Tab(f"{cat_name} ({len(items)})"):
                            radio = gr.Radio(
                                choices=items,
                                value=None,
                                label=f"{cat_name} Exercises",
                                interactive=True,
                            )
                            category_radios.append(radio)

                for radio in category_radios:
                    radio.change(
                        fn=lambda val: val or "",
                        inputs=[radio],
                        outputs=[selected_exercise_box],
                    )

                gr.Markdown("### Step 2: Upload Video & Analyze")
                with gr.Row():
                    with gr.Column(scale=1):
                        video_input = gr.Video(label="Upload Workout Video (.mp4 / .mov / .avi)")
                        quality_radio = gr.Radio(
                            choices=["Ultra Fast (MediaPipe Lite)", "Fast (MediaPipe Full)", "Best Accuracy (MediaPipe Heavy)"],
                            value="Fast (MediaPipe Full)",
                            label="Pose Detection Quality",
                        )
                        conf_slider = gr.Slider(
                            minimum=0,
                            maximum=90,
                            value=50,
                            step=5,
                            label="Confidence Threshold (%) — Ignore guesses below this %",
                        )
                        run_btn = gr.Button("Run", variant="primary", size="lg")
                        live_preview = gr.Image(label="Live Preview (Real-Time Pose, Exercise & Reps)")
                        video_output = gr.Video(label="Annotated Output Video (H.264 MP4 — Works on Phone & WhatsApp)")

                    with gr.Column(scale=1):
                        result_headline = gr.Markdown("### Upload a video and click **Run**")
                        timeline_output = gr.Dataframe(
                            headers=["Start", "End", "Exercise", "Reps", "Avg Conf"],
                            label="Exercise Timeline (Detects Switches)",
                            interactive=False,
                        )
                        stats_output = gr.Markdown("")

                run_btn.click(
                    fn=run_combined,
                    inputs=[video_input, quality_radio, conf_slider, selected_exercise_box],
                    outputs=[live_preview, video_output, result_headline, timeline_output, stats_output],
                )

            with gr.Tab("Live Webcam"):
                with gr.Row():
                    with gr.Column(scale=1):
                        w_quality = gr.Radio(
                            choices=["Ultra Fast (MediaPipe Lite)", "Fast (MediaPipe Full)", "Best Accuracy (MediaPipe Heavy)"],
                            value="Fast (MediaPipe Full)",
                            label="Pose Detection Quality",
                        )
                        w_conf = gr.Slider(0, 90, value=50, step=5, label="Confidence Threshold (%)")
                        with gr.Row():
                            w_start = gr.Button("Start Webcam", variant="primary", size="lg")
                            w_stop = gr.Button("Stop Webcam", variant="stop", size="lg")
                    with gr.Column(scale=2):
                        w_status = gr.Markdown("### Click **Start Webcam** to begin real-time tracking")
                        w_frame = gr.Image(label="Live Webcam Pose, Exercise & Reps")

                w_event = w_start.click(
                    fn=stream_webcam,
                    inputs=[w_quality, w_conf],
                    outputs=[w_frame, w_status],
                )
                w_stop.click(fn=None, cancels=[w_event])

        with gr.Accordion("Supported Exercises (22)", open=False):
            gr.Markdown(exercises_md)

    return demo


if __name__ == "__main__":
    print(f"Starting SkelGym + PoseFit UI on http://127.0.0.1:7860 (device={DEVICE}) ...")
    load_model()
    print("Model & RepCounter ready!")
    ui = build_ui()
    ui.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
