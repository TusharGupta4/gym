"""
MediaPipe Pose Landmark Extractor.
Extracts 33 3D landmarks (x, y, z, visibility) per frame from raw gym exercise videos.
Supports both modern MediaPipe Tasks (mediapipe >= 0.10.x) and legacy mp.solutions.pose.
"""

import os
import urllib.request
from pathlib import Path
from typing import Optional, List
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.constants import RAW_POINTS_33

MODEL_TASK_URLS = {
    0: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    1: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    2: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

def _ensure_task_model(model_complexity: int = 2) -> str:
    """
    Ensures that the pose_landmarker model bundle exists locally.
    """
    url = MODEL_TASK_URLS.get(model_complexity, MODEL_TASK_URLS[2])
    fname = Path(url).name
    model_path = Path(__file__).resolve().parent.parent.parent / "models_cache" / fname
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe pose landmarker model to {model_path} ...")
        urllib.request.urlretrieve(url, str(model_path))
        print("Model downloaded successfully.")
    return str(model_path)

def extract_landmarks_from_video(
    video_path: str,
    output_csv_path: Optional[str] = None,
    model_complexity: int = 2,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    world_landmarks: bool = False,
    max_width: int = 640,
) -> pd.DataFrame:
    """
    Extracts 33 pose landmarks for each frame of a video using MediaPipe Pose.
    model_complexity: 0 (lite), 1 (full), 2 (heavy - best accuracy for research).
    world_landmarks: If True, extracts pose_world_landmarks (metric 3D coordinates in meters, mid-hip origin).
    Returns a DataFrame with columns: ['Frame', '{LANDMARK}_x', '{LANDMARK}_y', '{LANDMARK}_z', '{LANDMARK}_visibility']
    Total columns = 1 + 33*4 = 133 columns.
    """
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_idx = 0
    records = []

    # Check which MediaPipe API is available
    use_tasks_api = False
    try:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        use_tasks_api = True
    except (ImportError, AttributeError):
        use_tasks_api = False

    if use_tasks_api and not hasattr(mp, "solutions"):
        # Modern Tasks API
        model_path = _ensure_task_model(model_complexity=model_complexity)
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False,
            min_pose_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            running_mode=vision.RunningMode.VIDEO
        )
        detector = vision.PoseLandmarker.create_from_options(options)

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame_idx += 1
            h, w = frame.shape[:2]
            if max_width and w > max_width:
                new_h = max(1, int(round(h * (max_width / w))))
                frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            ts_ms = int(frame_idx * 1000.0 / fps)
            result = detector.detect_for_video(mp_image, ts_ms)

            row = [frame_idx]
            target_landmarks = result.pose_world_landmarks if world_landmarks else result.pose_landmarks
            if target_landmarks and len(target_landmarks) > 0:
                first_person = target_landmarks[0]
                for lm in first_person:
                    vis = getattr(lm, "visibility", 1.0)
                    vis = 1.0 if vis is None else float(vis)
                    row.extend([float(lm.x), float(lm.y), float(lm.z), vis])
            else:
                row.extend([0.0] * (len(RAW_POINTS_33) * 4))

            records.append(row)

        detector.close()

    else:
        # Legacy Solutions API
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame_idx += 1
            h, w = frame.shape[:2]
            if max_width and w > max_width:
                new_h = max(1, int(round(h * (max_width / w))))
                frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(frame_rgb)

            row = [frame_idx]
            target_landmarks = result.pose_world_landmarks if world_landmarks else result.pose_landmarks
            if target_landmarks and target_landmarks.landmark:
                for lm in target_landmarks.landmark:
                    vis = getattr(lm, "visibility", 1.0)
                    vis = 1.0 if vis is None else float(vis)
                    row.extend([float(lm.x), float(lm.y), float(lm.z), vis])
            else:
                row.extend([0.0] * (len(RAW_POINTS_33) * 4))

            records.append(row)

        pose.close()

    cap.release()

    # Column names
    col_names = ["Frame"]
    for pt in RAW_POINTS_33:
        col_names.extend([f"{pt}_x", f"{pt}_y", f"{pt}_z", f"{pt}_visibility"])

    df = pd.DataFrame(records, columns=col_names)

    if output_csv_path:
        out_p = Path(output_csv_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)

    return df


def _interpolate_missing_coords(df: pd.DataFrame, max_gap_frames: Optional[int] = None) -> pd.DataFrame:
    """Linearly interpolates x/y/z coordinate columns across short missed-pose gaps.

    Gaps longer than ``max_gap_frames`` are left as zeros instead of fabricating motion.
    """
    if df.empty:
        return df
    import numpy as np
    coord_cols = [c for c in df.columns if c.endswith(("_x", "_y", "_z"))]
    vis_cols = [c for c in df.columns if c.endswith("_visibility")]
    if not vis_cols:
        return df
    no_pose = (df[vis_cols].mean(axis=1) <= 0.0).to_numpy()
    if not (no_pose.any() and (~no_pose).any()):
        return df

    # Identify contiguous missed-pose runs and only interpolate runs <= max_gap_frames
    fill_mask = np.zeros(len(df), dtype=bool)
    i = 0
    n = len(no_pose)
    while i < n:
        if no_pose[i]:
            j = i
            while j < n and no_pose[j]:
                j += 1
            run_len = j - i
            if max_gap_frames is None or run_len <= max_gap_frames:
                fill_mask[i:j] = True
            i = j
        else:
            i += 1

    if fill_mask.any():
        df.loc[fill_mask, coord_cols] = float("nan")
        df[coord_cols] = df[coord_cols].interpolate(method="linear", limit_direction="both")
        # Ensure long gaps stay 0.0
        long_gap = no_pose & (~fill_mask)
        if long_gap.any():
            df.loc[long_gap, coord_cols] = 0.0
        df[coord_cols] = df[coord_cols].fillna(0.0)
    return df


def extract_both_landmarks_from_video(
    video_path: str,
    model_complexity: int = 2,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    max_width: int = 640,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extracts BOTH image and world 3D landmarks in a SINGLE MediaPipe pass.

    Frames with no detected pose have their x/y/z coordinates linearly interpolated
    from neighboring detected frames.
    Returns:
        (df_img, df_world)
    """
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_idx = 0
    img_records = []
    world_records = []

    use_tasks_api = False
    try:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        use_tasks_api = True
    except (ImportError, AttributeError):
        use_tasks_api = False

    def _lm_list_to_row(f_idx: int, lm_list) -> list:
        row = [f_idx]
        if lm_list is not None:
            for lm in lm_list:
                vis = getattr(lm, "visibility", 1.0)
                vis = 1.0 if vis is None else float(vis)
                row.extend([float(lm.x), float(lm.y), float(lm.z), vis])
        else:
            row.extend([0.0] * (len(RAW_POINTS_33) * 4))
        return row

    if use_tasks_api and not hasattr(mp, "solutions"):
        model_path = _ensure_task_model(model_complexity=model_complexity)
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False,
            min_pose_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            running_mode=vision.RunningMode.VIDEO,
        )
        detector = vision.PoseLandmarker.create_from_options(options)
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            frame_idx += 1
            h, w = frame.shape[:2]
            if max_width and w > max_width:
                new_h = max(1, int(round(h * (max_width / w))))
                frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            ts_ms = int(frame_idx * 1000.0 / fps)
            result = detector.detect_for_video(mp_image, ts_ms)

            img_lm = result.pose_landmarks[0] if (result.pose_landmarks and len(result.pose_landmarks) > 0) else None
            wld_lm = result.pose_world_landmarks[0] if (result.pose_world_landmarks and len(result.pose_world_landmarks) > 0) else None
            img_records.append(_lm_list_to_row(frame_idx, img_lm))
            world_records.append(_lm_list_to_row(frame_idx, wld_lm))
        detector.close()
    else:
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            frame_idx += 1
            h, w = frame.shape[:2]
            if max_width and w > max_width:
                new_h = max(1, int(round(h * (max_width / w))))
                frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(frame_rgb)
            img_lm = result.pose_landmarks.landmark if (result.pose_landmarks and result.pose_landmarks.landmark) else None
            wld_lm = result.pose_world_landmarks.landmark if (result.pose_world_landmarks and result.pose_world_landmarks.landmark) else None
            img_records.append(_lm_list_to_row(frame_idx, img_lm))
            world_records.append(_lm_list_to_row(frame_idx, wld_lm))
        pose.close()

    cap.release()

    col_names = ["Frame"]
    for pt in RAW_POINTS_33:
        col_names.extend([f"{pt}_x", f"{pt}_y", f"{pt}_z", f"{pt}_visibility"])

    import numpy as np
    max_gap_frames = max(1, int(round(0.5 * fps)))
    df_img = _interpolate_missing_coords(pd.DataFrame(img_records, columns=col_names), max_gap_frames=max_gap_frames)
    df_world = _interpolate_missing_coords(pd.DataFrame(world_records, columns=col_names), max_gap_frames=max_gap_frames)
    return df_img, df_world

def batch_extract_landmarks(
    video_paths: List[str],
    output_dir: str,
    model_complexity: int = 2,
    num_workers: int = 4
) -> None:
    """
    Parallel batch extraction of pose landmarks from a list of video files.
    """
    out_dir_path = Path(output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {}
        for vp in video_paths:
            vpath = Path(vp)
            out_file = out_dir_path / f"{vpath.stem}.csv"
            f = executor.submit(extract_landmarks_from_video, str(vpath), str(out_file), model_complexity)
            futures[f] = vpath.name

        for future in as_completed(futures):
            name = futures[future]
            try:
                future.result()
                print(f"[Done] Extracted landmarks for {name}")
            except Exception as e:
                print(f"[Error] Failed extracting {name}: {e}")
