import math
import cv2
import numpy as np

from .config import (
    LEFT_HAND_DIM,
    RIGHT_HAND_DIM,
    FRAME_FEAT_DIM,
    SCALE_EPS,
)

BLUR_THRESHOLD = 45.0
DARK_THRESHOLD = 70.0
BRIGHT_THRESHOLD = 190.0
HIGHLIGHT_THRESHOLD = 245
HIGHLIGHT_RATIO_THRESHOLD = 0.03

CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)

BILATERAL_D = 5
BILATERAL_SIGMA_COLOR = 35
BILATERAL_SIGMA_SPACE = 35

UNSHARP_SIGMA = 1.0
UNSHARP_AMOUNT = 1.2

USE_ADAPTIVE_PREPROCESS = True
TRY_ORIGINAL_FIRST = True


def assess_frame_quality(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    brightness_mean = float(np.mean(gray))
    brightness_std = float(np.std(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    highlight_mask = gray >= HIGHLIGHT_THRESHOLD
    highlight_ratio = float(np.mean(highlight_mask))

    return {
        "brightness_mean": brightness_mean,
        "brightness_std": brightness_std,
        "blur_score": blur_score,
        "highlight_ratio": highlight_ratio,
    }


def gamma_correction(frame, gamma=1.0):
    if gamma <= 0:
        return frame

    inv_gamma = 1.0 / gamma

    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)],
        dtype=np.float32,
    ).astype("uint8")

    return cv2.LUT(frame, table)


def apply_clahe_bgr(frame, clip=2.0, tile_grid_size=(8, 8)):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=clip,
        tileGridSize=tile_grid_size,
    )

    l2 = clahe.apply(l)
    merged = cv2.merge((l2, a, b))

    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def light_denoise(frame):
    return cv2.bilateralFilter(
        frame,
        d=BILATERAL_D,
        sigmaColor=BILATERAL_SIGMA_COLOR,
        sigmaSpace=BILATERAL_SIGMA_SPACE,
    )


def unsharp_mask(frame, sigma=1.0, amount=1.2):
    blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return cv2.addWeighted(frame, 1.0 + amount, blurred, -amount, 0)


def preprocess_frame_adaptive(frame):
    quality = assess_frame_quality(frame)
    out = frame.copy()

    brightness_mean = quality["brightness_mean"]
    brightness_std = quality["brightness_std"]
    blur_score = quality["blur_score"]
    highlight_ratio = quality["highlight_ratio"]

    out = light_denoise(out)

    if brightness_mean < DARK_THRESHOLD:
        out = gamma_correction(out, gamma=1.25)
        out = apply_clahe_bgr(out, clip=CLAHE_CLIP, tile_grid_size=CLAHE_GRID)

    elif brightness_mean > BRIGHT_THRESHOLD or highlight_ratio > HIGHLIGHT_RATIO_THRESHOLD:
        out = apply_clahe_bgr(out, clip=1.8, tile_grid_size=CLAHE_GRID)

    else:
        if brightness_std < 45:
            out = apply_clahe_bgr(out, clip=1.5, tile_grid_size=CLAHE_GRID)

    if blur_score < BLUR_THRESHOLD:
        out = unsharp_mask(out, sigma=UNSHARP_SIGMA, amount=UNSHARP_AMOUNT)

    return out, quality


def distance3_xyz(ax, ay, az, bx, by, bz):
    dx = ax - bx
    dy = ay - by
    dz = az - bz
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def extract_hand_pose_3d(hand_lms):
    landmarks = hand_lms.landmark

    if len(landmarks) != 21:
        return None

    wrist = landmarks[0]
    ref = landmarks[9]

    scale = distance3_xyz(
        wrist.x,
        wrist.y,
        wrist.z,
        ref.x,
        ref.y,
        ref.z,
    )

    if scale <= SCALE_EPS:
        return None

    feat = []

    for lm in landmarks:
        x_norm = (lm.x - wrist.x) / scale
        y_norm = (lm.y - wrist.y) / scale
        z_norm = (lm.z - wrist.z) / scale
        feat.extend([float(x_norm), float(y_norm), float(z_norm)])

    return feat if len(feat) == 63 else None


def extract_arm_pose_3d(pose_landmarks, side="left"):
    if pose_landmarks is None or pose_landmarks.landmark is None:
        return [0.0] * 9

    lms = pose_landmarks.landmark

    if side == "left":
        idxs = [11, 13, 15]
    else:
        idxs = [12, 14, 16]

    pts = [lms[i] for i in idxs]

    shoulder = pts[0]
    elbow = pts[1]

    scale = distance3_xyz(
        shoulder.x,
        shoulder.y,
        shoulder.z,
        elbow.x,
        elbow.y,
        elbow.z,
    )

    if scale <= SCALE_EPS:
        return [0.0] * 9

    feat = []

    for p in pts:
        feat.extend(
            [
                float((p.x - shoulder.x) / scale),
                float((p.y - shoulder.y) / scale),
                float((p.z - shoulder.z) / scale),
            ]
        )

    return feat if len(feat) == 9 else [0.0] * 9


def build_frame_feature_from_holistic(result):
    left_present = 1.0 if result.left_hand_landmarks is not None else 0.0
    right_present = 1.0 if result.right_hand_landmarks is not None else 0.0

    left_hand_pose = (
        extract_hand_pose_3d(result.left_hand_landmarks)
        if result.left_hand_landmarks is not None
        else None
    )

    right_hand_pose = (
        extract_hand_pose_3d(result.right_hand_landmarks)
        if result.right_hand_landmarks is not None
        else None
    )

    left_hand_pose = (
        left_hand_pose
        if left_hand_pose is not None
        else [0.0] * LEFT_HAND_DIM
    )

    right_hand_pose = (
        right_hand_pose
        if right_hand_pose is not None
        else [0.0] * RIGHT_HAND_DIM
    )

    left_arm_pose = extract_arm_pose_3d(result.pose_landmarks, side="left")
    right_arm_pose = extract_arm_pose_3d(result.pose_landmarks, side="right")

    feature = (
        left_hand_pose
        + right_hand_pose
        + left_arm_pose
        + right_arm_pose
        + [left_present, right_present]
    )

    if len(feature) != FRAME_FEAT_DIM:
        return [0.0] * FRAME_FEAT_DIM

    return feature


def detect_holistic_with_fallback(frame, holistic_detector):
    quality = assess_frame_quality(frame)

    if TRY_ORIGINAL_FIRST:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = holistic_detector.process(rgb)

        has_any_hand = (
            result.left_hand_landmarks is not None
            or result.right_hand_landmarks is not None
        )

        if has_any_hand:
            return result, quality, "original", frame

    if USE_ADAPTIVE_PREPROCESS:
        proc_frame, quality2 = preprocess_frame_adaptive(frame)
        rgb2 = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB)
        result2 = holistic_detector.process(rgb2)

        return result2, quality2, "preprocessed", proc_frame

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = holistic_detector.process(rgb)

    return result, quality, "original", frame
