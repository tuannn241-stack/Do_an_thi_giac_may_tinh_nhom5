import os
import re
import csv
import json
import math
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp


# ==========================================================
# PREPROCESS SIGN VIDEOS - LABEL_MAP SOURCE OF TRUTH
# ==========================================================
# Nguồn dữ liệu ưu tiên:
#   1. split_dataset/database_split.csv nếu USE_SPLIT_CSV_IF_EXISTS=True
#   2. database.csv nếu không có database_split.csv
#
# Chuẩn nhãn:
#   - label_map.json là nguồn chuẩn tên nhãn có dấu + label_id.
#   - label_slug/folder được suy ra theo label_id + 1:
#       "xin chào": 0 -> 0001_xin_chao
#       "biết ơn": 6 -> 0007_biet_on
#
# Resolve nhãn an toàn:
#   1. label_display khớp label_map.json
#   2. label_slug suffix khớp label_map.json
#   3. slugify(label_display) khớp label_map.json
#   4. label_id khớp label_map.json
#
# Lưu ý:
#   - Preprocess KHÔNG tự thêm nhãn mới vào label_map.json.
#   - Nếu không resolve được nhãn, dòng đó sẽ failed để bạn sửa CSV/label_map.


# ==========================================================
# CONFIG
# ==========================================================
ROOT_DIR = Path(r"D:\TESTTT\1\dataset")
PREPROCESS_ROOT = Path(r"D:\TESTTT\2")

DATABASE_CSV_PATH = ROOT_DIR / "database.csv"
DATABASE_SPLIT_CSV_PATH = ROOT_DIR / "split_dataset" / "database_split.csv"
LABEL_MAP_PATH = ROOT_DIR / "label_map.json"

PROCESSED_DIR = PREPROCESS_ROOT / "processed_arm_xyz_10fps_var"
SEQUENCE_DIR = PROCESSED_DIR / "sequences"
PROCESSED_VIDEO_DIR = PROCESSED_DIR / "processed_videos"
MANIFEST_PATH = PROCESSED_DIR / "processed_manifest.csv"
SUMMARY_PATH = PROCESSED_DIR / "preprocess_summary.json"

USE_SPLIT_CSV_IF_EXISTS = True

TARGET_FPS = 10.0
FRAME_INTERVAL_SEC = 1.0 / TARGET_FPS

LEFT_HAND_DIM = 63
RIGHT_HAND_DIM = 63
LEFT_ARM_DIM = 9
RIGHT_ARM_DIM = 9
PRESENCE_DIM = 2

FRAME_FEAT_DIM = (
    LEFT_HAND_DIM +
    RIGHT_HAND_DIM +
    LEFT_ARM_DIM +
    RIGHT_ARM_DIM +
    PRESENCE_DIM
)  # 146

SCALE_EPS = 1e-6

# ---- MediaPipe ----
MIN_DET_CONF = 0.5
MIN_TRK_CONF = 0.5

# ---- Output behavior ----
# Giai đoạn sửa label/dataset: nên để True.
# Khi dataset lớn và pipeline đã ổn: có thể đổi thành False.
RESET_MANIFEST_ON_START = False
OVERWRITE_EXISTING = False

# Ghi video processed để debug. Nếu dataset lớn, có thể đổi False cho nhanh.
SAVE_PROCESSED_VIDEO = True
PROCESSED_VIDEO_FPS = 10.0
SAVE_OVERLAY_ON_PROCESSED_VIDEO = True

# ---- Quality thresholds ----
MIN_VALID_FRAMES_TO_KEEP = 1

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

APP_NAME = "Preprocess Sign Videos -> ARM+HAND XYZ(10FPS VARIABLE)"

DEFAULT_LABEL_MAP = {
    "xin chào": 0,
    "cảm ơn": 1,
    "tôi tên là": 2,
    "vỗ tay": 3,
    "tôi khỏe": 4,
    "con người": 5,
    "biết ơn": 6,
    "hạnh phúc": 7,
    "xin lỗi": 8,
    "yêu thương": 9,
    "con bò": 10,
    "con chó": 11,
    "tôi yêu bạn": 12,
    "tôi": 13,
    "chúng tôi": 14,
    "ăn cơm": 15,
    "bạn": 16,
    "thích": 17,
    "bún chả": 18,
    "bún đậu": 19,
    "hút thuốc lá": 20,
    "nước mắm": 21,
    "ngon": 22,
    "tổ tiên": 23,
}


# ==========================================================
# MANIFEST HEADER
# ==========================================================
MANIFEST_HEADER = [
    "video_id",
    "label_display",
    "label_slug",
    "label_id",
    "split",
    "source_relative_path",
    "source_full_path",
    "feature_file",
    "processed_video_file",
    "processed_video_status",
    "feature_shape",
    "seq_len",
    "frame_feat_dim",
    "video_frame_count",
    "orig_seq_len",
    "sampled_frames",
    "left_presence_ratio",
    "right_presence_ratio",
    "both_hands_ratio",
    "any_hand_ratio",
    "blur_avg",
    "brightness_avg",
    "highlight_ratio_avg",
    "short_video_flag",
    "preprocess_original_ratio",
    "preprocess_fallback_ratio",
    "status",
    "error",
]


# ==========================================================
# BASIC UTILS
# ==========================================================
def ensure_dirs():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SEQUENCE_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_VIDEO_DIR.mkdir(parents=True, exist_ok=True)


def safe_int(x, default=0):
    try:
        if x is None or str(x).strip() == "":
            return default
        return int(float(x))
    except Exception:
        return default


def strip_accents(text: str) -> str:
    text = str(text)
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D")
    return text


def slugify_label(text: str) -> str:
    text = strip_accents(str(text).strip().lower())
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def slug_suffix(label_slug: str) -> str:
    label_slug = str(label_slug).strip()
    parts = label_slug.split("_", 1)

    if len(parts) == 2 and parts[0].isdigit():
        return parts[1]

    return label_slug


def normalize_display_text(text: str) -> str:
    return str(text).strip().lower()


# ==========================================================
# LABEL MAP HELPERS
# ==========================================================
def save_label_map(label_map):
    LABEL_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    label_map_sorted = dict(sorted(label_map.items(), key=lambda item: int(item[1])))

    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(label_map_sorted, f, ensure_ascii=False, indent=2)


def load_label_map():
    if not LABEL_MAP_PATH.exists():
        print("[WARN] Không thấy label_map.json, tạo DEFAULT_LABEL_MAP.")
        save_label_map(DEFAULT_LABEL_MAP.copy())
        return DEFAULT_LABEL_MAP.copy()

    try:
        with open(LABEL_MAP_PATH, "r", encoding="utf-8-sig") as f:
            obj = json.load(f)

        if isinstance(obj, dict):
            out = {}

            for k, v in obj.items():
                try:
                    out[str(k).strip()] = int(v)
                except Exception:
                    print(f"[WARN] Bỏ qua label_map item không hợp lệ: {k}={v}")

            return out

    except Exception as e:
        print(f"[WARN] Không đọc được label_map.json: {e}")

    return {}


def label_map_slug_index(label_map):
    index = {}

    for display, label_id in label_map.items():
        suffix = slugify_label(display)
        index.setdefault(suffix, []).append((display, int(label_id)))

    return index


def expected_slug_from_label(display, label_id):
    return f"{int(label_id) + 1:04d}_{slugify_label(display)}"


def get_existing_label_folders():
    folders = []

    for root_dir in [
        ROOT_DIR / "split_dataset" / "train",
        ROOT_DIR / "split_dataset" / "test",
        ROOT_DIR / "raw",
    ]:
        if not root_dir.exists():
            continue

        for p in root_dir.iterdir():
            if p.is_dir() and p.name not in folders:
                folders.append(p.name)

    return folders


def find_folder_for_label(display, label_id):
    """
    Tìm folder phù hợp cho nhãn.

    Ưu tiên:
    1. Folder đúng expected_slug theo label_id + 1.
    2. Nếu có 1 folder cùng suffix thì dùng folder đó.
    3. Nếu nhiều folder cùng suffix:
       - Nếu có folder đúng prefix thì ưu tiên folder đúng prefix.
       - Nếu không có thì báo lỗi để tránh ghi nhầm dữ liệu.
    4. Nếu chưa có folder thì trả về expected_slug.
    """
    suffix = slugify_label(display)
    expected_slug = expected_slug_from_label(display, label_id)
    folders = get_existing_label_folders()

    if expected_slug in folders:
        return expected_slug

    matched = [
        folder for folder in folders
        if slug_suffix(folder) == suffix
    ]

    if len(matched) == 1:
        return matched[0]

    if len(matched) > 1:
        expected_prefix = f"{int(label_id) + 1:04d}_"

        for folder in matched:
            if folder.startswith(expected_prefix):
                print(
                    f"[WARN] Có nhiều folder cùng suffix cho nhãn '{display}', "
                    f"ưu tiên folder đúng prefix: {folder}. Matched={matched}"
                )
                return folder

        raise RuntimeError(
            "Có nhiều folder cùng suffix cho một nhãn.\n"
            f"Nhãn: {display}\n"
            f"Label ID: {label_id}\n"
            f"Slug kỳ vọng: {expected_slug}\n"
            f"Folder khớp suffix: {matched}\n\n"
            "Hãy giữ lại folder đúng prefix theo label_id + 1 hoặc dọn folder trùng."
        )

    return expected_slug


def resolve_label_from_row(row, label_map):
    """
    Chuẩn hóa label cho từng row dựa trên label_map.json.

    Ưu tiên an toàn:
    1. label_display khớp chính xác trong label_map.
    2. label_slug suffix khớp slugify(display) trong label_map.
    3. slugify(label_display) khớp label_map.
    4. label_id trong row nếu khớp label_map.
    5. Nếu vẫn không khớp thì báo lỗi, KHÔNG tự thêm label mới trong preprocess.
    """
    id_to_display = {
        int(v): str(k)
        for k, v in label_map.items()
    }

    slug_index = label_map_slug_index(label_map)

    row_label_id = safe_int(row.get("label_id", ""), default=-1)
    row_display = str(row.get("label_display", row.get("label", ""))).strip()
    row_slug = str(row.get("label_slug", "")).strip()
    row_suffix = slug_suffix(row_slug) if row_slug else ""

    # 1. Ưu tiên label_display có dấu
    row_display_norm = normalize_display_text(row_display)

    if row_display_norm:
        for display, label_id in label_map.items():
            if normalize_display_text(display) == row_display_norm:
                label_slug = find_folder_for_label(display, int(label_id))
                return display, label_slug, int(label_id)

    # 2. Match theo suffix từ label_slug
    if row_suffix:
        matches = slug_index.get(row_suffix, [])

        if len(matches) == 1:
            display, label_id = matches[0]
            label_slug = find_folder_for_label(display, int(label_id))
            return display, label_slug, int(label_id)

        if len(matches) > 1:
            raise RuntimeError(
                f"Suffix '{row_suffix}' khớp nhiều nhãn trong label_map: "
                f"{[m[0] for m in matches]}"
            )

    # 3. Match theo slugify(label_display)
    display_suffix = slugify_label(row_display)

    if display_suffix:
        matches = slug_index.get(display_suffix, [])

        if len(matches) == 1:
            display, label_id = matches[0]
            label_slug = find_folder_for_label(display, int(label_id))
            return display, label_slug, int(label_id)

        if len(matches) > 1:
            raise RuntimeError(
                f"Display '{row_display}' sau bỏ dấu khớp nhiều nhãn: "
                f"{[m[0] for m in matches]}"
            )

    # 4. Cuối cùng mới dùng label_id
    if row_label_id in id_to_display:
        display = id_to_display[row_label_id]
        label_id = row_label_id
        label_slug = find_folder_for_label(display, label_id)
        return display, label_slug, label_id

    # 5. Không tự thêm label mới trong preprocess
    raise RuntimeError(
        "Không resolve được nhãn từ row.\n"
        f"video_id={row.get('video_id', '')}\n"
        f"label_display={row_display}\n"
        f"label_slug={row_slug}\n"
        f"label_id={row_label_id}\n\n"
        "Hãy kiểm tra label_map.json hoặc CSV nguồn."
    )


# ==========================================================
# CSV / MANIFEST HELPERS
# ==========================================================
def choose_database_csv():
    if (
        USE_SPLIT_CSV_IF_EXISTS
        and DATABASE_SPLIT_CSV_PATH.exists()
        and DATABASE_SPLIT_CSV_PATH.stat().st_size > 0
    ):
        return DATABASE_SPLIT_CSV_PATH

    return DATABASE_CSV_PATH


def load_database_rows():
    csv_path = choose_database_csv()

    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy database CSV: {csv_path}")

    rows = []

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append(row)

    return rows, csv_path


def ensure_manifest_header_strict():
    if RESET_MANIFEST_ON_START and MANIFEST_PATH.exists():
        backup_name = MANIFEST_PATH.with_name(
            f"{MANIFEST_PATH.stem}_backup_{time.strftime('%Y%m%d_%H%M%S')}{MANIFEST_PATH.suffix}"
        )

        try:
            MANIFEST_PATH.rename(backup_name)
            print(f"[INFO] Backup manifest cũ: {backup_name.name}")
        except Exception as e:
            print(f"[WARN] Không backup được manifest cũ: {e}")

    if not MANIFEST_PATH.exists() or MANIFEST_PATH.stat().st_size == 0:
        with open(MANIFEST_PATH, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(MANIFEST_HEADER)
        return

    first_row = None

    try:
        with open(MANIFEST_PATH, "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            first_row = next(reader, None)
    except Exception:
        first_row = None

    if first_row != MANIFEST_HEADER:
        backup_name = MANIFEST_PATH.with_name(
            f"{MANIFEST_PATH.stem}_backup_{time.strftime('%Y%m%d_%H%M%S')}{MANIFEST_PATH.suffix}"
        )

        try:
            MANIFEST_PATH.rename(backup_name)
            print(f"[INFO] Backup manifest sai header: {backup_name.name}")
        except Exception as e:
            print(f"[WARN] Không backup được manifest sai header: {e}")

        with open(MANIFEST_PATH, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(MANIFEST_HEADER)


def append_manifest_row(row: dict):
    with open(MANIFEST_PATH, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_HEADER)
        writer.writerow(row)

        try:
            f.flush()
            os.fsync(f.fileno())
        except Exception:
            pass


def resolve_source_full_path(row):
    file_name = str(row.get("file_name", "")).strip()
    label_slug = str(row.get("label_slug", "")).strip()

    # 1. full_path nếu tồn tại
    source_full_path = str(row.get("full_path", "")).strip()

    if source_full_path:
        p = Path(source_full_path)

        if p.exists():
            return str(p.resolve())

    # 2. relative_path theo ROOT_DIR hoặc ROOT_DIR/split_dataset
    source_relative_path = str(row.get("relative_path", "")).strip().replace("\\", "/")

    if source_relative_path:
        candidates = [
            ROOT_DIR / source_relative_path,
            ROOT_DIR / "split_dataset" / source_relative_path,
        ]

        for p in candidates:
            if p.exists():
                return str(p.resolve())

    # 3. raw/<label_slug>/<file_name>
    if label_slug and file_name:
        p = ROOT_DIR / "raw" / label_slug / file_name

        if p.exists():
            return str(p.resolve())

    # 4. split_dataset train/test fallback
    if label_slug and file_name:
        for split in ["train", "test"]:
            p = ROOT_DIR / "split_dataset" / split / label_slug / file_name

            if p.exists():
                return str(p.resolve())

    # 5. Tìm theo file_name trong raw và split_dataset
    if file_name:
        for search_root in [
            ROOT_DIR / "raw",
            ROOT_DIR / "split_dataset",
        ]:
            if search_root.exists():
                matches = list(search_root.rglob(file_name))

                if matches:
                    return str(matches[0].resolve())

    return ""


def source_relative_to_root(source_full_path, fallback=""):
    if not source_full_path:
        return fallback

    try:
        return str(Path(source_full_path).resolve().relative_to(ROOT_DIR)).replace("\\", "/")
    except Exception:
        return fallback


# ==========================================================
# IMAGE QUALITY + PREPROCESS
# ==========================================================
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
        dtype=np.float32
    ).astype("uint8")

    return cv2.LUT(frame, table)


def apply_clahe_bgr(frame, clip=2.0, tile_grid_size=(8, 8)):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=clip,
        tileGridSize=tile_grid_size
    )

    l2 = clahe.apply(l)

    merged = cv2.merge((l2, a, b))
    out = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    return out


def light_denoise(frame):
    return cv2.bilateralFilter(
        frame,
        d=BILATERAL_D,
        sigmaColor=BILATERAL_SIGMA_COLOR,
        sigmaSpace=BILATERAL_SIGMA_SPACE,
    )


def unsharp_mask(frame, sigma=1.0, amount=1.2):
    blurred = cv2.GaussianBlur(
        frame,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    sharpened = cv2.addWeighted(
        frame,
        1.0 + amount,
        blurred,
        -amount,
        0
    )

    return sharpened


def preprocess_frame_adaptive(frame):
    quality = assess_frame_quality(frame)
    out = light_denoise(frame.copy())

    brightness_mean = quality["brightness_mean"]
    brightness_std = quality["brightness_std"]
    blur_score = quality["blur_score"]
    highlight_ratio = quality["highlight_ratio"]

    if brightness_mean < DARK_THRESHOLD:
        out = gamma_correction(out, gamma=1.25)
        out = apply_clahe_bgr(
            out,
            clip=CLAHE_CLIP,
            tile_grid_size=CLAHE_GRID
        )

    elif brightness_mean > BRIGHT_THRESHOLD or highlight_ratio > HIGHLIGHT_RATIO_THRESHOLD:
        out = apply_clahe_bgr(
            out,
            clip=1.8,
            tile_grid_size=CLAHE_GRID
        )

    elif brightness_std < 45:
        out = apply_clahe_bgr(
            out,
            clip=1.5,
            tile_grid_size=CLAHE_GRID
        )

    if blur_score < BLUR_THRESHOLD:
        out = unsharp_mask(
            out,
            sigma=UNSHARP_SIGMA,
            amount=UNSHARP_AMOUNT
        )

    return out, quality


# ==========================================================
# VIDEO OUTPUT UTILS
# ==========================================================
def create_output_video_writer(output_path: Path, width: int, height: int, fps: float):
    candidates = [
        (".mp4", "mp4v"),
        (".avi", "XVID"),
    ]

    base_no_ext = output_path.with_suffix("")

    for ext, codec_name in candidates:
        final_path = base_no_ext.with_suffix(ext)
        fourcc = cv2.VideoWriter_fourcc(*codec_name)
        writer = cv2.VideoWriter(
            str(final_path),
            fourcc,
            fps,
            (width, height)
        )

        if writer.isOpened():
            return writer, final_path, codec_name

    return None, None, None


def draw_preprocess_overlay(frame, label_slug, mode_used, frame_idx):
    out = frame.copy()

    lines = [
        f"label: {label_slug}",
        f"mode: {mode_used}",
        f"frame: {frame_idx}",
    ]

    x, y = 10, 25

    for line in lines:
        cv2.putText(
            out,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
        y += 28

    return out


# ==========================================================
# FEATURE EXTRACTION
# ==========================================================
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
        ref.z
    )

    if scale <= SCALE_EPS:
        return None

    feat = []

    for lm in landmarks:
        feat.extend([
            float((lm.x - wrist.x) / scale),
            float((lm.y - wrist.y) / scale),
            float((lm.z - wrist.z) / scale),
        ])

    return feat if len(feat) == 63 else None


def extract_arm_pose_3d(pose_landmarks, side="left"):
    if pose_landmarks is None or pose_landmarks.landmark is None:
        return [0.0] * 9

    lms = pose_landmarks.landmark
    idxs = [11, 13, 15] if side == "left" else [12, 14, 16]
    pts = [lms[i] for i in idxs]

    shoulder = pts[0]
    elbow = pts[1]

    scale = distance3_xyz(
        shoulder.x,
        shoulder.y,
        shoulder.z,
        elbow.x,
        elbow.y,
        elbow.z
    )

    if scale <= SCALE_EPS:
        return [0.0] * 9

    feat = []

    for p in pts:
        feat.extend([
            float((p.x - shoulder.x) / scale),
            float((p.y - shoulder.y) / scale),
            float((p.z - shoulder.z) / scale),
        ])

    return feat if len(feat) == 9 else [0.0] * 9


def build_frame_feature_from_holistic(result):
    left_present = 1.0 if result.left_hand_landmarks is not None else 0.0
    right_present = 1.0 if result.right_hand_landmarks is not None else 0.0

    left_hand_pose = (
        extract_hand_pose_3d(result.left_hand_landmarks)
        if result.left_hand_landmarks is not None else None
    )

    right_hand_pose = (
        extract_hand_pose_3d(result.right_hand_landmarks)
        if result.right_hand_landmarks is not None else None
    )

    left_hand_pose = left_hand_pose if left_hand_pose is not None else [0.0] * LEFT_HAND_DIM
    right_hand_pose = right_hand_pose if right_hand_pose is not None else [0.0] * RIGHT_HAND_DIM

    left_arm_pose = extract_arm_pose_3d(
        result.pose_landmarks,
        side="left"
    )

    right_arm_pose = extract_arm_pose_3d(
        result.pose_landmarks,
        side="right"
    )

    feature = (
        left_hand_pose +
        right_hand_pose +
        left_arm_pose +
        right_arm_pose +
        [left_present, right_present]
    )

    stats = {
        "left_present": left_present,
        "right_present": right_present,
    }

    return feature, stats


# ==========================================================
# DETECT WITH FALLBACK
# ==========================================================
def detect_holistic_with_fallback(frame, holistic_detector):
    quality = assess_frame_quality(frame)

    if TRY_ORIGINAL_FIRST:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = holistic_detector.process(rgb)

        has_any_hand = (
            result.left_hand_landmarks is not None or
            result.right_hand_landmarks is not None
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


# ==========================================================
# PROCESS SINGLE VIDEO
# ==========================================================
def process_video_to_sequence(video_path, holistic_detector, video_id, label_slug):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if source_fps is None or source_fps <= 0:
        source_fps = 30.0

    next_sample_time = 0.0
    raw_frame_index = 0

    features_all = []
    frame_count = 0

    left_count = 0
    right_count = 0
    both_count = 0
    any_hand_count = 0

    blur_scores = []
    brightness_scores = []
    highlight_ratios = []

    preprocess_mode_counter = {
        "original": 0,
        "preprocessed": 0,
    }

    video_writer = None
    processed_video_path = None
    processed_video_status = "not_saved"

    safe_label_slug = slugify_label(label_slug)
    label_video_dir = PROCESSED_VIDEO_DIR / safe_label_slug
    label_video_dir.mkdir(parents=True, exist_ok=True)

    processed_video_target = (
        label_video_dir /
        f"{video_id:06d}_{safe_label_slug}_preprocessed.mp4"
    )

    while True:
        ret, frame = cap.read()

        if not ret or frame is None:
            break

        raw_frame_index += 1
        current_time_sec = (raw_frame_index - 1) / source_fps

        if current_time_sec + 1e-9 < next_sample_time:
            continue

        next_sample_time += FRAME_INTERVAL_SEC
        frame_count += 1

        result_obj, quality, mode_used, frame_used = detect_holistic_with_fallback(
            frame,
            holistic_detector
        )

        preprocess_mode_counter[mode_used] = (
            preprocess_mode_counter.get(mode_used, 0) + 1
        )

        blur_scores.append(quality["blur_score"])
        brightness_scores.append(quality["brightness_mean"])
        highlight_ratios.append(quality["highlight_ratio"])

        feature, stats = build_frame_feature_from_holistic(result_obj)
        features_all.append(feature)

        if stats["left_present"] > 0.5:
            left_count += 1

        if stats["right_present"] > 0.5:
            right_count += 1

        if stats["left_present"] > 0.5 and stats["right_present"] > 0.5:
            both_count += 1

        if stats["left_present"] > 0.5 or stats["right_present"] > 0.5:
            any_hand_count += 1

        if SAVE_PROCESSED_VIDEO and video_writer is None:
            h0, w0 = frame_used.shape[:2]

            video_writer, processed_video_path, _ = create_output_video_writer(
                processed_video_target,
                width=w0,
                height=h0,
                fps=PROCESSED_VIDEO_FPS
            )

            processed_video_status = (
                "ok" if video_writer is not None
                else "failed_to_open_writer"
            )

        if SAVE_PROCESSED_VIDEO and video_writer is not None:
            vis_frame = frame_used

            if SAVE_OVERLAY_ON_PROCESSED_VIDEO:
                vis_frame = draw_preprocess_overlay(
                    frame_used,
                    label_slug=safe_label_slug,
                    mode_used=mode_used,
                    frame_idx=frame_count
                )

            video_writer.write(vis_frame)

    cap.release()

    if video_writer is not None:
        video_writer.release()

    if frame_count < MIN_VALID_FRAMES_TO_KEEP or len(features_all) == 0:
        raise RuntimeError(f"Video không đủ frame hợp lệ: {video_path}")

    seq_arr = np.asarray(features_all, dtype=np.float32)

    if seq_arr.ndim != 2 or seq_arr.shape[1] != FRAME_FEAT_DIM:
        raise RuntimeError(
            f"Feature sai shape: {seq_arr.shape}, "
            f"mong đợi (*, {FRAME_FEAT_DIM})"
        )

    orig_seq_len = int(seq_arr.shape[0])

    meta = {
        "video_frame_count": frame_count,
        "orig_seq_len": orig_seq_len,
        "sampled_frames": orig_seq_len,
        "left_presence_ratio": left_count / max(frame_count, 1),
        "right_presence_ratio": right_count / max(frame_count, 1),
        "both_hands_ratio": both_count / max(frame_count, 1),
        "any_hand_ratio": any_hand_count / max(frame_count, 1),
        "blur_avg": float(np.mean(blur_scores)) if blur_scores else 0.0,
        "brightness_avg": float(np.mean(brightness_scores)) if brightness_scores else 0.0,
        "highlight_ratio_avg": float(np.mean(highlight_ratios)) if highlight_ratios else 0.0,
        "short_video_flag": 0,
        "preprocess_original_ratio": preprocess_mode_counter["original"] / max(frame_count, 1),
        "preprocess_fallback_ratio": preprocess_mode_counter["preprocessed"] / max(frame_count, 1),
    }

    return seq_arr, meta, processed_video_path, processed_video_status


# ==========================================================
# MAIN
# ==========================================================
def main():
    ensure_dirs()
    ensure_manifest_header_strict()

    db_rows, source_csv_path = load_database_rows()
    label_map = load_label_map()
    mp_holistic = mp.solutions.holistic

    print(f"=== {APP_NAME} ===")
    print(f"Source CSV : {source_csv_path.resolve()}")
    print(f"Label map  : {LABEL_MAP_PATH.resolve()}")
    print(f"Output dir : {PROCESSED_DIR.resolve()}")
    print("[DEBUG] label_map biết ơn =", label_map.get("biết ơn"))
    print("[DEBUG] label_map bạn =", label_map.get("bạn"))
    print("Bắt đầu preprocess...\n")

    total_rows = 0
    processed_ok = 0
    processed_fail = 0
    skipped = 0

    summary_per_label = {}
    summary_per_label_id = {}

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=MIN_DET_CONF,
        min_tracking_confidence=MIN_TRK_CONF,
    ) as holistic_detector:

        for row in db_rows:
            total_rows += 1

            valid = safe_int(row.get("valid", 1), default=1)

            if valid != 1:
                skipped += 1
                continue

            video_id = safe_int(row.get("video_id", -1), default=-1)

            split = (
                str(row.get("split", "unspecified")).strip().lower()
                if row.get("split") is not None
                else "unspecified"
            )

            if not split:
                split = "unspecified"

            source_relative_path_old = str(row.get("relative_path", "")).strip()
            source_full_path = resolve_source_full_path(row)
            actual_source_relative_path = source_relative_to_root(
                source_full_path,
                fallback=source_relative_path_old
            )

            try:
                label_display, label_slug, label_id = resolve_label_from_row(
                    row,
                    label_map
                )
            except Exception as e:
                processed_fail += 1

                manifest_row = {
                    "video_id": video_id,
                    "label_display": str(row.get("label_display", "")).strip(),
                    "label_slug": str(row.get("label_slug", "")).strip(),
                    "label_id": str(row.get("label_id", "")).strip(),
                    "split": split,
                    "source_relative_path": actual_source_relative_path,
                    "source_full_path": source_full_path,
                    "feature_file": "",
                    "processed_video_file": "",
                    "processed_video_status": "not_saved",
                    "feature_shape": "",
                    "seq_len": 0,
                    "frame_feat_dim": FRAME_FEAT_DIM,
                    "video_frame_count": 0,
                    "orig_seq_len": 0,
                    "sampled_frames": 0,
                    "left_presence_ratio": 0.0,
                    "right_presence_ratio": 0.0,
                    "both_hands_ratio": 0.0,
                    "any_hand_ratio": 0.0,
                    "blur_avg": 0.0,
                    "brightness_avg": 0.0,
                    "highlight_ratio_avg": 0.0,
                    "short_video_flag": 0,
                    "preprocess_original_ratio": 0.0,
                    "preprocess_fallback_ratio": 0.0,
                    "status": "failed",
                    "error": f"Label resolve error: {e}",
                }

                append_manifest_row(manifest_row)

                print(
                    f"❌ ERROR label resolve | video_id={video_id} | "
                    f"label_display={row.get('label_display', '')} | "
                    f"label_slug={row.get('label_slug', '')} | "
                    f"label_id={row.get('label_id', '')}"
                )
                print(f"👉 Lý do: {e}")
                continue

            safe_label_slug = slugify_label(label_slug)

            feature_file_name = f"{video_id:06d}_{safe_label_slug}.npy"
            feature_path = SEQUENCE_DIR / feature_file_name

            manifest_row = {
                "video_id": video_id,
                "label_display": label_display,
                "label_slug": label_slug,
                "label_id": label_id,
                "split": split,
                "source_relative_path": actual_source_relative_path,
                "source_full_path": source_full_path,
                "feature_file": str(feature_path.relative_to(PROCESSED_DIR)).replace("\\", "/"),
                "processed_video_file": "",
                "processed_video_status": "not_saved",
                "feature_shape": "",
                "seq_len": 0,
                "frame_feat_dim": FRAME_FEAT_DIM,
                "video_frame_count": 0,
                "orig_seq_len": 0,
                "sampled_frames": 0,
                "left_presence_ratio": 0.0,
                "right_presence_ratio": 0.0,
                "both_hands_ratio": 0.0,
                "any_hand_ratio": 0.0,
                "blur_avg": 0.0,
                "brightness_avg": 0.0,
                "highlight_ratio_avg": 0.0,
                "short_video_flag": 0,
                "preprocess_original_ratio": 0.0,
                "preprocess_fallback_ratio": 0.0,
                "status": "failed",
                "error": "",
            }

            if not source_full_path:
                processed_fail += 1
                manifest_row["error"] = "Thiếu đường dẫn source_full_path / relative_path"
                append_manifest_row(manifest_row)

                print(
                    f"❌ Lỗi đường dẫn | video_id={video_id} | "
                    f"label={label_display} | path={source_relative_path_old}"
                )
                continue

            if feature_path.exists() and not OVERWRITE_EXISTING:
                skipped += 1
                manifest_row["status"] = "skipped_existing"
                manifest_row["error"] = "Feature đã tồn tại và OVERWRITE_EXISTING=False"
                append_manifest_row(manifest_row)

                print(
                    f"[SKIP] video_id={video_id} | "
                    f"label={label_display} | already processed"
                )
                continue

            try:
                seq_arr, meta, processed_video_path, processed_video_status = process_video_to_sequence(
                    source_full_path,
                    holistic_detector,
                    video_id=video_id,
                    label_slug=label_slug,
                )

                np.save(feature_path, seq_arr)

                manifest_row["feature_shape"] = str(tuple(seq_arr.shape))
                manifest_row["video_frame_count"] = meta["video_frame_count"]
                manifest_row["orig_seq_len"] = meta["orig_seq_len"]
                manifest_row["sampled_frames"] = meta["sampled_frames"]
                manifest_row["seq_len"] = meta["sampled_frames"]
                manifest_row["left_presence_ratio"] = round(meta["left_presence_ratio"], 4)
                manifest_row["right_presence_ratio"] = round(meta["right_presence_ratio"], 4)
                manifest_row["both_hands_ratio"] = round(meta["both_hands_ratio"], 4)
                manifest_row["any_hand_ratio"] = round(meta["any_hand_ratio"], 4)
                manifest_row["blur_avg"] = round(meta["blur_avg"], 4)
                manifest_row["brightness_avg"] = round(meta["brightness_avg"], 4)
                manifest_row["highlight_ratio_avg"] = round(meta["highlight_ratio_avg"], 6)
                manifest_row["short_video_flag"] = meta["short_video_flag"]
                manifest_row["preprocess_original_ratio"] = round(meta["preprocess_original_ratio"], 4)
                manifest_row["preprocess_fallback_ratio"] = round(meta["preprocess_fallback_ratio"], 4)
                manifest_row["processed_video_status"] = processed_video_status
                manifest_row["status"] = "ok"
                manifest_row["error"] = ""

                if processed_video_path is not None:
                    manifest_row["processed_video_file"] = str(
                        processed_video_path.relative_to(PROCESSED_DIR)
                    ).replace("\\", "/")

                processed_ok += 1
                summary_per_label[label_display] = summary_per_label.get(label_display, 0) + 1
                summary_per_label_id[str(label_id)] = summary_per_label_id.get(str(label_id), 0) + 1

                print(
                    f"[OK] video_id={video_id} | "
                    f"label={label_display} | id={label_id} | "
                    f"slug={label_slug} | feature={feature_file_name} | "
                    f"shape={seq_arr.shape}"
                )

            except Exception as e:
                manifest_row["status"] = "failed"
                manifest_row["error"] = str(e)
                processed_fail += 1

                print(
                    f"❌ ERROR processing video | video_id={video_id} | "
                    f"label={label_display} | path={source_full_path}"
                )
                print(f"👉 Lý do: {e}")

            append_manifest_row(manifest_row)

    summary = {
        "source_csv": str(source_csv_path.resolve()),
        "label_map_path": str(LABEL_MAP_PATH.resolve()),
        "processed_dir": str(PROCESSED_DIR.resolve()),
        "sequence_dir": str(SEQUENCE_DIR.resolve()),
        "processed_video_dir": str(PROCESSED_VIDEO_DIR.resolve()),
        "manifest_path": str(MANIFEST_PATH.resolve()),
        "summary_path": str(SUMMARY_PATH.resolve()),
        "target_fps": TARGET_FPS,
        "variable_length": True,
        "frame_feat_dim": FRAME_FEAT_DIM,
        "feature_format_per_frame": {
            "left_hand_xyz": LEFT_HAND_DIM,
            "right_hand_xyz": RIGHT_HAND_DIM,
            "left_arm_xyz": LEFT_ARM_DIM,
            "right_arm_xyz": RIGHT_ARM_DIM,
            "presence_flags": PRESENCE_DIM,
            "total": FRAME_FEAT_DIM,
        },
        "total_rows_in_database": total_rows,
        "processed_ok": processed_ok,
        "processed_fail": processed_fail,
        "skipped": skipped,
        "per_label_processed_ok": summary_per_label,
        "per_label_id_processed_ok": summary_per_label_id,
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8-sig") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n===== PREPROCESS DONE =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()