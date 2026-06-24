import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk


# ==========================================================
# REALTIME SIGN PREDICTION GUI - LABEL_ID VERSION - OPTIMIZED
# ==========================================================
# Dùng với model train no-val mới:
#   - D:\TESTTT\5\lstm\best_model.pt
#   - D:\TESTTT\5\gru\best_gru_model.pt
#
# Checkpoint cần có:
#   label_to_idx
#   idx_to_label
#   idx_to_label_id
#   idx_to_label_info
#   label_id_to_display
#
# Feature realtime phải giống preprocess:
#   frame feature shape = 146
#   left_hand_xyz  = 63
#   right_hand_xyz = 63
#   left_arm_xyz   = 9
#   right_arm_xyz  = 9
#   presence       = 2


# ==========================================================
# CONFIG
# ==========================================================
DATA_ROOT = Path(r"D:\TESTTT\2")
PROCESSED_DIR = DATA_ROOT / "processed_arm_xyz_10fps_var"

MODEL_OPTIONS = {
    "BiLSTM": {
        "model_dir": Path(r"D:\TESTTT\5\lstm"),
        "best_model": "best_model.pt",
    },
    "BiGRU": {
        "model_dir": Path(r"D:\TESTTT\5\gru"),
        "best_model": "best_gru_model.pt",
    },
}

DEFAULT_MODEL = "BiGRU"

CAMERA_INDEX = 0
USE_DSHOW = True
MIRROR_DISPLAY = True
SHOW_LANDMARKS = True

WINDOW_TITLE = "Realtime Sign Prediction GUI - ARM+HAND XYZ 10FPS Variable"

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

MIN_DET_CONF = 0.5
MIN_TRK_CONF = 0.5

# Adaptive preprocess - nên giống file 02_preprocess
USE_ADAPTIVE_PREPROCESS = True
TRY_ORIGINAL_FIRST = True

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

# UI
MAX_EVENTS = 18
PREVIEW_W = 960
PREVIEW_H = 540

# ==========================================================
# REALTIME SEGMENTATION CONFIG
# ==========================================================
MOTION_START_THRESHOLD = 0.012
MOTION_END_THRESHOLD = 0.010
STILL_FRAMES_TO_END = 6
MOTION_SMOOTH_ALPHA = 0.35

MIN_SEGMENT_FEATURES = 8
MAX_SEGMENT_FEATURES = 40

SEGMENT_CONF_THRESHOLD = 0.55

# Tối ưu chống bắt nhầm
START_CONFIRM_FRAMES = 2
REQUIRE_HAND_TO_START = True
END_ON_NO_HAND = True
MIN_SEGMENT_HAND_RATIO = 0.25
MIN_TOP1_TOP2_MARGIN = 0.08

TOKEN_COOLDOWN_SEC = 1.0
IGNORE_SAME_TOKEN_SEC = 2.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================================
# MODEL DEFINITIONS
# ==========================================================
class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_size,
        num_layers,
        num_classes,
        dropout=0.3,
        bidirectional=True,
    ):
        super().__init__()

        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        out_dim = hidden_size * self.num_directions

        self.head = nn.Sequential(
            nn.Linear(out_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        _, (h_n, _) = self.lstm(packed)

        if self.bidirectional:
            last_out = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            last_out = h_n[-1]

        return self.head(last_out)


class BiGRUClassifier(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_size,
        num_layers,
        num_classes,
        dropout=0.3,
        bidirectional=True,
    ):
        super().__init__()

        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        out_dim = hidden_size * self.num_directions

        self.head = nn.Sequential(
            nn.Linear(out_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        _, h_n = self.gru(packed)

        if self.bidirectional:
            last_out = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            last_out = h_n[-1]

        return self.head(last_out)


# ==========================================================
# IMAGE QUALITY + PREPROCESS
# ==========================================================
def assess_frame_quality(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    return {
        "brightness_mean": float(np.mean(gray)),
        "brightness_std": float(np.std(gray)),
        "blur_score": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "highlight_ratio": float(np.mean(gray >= HIGHLIGHT_THRESHOLD)),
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
    return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)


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

    return cv2.addWeighted(
        frame,
        1.0 + amount,
        blurred,
        -amount,
        0
    )


def preprocess_frame_adaptive(frame):
    quality = assess_frame_quality(frame)

    out = light_denoise(frame.copy())

    brightness_mean = quality["brightness_mean"]
    brightness_std = quality["brightness_std"]
    blur_score = quality["blur_score"]
    highlight_ratio = quality["highlight_ratio"]

    if brightness_mean < DARK_THRESHOLD:
        out = gamma_correction(out, gamma=1.25)
        out = apply_clahe_bgr(out, clip=CLAHE_CLIP, tile_grid_size=CLAHE_GRID)

    elif brightness_mean > BRIGHT_THRESHOLD or highlight_ratio > HIGHLIGHT_RATIO_THRESHOLD:
        out = apply_clahe_bgr(out, clip=1.8, tile_grid_size=CLAHE_GRID)

    elif brightness_std < 45:
        out = apply_clahe_bgr(out, clip=1.5, tile_grid_size=CLAHE_GRID)

    if blur_score < BLUR_THRESHOLD:
        out = unsharp_mask(
            out,
            sigma=UNSHARP_SIGMA,
            amount=UNSHARP_AMOUNT
        )

    return out, quality


# ==========================================================
# FEATURE EXTRACTION
# ==========================================================
def distance3_xyz(ax, ay, az, bx, by, bz):
    return math.sqrt(
        (ax - bx) ** 2 +
        (ay - by) ** 2 +
        (az - bz) ** 2
    )


def extract_hand_pose_3d(hand_lms):
    if hand_lms is None or hand_lms.landmark is None:
        return None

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

    left_hand = (
        extract_hand_pose_3d(result.left_hand_landmarks)
        if result.left_hand_landmarks is not None
        else None
    )

    right_hand = (
        extract_hand_pose_3d(result.right_hand_landmarks)
        if result.right_hand_landmarks is not None
        else None
    )

    left_hand = left_hand if left_hand is not None else [0.0] * LEFT_HAND_DIM
    right_hand = right_hand if right_hand is not None else [0.0] * RIGHT_HAND_DIM

    left_arm = extract_arm_pose_3d(result.pose_landmarks, side="left")
    right_arm = extract_arm_pose_3d(result.pose_landmarks, side="right")

    feature = (
        left_hand +
        right_hand +
        left_arm +
        right_arm +
        [left_present, right_present]
    )

    if len(feature) != FRAME_FEAT_DIM:
        return [0.0] * FRAME_FEAT_DIM, {
            "left_present": 0.0,
            "right_present": 0.0,
        }

    return feature, {
        "left_present": left_present,
        "right_present": right_present,
    }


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
            return result, quality, "original", frame, result

    if USE_ADAPTIVE_PREPROCESS:
        proc_frame, quality2 = preprocess_frame_adaptive(frame)
        rgb2 = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB)
        result2 = holistic_detector.process(rgb2)
        return result2, quality2, "preprocessed", proc_frame, result2

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = holistic_detector.process(rgb)

    return result, quality, "original", frame, result


# ==========================================================
# SEGMENT HELPERS
# ==========================================================
def frame_has_any_hand(frame_feature):
    if frame_feature is None:
        return False

    if len(frame_feature) < 2:
        return False

    left_present = float(frame_feature[-2])
    right_present = float(frame_feature[-1])

    return left_present > 0.5 or right_present > 0.5


def segment_hand_presence_ratio(segment_buffer):
    if not segment_buffer:
        return 0.0

    count = 0

    for feat in segment_buffer:
        if frame_has_any_hand(feat):
            count += 1

    return count / max(len(segment_buffer), 1)


# ==========================================================
# MODEL LOAD / PREDICT
# ==========================================================
def normalize_idx_dict(d):
    out = {}

    if not isinstance(d, dict):
        return out

    for k, v in d.items():
        try:
            out[int(k)] = v
        except Exception:
            pass

    return out


def normalize_label_to_idx(d):
    out = {}

    if not isinstance(d, dict):
        return out

    for k, v in d.items():
        try:
            out[str(k)] = int(v)
        except Exception:
            pass

    return out


def load_checkpoint(path):
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy model: {path}")

    ckpt = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False
    )

    config = ckpt.get("config", {})

    label_to_idx = normalize_label_to_idx(ckpt.get("label_to_idx", {}))
    idx_to_label = normalize_idx_dict(ckpt.get("idx_to_label", {}))
    idx_to_label_id = normalize_idx_dict(ckpt.get("idx_to_label_id", {}))
    idx_to_label_info = normalize_idx_dict(ckpt.get("idx_to_label_info", {}))
    label_id_to_display = ckpt.get("label_id_to_display", {}) or {}

    if not label_to_idx:
        raise RuntimeError("Checkpoint không có label_to_idx")

    if not idx_to_label:
        for label_key, idx in label_to_idx.items():
            idx_to_label[int(idx)] = str(label_key)

    fixed_idx_to_label = {}

    for idx, label in idx_to_label.items():
        label_name = str(label)

        info = idx_to_label_info.get(idx, {})

        if isinstance(info, dict) and info.get("label_display"):
            label_name = str(info.get("label_display"))

        elif idx in idx_to_label_id:
            label_id = str(idx_to_label_id[idx])

            if label_id in label_id_to_display:
                label_name = str(label_id_to_display[label_id])

        fixed_idx_to_label[int(idx)] = label_name

    idx_to_label = fixed_idx_to_label

    input_dim = int(config.get("input_dim", FRAME_FEAT_DIM))
    hidden_size = int(config.get("hidden_size", 128))
    num_layers = int(config.get("num_layers", 2))
    dropout = float(config.get("dropout", 0.3))
    bidirectional = bool(config.get("bidirectional", True))
    num_classes = int(config.get("num_classes", len(label_to_idx)))
    model_type = config.get("model_type", "BiLSTM")

    if model_type == "BiGRU":
        model = BiGRUClassifier(
            input_dim,
            hidden_size,
            num_layers,
            num_classes,
            dropout,
            bidirectional
        ).to(DEVICE)

    else:
        model = BiLSTMClassifier(
            input_dim,
            hidden_size,
            num_layers,
            num_classes,
            dropout,
            bidirectional
        ).to(DEVICE)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    return (
        model,
        label_to_idx,
        idx_to_label,
        idx_to_label_info,
        idx_to_label_id,
        input_dim,
        model_type,
    )


def get_label_name(pred_idx, idx_to_label, idx_to_label_info=None):
    if idx_to_label_info and pred_idx in idx_to_label_info:
        item = idx_to_label_info[pred_idx]

        if isinstance(item, dict) and item.get("label_display"):
            return str(item.get("label_display"))

    return str(idx_to_label.get(pred_idx, pred_idx))


def predict_sequence(model, seq_arr, idx_to_label, idx_to_label_info=None):
    if seq_arr.ndim != 2 or seq_arr.shape[1] != FRAME_FEAT_DIM:
        raise RuntimeError(
            f"Realtime sequence sai shape: {seq_arr.shape}, "
            f"mong đợi (*, {FRAME_FEAT_DIM})"
        )

    x = torch.from_numpy(seq_arr[None, :, :]).float().to(DEVICE)

    lengths = torch.tensor(
        [seq_arr.shape[0]],
        dtype=torch.long
    ).to(DEVICE)

    with torch.inference_mode():
        logits = model(x, lengths)
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_score = float(probs[pred_idx])
    pred_label = get_label_name(pred_idx, idx_to_label, idx_to_label_info)

    probs_dict = {}

    for i, p in enumerate(probs):
        label_name = get_label_name(i, idx_to_label, idx_to_label_info)
        probs_dict[label_name] = float(p)

    top3 = sorted(
        probs_dict.items(),
        key=lambda x: x[1],
        reverse=True
    )[:3]

    return pred_label, pred_score, probs_dict, top3


# ==========================================================
# GUI APP
# ==========================================================
class RealtimePredictGUI:
    def __init__(self, root):
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1500x920")
        self.root.minsize(1240, 780)

        self.model_name = DEFAULT_MODEL
        self.load_model_by_name(self.model_name)

        self.recent_events = deque(maxlen=MAX_EVENTS)

        self.tokens = []
        self.last_token_time = 0.0
        self.last_token_label = None

        self.feature_buffer = deque(maxlen=MAX_SEGMENT_FEATURES)
        self.segment_buffer = []

        self.prev_feature = None
        self.is_collecting_segment = False
        self.still_frame_count = 0
        self.start_confirm_count = 0
        self.last_feature_sample_time = 0.0

        self.pred_raw = None
        self.pred_final = None

        self.probs_dict = {}
        self.top3 = []

        self.mode_used = "original"

        self.current_action_text = "(chưa có)"
        self.current_action_score = 0.0

        self.motion_value = 0.0
        self.motion_smooth = 0.0

        self.is_recording = False
        self.is_paused = False

        self.source_mode = "camera"
        self.video_ended = False
        self.video_fps = 30
        self.current_video_path = ""

        self.photo = None

        self.mp_holistic = mp.solutions.holistic
        self.mp_draw = mp.solutions.drawing_utils

        self.holistic_detector = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=MIN_DET_CONF,
            min_tracking_confidence=MIN_TRK_CONF,
        )

        self.cap = None

        self.open_camera(init=True)
        self.build_gui()

        self.add_event("✅ Realtime sẵn sàng - motion segmentation optimized")
        self.add_event(f"🧠 Model: {self.model_name}")

        self.update_status()
        self.update_loop()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind("<Escape>", lambda e: self.on_close())

    # ------------------------------------------------------
    # Model
    # ------------------------------------------------------
    def load_model_by_name(self, model_name):
        cfg = MODEL_OPTIONS[model_name]
        path = cfg["model_dir"] / cfg["best_model"]

        (
            self.model,
            self.label_to_idx,
            self.idx_to_label,
            self.idx_to_label_info,
            self.idx_to_label_id,
            self.model_input_dim,
            self.loaded_model_type,
        ) = load_checkpoint(path)

        if self.model_input_dim != FRAME_FEAT_DIM:
            raise RuntimeError(
                f"Input dim model={self.model_input_dim}, "
                f"realtime={FRAME_FEAT_DIM}"
            )

        self.model_name = model_name

    def reload_model(self):
        model_name = self.model_choice.get()

        try:
            self.load_model_by_name(model_name)
            self.reset_runtime_state(clear_tokens=False)
            self.add_event(f"🔄 Đã load model: {model_name}")
            self.footer_var.set(f"Model: {self.model_name} | Device: {DEVICE}")

        except Exception as e:
            messagebox.showerror("Lỗi load model", str(e))
            self.add_event(f"❌ Lỗi load model: {e}")

    # ------------------------------------------------------
    # GUI
    # ------------------------------------------------------
    def build_gui(self):
        style = ttk.Style()

        try:
            style.theme_use("clam")
        except Exception:
            pass

        top = ttk.Frame(self.root, padding=10)
        top.pack(side="top", fill="x")

        ttk.Button(top, text="Mở Video", command=self.open_video_file).pack(side="left", padx=4)
        ttk.Button(top, text="Mở Camera", command=self.open_camera).pack(side="left", padx=4)
        ttk.Button(top, text="Pause/Resume", command=self.toggle_pause).pack(side="left", padx=4)
        ttk.Button(top, text="Bắt đầu ghi", command=self.start_recording).pack(side="left", padx=4)
        ttk.Button(top, text="Dừng ghi", command=self.stop_recording).pack(side="left", padx=4)
        ttk.Button(top, text="Xóa câu", command=self.clear_sentence).pack(side="left", padx=4)
        ttk.Button(top, text="Xóa từ cuối", command=self.remove_last_token).pack(side="left", padx=4)
        ttk.Button(top, text="Thoát", command=self.on_close).pack(side="right", padx=4)

        model_frame = ttk.Frame(self.root, padding=5)
        model_frame.pack(side="top", fill="x")

        ttk.Label(model_frame, text="Chọn model:").pack(side="left")

        self.model_choice = tk.StringVar(value=self.model_name)

        self.model_dropdown = ttk.Combobox(
            model_frame,
            textvariable=self.model_choice,
            values=list(MODEL_OPTIONS.keys()),
            state="readonly",
            width=10,
        )

        self.model_dropdown.pack(side="left", padx=5)

        ttk.Button(
            model_frame,
            text="Load Model",
            command=self.reload_model
        ).pack(side="left", padx=5)

        main = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        main.pack(fill="both", expand=True)

        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(0, weight=1)

        left_frame = ttk.LabelFrame(
            main,
            text="Camera / Video Preview",
            padding=8
        )

        left_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 8),
            pady=8
        )

        self.preview_label = ttk.Label(left_frame)
        self.preview_label.pack(fill="both", expand=True)

        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew", pady=8)

        right.columnconfigure(0, weight=1)
        right.rowconfigure(3, weight=1)
        right.rowconfigure(5, weight=1)

        action_box = ttk.LabelFrame(right, text="Hành động hiện tại", padding=8)
        action_box.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        self.action_var = tk.StringVar(value="(chưa có)")
        self.score_var = tk.StringVar(value="Confidence: 0.000")

        ttk.Label(
            action_box,
            textvariable=self.action_var,
            font=("Segoe UI", 28, "bold"),
            foreground="#0a7d00"
        ).pack(anchor="w")

        ttk.Label(
            action_box,
            textvariable=self.score_var,
            font=("Segoe UI", 10)
        ).pack(anchor="w", pady=(4, 0))

        sentence_box = ttk.LabelFrame(right, text="Câu / đoạn văn đang tạo", padding=8)
        sentence_box.grid(row=1, column=0, sticky="nsew", pady=(0, 8))

        self.sentence_text = tk.Text(
            sentence_box,
            height=5,
            wrap="word",
            font=("Segoe UI", 12)
        )

        self.sentence_text.pack(side="left", fill="both", expand=True)

        sentence_scroll = ttk.Scrollbar(
            sentence_box,
            orient="vertical",
            command=self.sentence_text.yview
        )

        sentence_scroll.pack(side="right", fill="y")
        self.sentence_text.configure(yscrollcommand=sentence_scroll.set)

        status_box = ttk.LabelFrame(right, text="Trạng thái hệ thống", padding=8)
        status_box.grid(row=2, column=0, sticky="ew", pady=(0, 8))

        self.status_var = tk.StringVar(value="")

        ttk.Label(
            status_box,
            textvariable=self.status_var,
            justify="left",
            font=("Segoe UI", 10)
        ).pack(anchor="w")

        event_box = ttk.LabelFrame(right, text="Nhật ký sự kiện", padding=8)
        event_box.grid(row=3, column=0, sticky="nsew", pady=(0, 8))

        self.event_listbox = tk.Listbox(
            event_box,
            height=10,
            font=("Consolas", 10)
        )

        self.event_listbox.pack(side="left", fill="both", expand=True)

        event_scroll = ttk.Scrollbar(
            event_box,
            orient="vertical",
            command=self.event_listbox.yview
        )

        event_scroll.pack(side="right", fill="y")
        self.event_listbox.configure(yscrollcommand=event_scroll.set)

        token_box = ttk.LabelFrame(right, text="Danh sách từ đã ghi", padding=8)
        token_box.grid(row=5, column=0, sticky="nsew", pady=(0, 8))

        self.action_listbox = tk.Listbox(
            token_box,
            height=8,
            font=("Consolas", 10)
        )

        self.action_listbox.pack(side="left", fill="both", expand=True)

        token_scroll = ttk.Scrollbar(
            token_box,
            orient="vertical",
            command=self.action_listbox.yview
        )

        token_scroll.pack(side="right", fill="y")
        self.action_listbox.configure(yscrollcommand=token_scroll.set)

        bottom = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        bottom.pack(side="bottom", fill="x")

        self.footer_var = tk.StringVar(
            value=f"Model: {self.model_name} | Device: {DEVICE}"
        )

        ttk.Label(
            bottom,
            textvariable=self.footer_var,
            font=("Segoe UI", 9)
        ).pack(anchor="w")

    # ------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------
    def add_event(self, msg):
        ts = time.strftime("%H:%M:%S")
        self.recent_events.appendleft(f"[{ts}] {msg}")

        if hasattr(self, "event_listbox"):
            self.event_listbox.delete(0, tk.END)

            for item in self.recent_events:
                self.event_listbox.insert(tk.END, item)

    def refresh_sentence_display(self):
        self.sentence_text.delete("1.0", tk.END)
        self.sentence_text.insert(tk.END, " ".join(self.tokens))

    def refresh_token_list(self):
        self.action_listbox.delete(0, tk.END)

        for i, token in enumerate(self.tokens, start=1):
            self.action_listbox.insert(tk.END, f"{i:02d}. {token}")

    def append_token(self, label, score):
        now = time.time()

        if now - self.last_token_time < TOKEN_COOLDOWN_SEC:
            return

        if (
            len(self.tokens) > 0
            and self.tokens[-1] == label
            and now - self.last_token_time < IGNORE_SAME_TOKEN_SEC
        ):
            self.add_event(f"⏭️ Bỏ qua từ lặp quá gần: {label}")
            return

        self.tokens.append(label)
        self.last_token_time = now
        self.last_token_label = label

        self.refresh_sentence_display()
        self.refresh_token_list()

        self.add_event(f"🟢 Đã thêm từ: {label} ({score:.2f})")

    def clear_sentence(self):
        self.tokens = []
        self.last_token_label = None
        self.last_token_time = 0.0

        self.refresh_sentence_display()
        self.refresh_token_list()

        self.add_event("🧹 Đã xóa câu")

    def remove_last_token(self):
        if not self.tokens:
            self.add_event("ℹ️ Không có từ nào để xóa")
            return

        removed = self.tokens.pop()
        self.last_token_label = self.tokens[-1] if self.tokens else None

        self.refresh_sentence_display()
        self.refresh_token_list()

        self.add_event(f"↩️ Đã xóa từ cuối: {removed}")

    # ------------------------------------------------------
    # Runtime state
    # ------------------------------------------------------
    def start_recording(self):
        self.is_recording = True
        self.reset_segment_state()
        self.add_event("🔴 Bắt đầu ghi câu")
        self.update_status()

    def stop_recording(self):
        self.is_recording = False
        self.add_event("⏹️ Dừng ghi câu")
        self.update_status()

    def reset_segment_state(self):
        self.feature_buffer.clear()
        self.segment_buffer = []
        self.prev_feature = None

        self.is_collecting_segment = False
        self.still_frame_count = 0
        self.start_confirm_count = 0
        self.last_feature_sample_time = 0.0

        self.pred_raw = None
        self.pred_final = None

        self.probs_dict = {}
        self.top3 = []

        self.motion_value = 0.0
        self.motion_smooth = 0.0

        self.current_action_text = "(chưa có)"
        self.current_action_score = 0.0

    def reset_runtime_state(self, clear_tokens=False):
        self.reset_segment_state()
        self.video_ended = False

        if clear_tokens:
            self.tokens = []
            self.last_token_label = None
            self.last_token_time = 0.0

            if hasattr(self, "sentence_text"):
                self.refresh_sentence_display()

            if hasattr(self, "action_listbox"):
                self.refresh_token_list()

    # ------------------------------------------------------
    # Motion segmentation
    # ------------------------------------------------------
    def compute_feature_motion(self, prev_feature, curr_feature):
        if prev_feature is None or curr_feature is None:
            return 0.0

        prev_arr = np.asarray(prev_feature, dtype=np.float32)
        curr_arr = np.asarray(curr_feature, dtype=np.float32)

        return float(np.mean(np.abs(curr_arr - prev_arr)))

    def process_motion_segment(self, frame_feature):
        motion = self.compute_feature_motion(
            self.prev_feature,
            frame_feature
        )

        self.prev_feature = frame_feature

        self.motion_smooth = (
            MOTION_SMOOTH_ALPHA * motion +
            (1.0 - MOTION_SMOOTH_ALPHA) * self.motion_smooth
        )

        self.motion_value = self.motion_smooth
        has_hand = frame_has_any_hand(frame_feature)

        # IDLE -> START
        if not self.is_collecting_segment:
            self.current_action_text = "(chờ ký hiệu...)"
            self.current_action_score = 0.0

            can_start_by_motion = self.motion_smooth >= MOTION_START_THRESHOLD
            can_start_by_hand = has_hand if REQUIRE_HAND_TO_START else True

            if can_start_by_motion and can_start_by_hand:
                self.start_confirm_count += 1
            else:
                self.start_confirm_count = 0

            if self.start_confirm_count >= START_CONFIRM_FRAMES:
                self.is_collecting_segment = True
                self.segment_buffer = [frame_feature]
                self.still_frame_count = 0
                self.start_confirm_count = 0

                self.pred_raw = None
                self.pred_final = None

                self.probs_dict = {}
                self.top3 = []

                self.add_event("✋ Bắt đầu thu ký hiệu")

            return

        # COLLECTING
        self.segment_buffer.append(frame_feature)

        if len(self.segment_buffer) > MAX_SEGMENT_FEATURES:
            self.segment_buffer = self.segment_buffer[-MAX_SEGMENT_FEATURES:]

        self.current_action_text = "(đang thu ký hiệu...)"
        self.current_action_score = 0.0

        low_motion = self.motion_smooth <= MOTION_END_THRESHOLD
        no_hand = not has_hand

        if low_motion or (END_ON_NO_HAND and no_hand):
            self.still_frame_count += 1
        else:
            self.still_frame_count = 0

        should_end = self.still_frame_count >= STILL_FRAMES_TO_END
        too_long = len(self.segment_buffer) >= MAX_SEGMENT_FEATURES

        if not should_end and not too_long:
            return

        if len(self.segment_buffer) < MIN_SEGMENT_FEATURES:
            self.add_event("⚠️ Bỏ qua segment quá ngắn")
            self.reset_after_segment()
            return

        hand_ratio = segment_hand_presence_ratio(self.segment_buffer)

        if hand_ratio < MIN_SEGMENT_HAND_RATIO:
            self.add_event(
                f"⚠️ Bỏ qua segment ít thấy tay: hand_ratio={hand_ratio:.2f}"
            )
            self.reset_after_segment()
            return

        seq_arr = np.asarray(
            self.segment_buffer,
            dtype=np.float32
        )

        try:
            label, score, self.probs_dict, self.top3 = predict_sequence(
                self.model,
                seq_arr,
                self.idx_to_label,
                self.idx_to_label_info,
            )

            margin = 0.0

            if len(self.top3) >= 2:
                margin = float(self.top3[0][1] - self.top3[1][1])

            confident_enough = (
                score >= SEGMENT_CONF_THRESHOLD and
                margin >= MIN_TOP1_TOP2_MARGIN
            )

            self.pred_raw = (label, score)
            self.pred_final = (label, score)

            self.current_action_text = label if confident_enough else "(chưa chắc)"
            self.current_action_score = score

            if confident_enough:
                self.add_event(
                    f"✅ Chốt ký hiệu: {label} ({score:.2f}) | "
                    f"margin={margin:.2f} | "
                    f"frames={len(self.segment_buffer)} | "
                    f"hand={hand_ratio:.2f}"
                )

                if self.is_recording:
                    self.append_token(label, score)

            else:
                self.add_event(
                    f"⚠️ Bỏ qua dự đoán yếu/mơ hồ: {label} "
                    f"score={score:.2f}, margin={margin:.2f}, hand={hand_ratio:.2f}"
                )

        except Exception as e:
            self.add_event(f"❌ Lỗi predict: {e}")

        self.reset_after_segment()

    def reset_after_segment(self):
        self.is_collecting_segment = False
        self.segment_buffer = []
        self.still_frame_count = 0
        self.start_confirm_count = 0
        self.prev_feature = None
        self.motion_smooth = 0.0
        self.motion_value = 0.0

    # ------------------------------------------------------
    # Status / Overlay
    # ------------------------------------------------------
    def update_status(self):
        rec_text = "ĐANG GHI" if self.is_recording else "CHƯA GHI"
        state = "COLLECTING" if self.is_collecting_segment else "IDLE"
        raw_text = self.pred_raw[0] if self.pred_raw else "(chưa có)"

        status = (
            f"Thiết bị: {DEVICE}\n"
            f"Model: {self.model_name}\n"
            f"Trạng thái ghi: {rec_text}\n"
            f"Segment state: {state}\n"
            f"Segment frames: {len(self.segment_buffer)} | Still: {self.still_frame_count}\n"
            f"Start confirm: {self.start_confirm_count}/{START_CONFIRM_FRAMES}\n"
            f"Motion: {self.motion_value:.5f}\n"
            f"Raw prediction: {raw_text}\n"
            f"Mode detect: {self.mode_used}\n"
            f"Số từ đã thêm: {len(self.tokens)}"
        )

        self.status_var.set(status)

    def draw_overlay(self, frame):
        display = frame.copy()

        lines = [
            f"Action: {self.current_action_text} ({self.current_action_score:.3f})",
            f"State: {'COLLECTING' if self.is_collecting_segment else 'IDLE'}",
            f"Segment: {len(self.segment_buffer)} frames | Still: {self.still_frame_count}",
            f"StartConfirm: {self.start_confirm_count}/{START_CONFIRM_FRAMES}",
            f"Motion: {self.motion_value:.5f}",
            f"Mode: {self.mode_used}",
            f"Ghi: {'ON' if self.is_recording else 'OFF'}",
            f"Tokens: {len(self.tokens)}",
        ]

        if self.top3:
            for k, v in self.top3:
                lines.append(f"{k}: {v:.3f}")

        overlay = display.copy()

        cv2.rectangle(
            overlay,
            (5, 5),
            (680, 35 + 28 * len(lines)),
            (0, 0, 0),
            -1
        )

        cv2.addWeighted(
            overlay,
            0.35,
            display,
            0.65,
            0,
            display
        )

        x, y = 10, 25

        for line in lines:
            cv2.putText(
                display,
                line,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )
            y += 28

        if self.is_recording:
            h, w = display.shape[:2]

            cv2.circle(
                display,
                (w - 30, 30),
                12,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                display,
                "REC",
                (w - 90, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

        return display

    # ------------------------------------------------------
    # Main loop
    # ------------------------------------------------------
    def update_loop(self):
        if self.is_paused:
            self.root.after(
                int(1000 / max(getattr(self, "video_fps", 30), 1)),
                self.update_loop
            )
            return

        ret, frame = self.cap.read()

        if not ret or frame is None:
            if self.source_mode == "video" and not self.video_ended:
                self.add_event("⏹️ Video đã chạy xong")
                self.video_ended = True
                self.is_recording = False

            elif self.source_mode == "camera":
                self.add_event("⚠️ Không đọc được frame từ camera")

            self.root.after(
                int(1000 / max(getattr(self, "video_fps", 30), 1)),
                self.update_loop
            )
            return

        (
            result_obj,
            _,
            self.mode_used,
            _,
            result_for_mode,
        ) = detect_holistic_with_fallback(
            frame,
            self.holistic_detector
        )

        now = time.time()

        should_sample = (
            self.last_feature_sample_time == 0.0 or
            now - self.last_feature_sample_time >= FRAME_INTERVAL_SEC
        )

        if should_sample:
            frame_feature, _ = build_frame_feature_from_holistic(result_obj)
            self.feature_buffer.append(frame_feature)
            self.last_feature_sample_time = now
            self.process_motion_segment(frame_feature)

        self.action_var.set(self.current_action_text)
        self.score_var.set(f"Confidence: {self.current_action_score:.3f}")

        self.update_status()

        display = frame.copy()

        if SHOW_LANDMARKS and result_for_mode is not None:
            if result_for_mode.pose_landmarks is not None:
                self.mp_draw.draw_landmarks(
                    display,
                    result_for_mode.pose_landmarks,
                    self.mp_holistic.POSE_CONNECTIONS
                )

            if result_for_mode.left_hand_landmarks is not None:
                self.mp_draw.draw_landmarks(
                    display,
                    result_for_mode.left_hand_landmarks,
                    self.mp_holistic.HAND_CONNECTIONS
                )

            if result_for_mode.right_hand_landmarks is not None:
                self.mp_draw.draw_landmarks(
                    display,
                    result_for_mode.right_hand_landmarks,
                    self.mp_holistic.HAND_CONNECTIONS
                )

        if MIRROR_DISPLAY:
            display = cv2.flip(display, 1)

        display = self.draw_overlay(display)

        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(rgb).resize(
            (PREVIEW_W, PREVIEW_H)
        )

        self.photo = ImageTk.PhotoImage(image=image)
        self.preview_label.configure(image=self.photo)

        self.root.after(
            int(1000 / max(getattr(self, "video_fps", 30), 1)),
            self.update_loop
        )

    # ------------------------------------------------------
    # Source control
    # ------------------------------------------------------
    def open_video_file(self):
        path = filedialog.askopenfilename(
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv"),
                ("All files", "*.*"),
            ]
        )

        if not path:
            return

        if self.cap is not None:
            self.cap.release()

        self.cap = cv2.VideoCapture(path)

        if not self.cap.isOpened():
            self.add_event("❌ Không mở được video")
            return

        self.source_mode = "video"
        self.current_video_path = path

        self.video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30

        if self.video_fps <= 0:
            self.video_fps = 30

        self.reset_runtime_state(clear_tokens=True)

        self.is_recording = True
        self.is_paused = False

        self.add_event(f"🎬 Đang chạy video: {path}")
        self.add_event("🔴 Auto bật ghi cho video")

    def open_camera(self, init=False):
        if self.cap is not None:
            self.cap.release()

        if USE_DSHOW:
            self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(CAMERA_INDEX)
        else:
            self.cap = cv2.VideoCapture(CAMERA_INDEX)

        if not self.cap.isOpened():
            if not init:
                self.add_event("❌ Không mở được camera")
            return

        self.source_mode = "camera"
        self.video_fps = 30
        self.current_video_path = ""

        self.reset_runtime_state(clear_tokens=False)

        self.is_recording = False
        self.is_paused = False

        if not init:
            self.add_event("📷 Đã chuyển về camera")

    def toggle_pause(self):
        self.is_paused = not self.is_paused

        self.add_event(
            "⏸️ Đã tạm dừng"
            if self.is_paused
            else "▶️ Tiếp tục chạy"
        )

    def on_close(self):
        try:
            if self.holistic_detector is not None:
                self.holistic_detector.close()
        except Exception:
            pass

        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass

        self.root.destroy()


# ==========================================================
# MAIN
# ==========================================================
def main():
    root = tk.Tk()
    app = RealtimePredictGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()