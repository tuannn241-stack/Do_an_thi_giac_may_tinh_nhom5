
import cv2
import numpy as np
import torch
import time
from collections import deque


from mediapipe.python.solutions import holistic as mp_holistic
from .config import (
    DEVICE,
    MODEL_OPTIONS,
    FRAME_FEAT_DIM,
    FRAME_INTERVAL_SEC,
    MIN_DET_CONF,
    MIN_TRK_CONF,
)

from .models import BiLSTMClassifier, BiGRUClassifier
from .feature_extraction import (
    detect_holistic_with_fallback,
    build_frame_feature_from_holistic,
)


_MODEL_CACHE = {}


def load_model(model_type="BiLSTM"):
    if model_type in _MODEL_CACHE:
        return _MODEL_CACHE[model_type]

    if model_type not in MODEL_OPTIONS:
        raise ValueError(f"Model không hợp lệ: {model_type}")

    model_path = MODEL_OPTIONS[model_type]["model_path"]

    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy model: {model_path}")

    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)

    config = ckpt.get("config", {})

    label_to_idx = ckpt.get("label_to_idx")
    idx_to_label = ckpt.get("idx_to_label")
    idx_to_label_info = ckpt.get("idx_to_label_info", {})

    if label_to_idx is None or idx_to_label is None:
        raise RuntimeError("Checkpoint không có label map")

    idx_to_label = {int(k): str(v) for k, v in idx_to_label.items()}

    fixed_idx_to_label_info = {}

    if isinstance(idx_to_label_info, dict):
        for k, v in idx_to_label_info.items():
            try:
                fixed_idx_to_label_info[int(k)] = v
            except Exception:
                pass

    input_dim = int(config.get("input_dim", FRAME_FEAT_DIM))
    hidden_size = int(config.get("hidden_size", 128))
    num_layers = int(config.get("num_layers", 2))
    dropout = float(config.get("dropout", 0.3))
    bidirectional = bool(config.get("bidirectional", True))
    num_classes = int(config.get("num_classes", len(idx_to_label)))

    ckpt_model_type = config.get("model_type", model_type)

    if ckpt_model_type == "BiGRU" or model_type == "BiGRU":
        model = BiGRUClassifier(
            input_dim=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=num_classes,
            dropout=dropout,
            bidirectional=bidirectional,
        ).to(DEVICE)
    else:
        model = BiLSTMClassifier(
            input_dim=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=num_classes,
            dropout=dropout,
            bidirectional=bidirectional,
        ).to(DEVICE)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    obj = {
        "model": model,
        "idx_to_label": idx_to_label,
        "idx_to_label_info": fixed_idx_to_label_info,
        "input_dim": input_dim,
    }

    _MODEL_CACHE[model_type] = obj

    return obj


def predict_sequence(model, seq_arr, idx_to_label, idx_to_label_info=None):
    x = torch.from_numpy(seq_arr[None, :, :]).float().to(DEVICE)
    lengths = torch.tensor([seq_arr.shape[0]], dtype=torch.long).to(DEVICE)

    with torch.no_grad():
        logits = model(x, lengths)
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_score = float(probs[pred_idx])

    if idx_to_label_info and pred_idx in idx_to_label_info:
        pred_label = str(
            idx_to_label_info[pred_idx].get(
                "label_display",
                idx_to_label.get(pred_idx, str(pred_idx)),
            )
        )
    else:
        pred_label = idx_to_label.get(pred_idx, str(pred_idx))

    top_indices = probs.argsort()[-3:][::-1]

    top3 = []

    for idx in top_indices:
        idx = int(idx)

        if idx_to_label_info and idx in idx_to_label_info:
            label_name = str(
                idx_to_label_info[idx].get(
                    "label_display",
                    idx_to_label.get(idx, str(idx)),
                )
            )
        else:
            label_name = idx_to_label.get(idx, str(idx))

        top3.append(
            {
                "label": label_name,
                "score": float(probs[idx]),
            }
        )

    return pred_label, pred_score, top3


def predict_video_file(video_path, model_type="BiLSTM"):
    model_obj = load_model(model_type)

    model = model_obj["model"]
    idx_to_label = model_obj["idx_to_label"]
    idx_to_label_info = model_obj["idx_to_label_info"]

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if source_fps is None or source_fps <= 0:
        source_fps = 30.0

    next_sample_time = 0.0
    raw_frame_index = 0

    features = []


    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=MIN_DET_CONF,
        min_tracking_confidence=MIN_TRK_CONF,
    ) as holistic_detector:

        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                break

            raw_frame_index += 1
            current_time_sec = (raw_frame_index - 1) / source_fps

            if current_time_sec + 1e-9 < next_sample_time:
                continue

            next_sample_time += FRAME_INTERVAL_SEC

            result_obj, quality, mode_used, frame_used = detect_holistic_with_fallback(
                frame,
                holistic_detector,
            )

            frame_feature = build_frame_feature_from_holistic(result_obj)
            features.append(frame_feature)

    cap.release()

    if len(features) == 0:
        raise RuntimeError("Video không có frame hợp lệ để dự đoán")

    seq_arr = np.asarray(features, dtype=np.float32)

    if seq_arr.ndim != 2 or seq_arr.shape[1] != FRAME_FEAT_DIM:
        raise RuntimeError(
            f"Feature sai shape: {seq_arr.shape}, mong đợi (*, {FRAME_FEAT_DIM})"
        )

    label, confidence, top3 = predict_sequence(
        model,
        seq_arr,
        idx_to_label,
        idx_to_label_info,
    )

    return {
        "label": label,
        "confidence": confidence,
        "top3": top3,
        "seq_len": int(seq_arr.shape[0]),
    }
    
    
# ==========================================================
# REALTIME FRAME PREDICTION
# ==========================================================

SESSION_STATES = {}

# ---- Motion-based segmentation ----
MOTION_START_THRESHOLD = 0.012
MOTION_END_THRESHOLD = 0.010
STILL_FRAMES_TO_END = 6
MOTION_SMOOTH_ALPHA = 0.35

MIN_SEGMENT_FRAMES = 8
MAX_SEGMENT_FRAMES = 40

SEGMENT_CONF_THRESHOLD = 0.55
TOKEN_COOLDOWN_SEC = 1.0


def _new_realtime_state():
    return {
        "segment_buffer": [],
        "prev_feature": None,
        "is_collecting": False,
        "still_count": 0,

        "motion_smooth": 0.0,
        "motion_value": 0.0,

        "sentence_tokens": [],
        "last_token_time": 0.0,
        "last_token_label": None,

        "last_result": None,
    }


def reset_realtime_session(session_id: str):
    SESSION_STATES[session_id] = _new_realtime_state()


def compute_feature_motion(prev_feature, curr_feature):
    if prev_feature is None or curr_feature is None:
        return 0.0

    prev_arr = np.asarray(prev_feature, dtype=np.float32)
    curr_arr = np.asarray(curr_feature, dtype=np.float32)

    return float(np.mean(np.abs(curr_arr - prev_arr)))


def _append_token_if_valid(state, label, confidence):
    now = time.time()

    if confidence < SEGMENT_CONF_THRESHOLD:
        return False, "confidence_low"

    if now - float(state["last_token_time"]) < TOKEN_COOLDOWN_SEC:
        return False, "cooldown"

    # ✅ chống lặp từ liên tiếp tuyệt đối
    if len(state["sentence_tokens"]) > 0 and state["sentence_tokens"][-1] == label:
        return False, "duplicate_consecutive"

    state["sentence_tokens"].append(label)
    state["last_token_label"] = label
    state["last_token_time"] = now

    return True, "committed"


def _reset_motion_after_segment(state):
    state["is_collecting"] = False
    state["segment_buffer"] = []
    state["still_count"] = 0
    state["prev_feature"] = None
    state["motion_smooth"] = 0.0
    state["motion_value"] = 0.0


def predict_frame_for_session(image_bytes, model_type="BiLSTM", session_id="default"):
    if session_id not in SESSION_STATES:
        reset_realtime_session(session_id)

    state = SESSION_STATES[session_id]

    model_obj = load_model(model_type)

    model = model_obj["model"]
    idx_to_label = model_obj["idx_to_label"]
    idx_to_label_info = model_obj["idx_to_label_info"]

    # decode image bytes -> OpenCV frame
    np_arr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        raise RuntimeError("Không đọc được frame từ camera")

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=MIN_DET_CONF,
        min_tracking_confidence=MIN_TRK_CONF,
    ) as holistic_detector:

        result_obj, quality, mode_used, frame_used = detect_holistic_with_fallback(
            frame,
            holistic_detector,
        )

        frame_feature = build_frame_feature_from_holistic(result_obj)

    # ======================================================
    # 1) TÍNH MOTION + SMOOTHING
    # ======================================================
    motion = compute_feature_motion(state["prev_feature"], frame_feature)
    state["prev_feature"] = frame_feature

    state["motion_smooth"] = (
        MOTION_SMOOTH_ALPHA * motion
        + (1.0 - MOTION_SMOOTH_ALPHA) * float(state["motion_smooth"])
    )

    state["motion_value"] = float(state["motion_smooth"])

    # ======================================================
    # 2) IDLE: CHỜ BẮT ĐẦU KÝ HIỆU
    # ======================================================
    if not state["is_collecting"]:

        if state["motion_smooth"] >= MOTION_START_THRESHOLD:
            state["is_collecting"] = True
            state["segment_buffer"] = [frame_feature]
            state["still_count"] = 0
            state["last_result"] = None

            return {
                "success": True,
                "ready": False,
                "event": False,
                "state": "collecting",
                "message": "Đang thu ký hiệu...",
                "motion": state["motion_value"],
                "buffer_len": len(state["segment_buffer"]),
                "still_count": state["still_count"],
                "sentence": state["sentence_tokens"],
            }

        return {
            "success": True,
            "ready": False,
            "event": False,
            "state": "idle",
            "message": "Chờ ký hiệu...",
            "motion": state["motion_value"],
            "buffer_len": 0,
            "still_count": state["still_count"],
            "sentence": state["sentence_tokens"],
        }

    # ======================================================
    # 3) COLLECTING: ĐANG THU KÝ HIỆU
    # ======================================================
    state["segment_buffer"].append(frame_feature)

    if len(state["segment_buffer"]) > MAX_SEGMENT_FRAMES:
        state["segment_buffer"] = state["segment_buffer"][-MAX_SEGMENT_FRAMES:]

    if state["motion_smooth"] <= MOTION_END_THRESHOLD:
        state["still_count"] += 1
    else:
        state["still_count"] = 0

    should_end = state["still_count"] >= STILL_FRAMES_TO_END
    too_long = len(state["segment_buffer"]) >= MAX_SEGMENT_FRAMES

    if not should_end and not too_long:
        return {
            "success": True,
            "ready": False,
            "event": False,
            "state": "collecting",
            "message": "Đang thu ký hiệu...",
            "motion": state["motion_value"],
            "buffer_len": len(state["segment_buffer"]),
            "still_count": state["still_count"],
            "sentence": state["sentence_tokens"],
        }

    # ======================================================
    # 4) END SEGMENT: KÝ HIỆU KẾT THÚC
    # ======================================================
    if len(state["segment_buffer"]) < MIN_SEGMENT_FRAMES:
        _reset_motion_after_segment(state)

        return {
            "success": True,
            "ready": False,
            "event": False,
            "state": "idle",
            "message": "Bỏ qua ký hiệu quá ngắn.",
            "motion": 0.0,
            "buffer_len": 0,
            "still_count": 0,
            "sentence": state["sentence_tokens"],
        }

    seq_arr = np.asarray(state["segment_buffer"], dtype=np.float32)

    label, confidence, top3 = predict_sequence(
        model,
        seq_arr,
        idx_to_label,
        idx_to_label_info,
    )

    committed, reason = _append_token_if_valid(state, label, confidence)

    result = {
        "success": True,
        "ready": True,
        "event": committed,
        "state": "idle",
        "label": label,
        "confidence": confidence,
        "top3": top3,
        "seq_len": int(seq_arr.shape[0]),
        "buffer_len": int(seq_arr.shape[0]),
        "motion": state["motion_value"],
        "commit_reason": reason,
        "sentence": state["sentence_tokens"],
    }

    state["last_result"] = result

    # ✅ reset motion để chờ ký hiệu tiếp theo
    _reset_motion_after_segment(state)

    return result
    