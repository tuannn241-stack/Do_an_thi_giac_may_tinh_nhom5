import os
import re
import json
import time
import shutil
import unicodedata
from pathlib import Path
from datetime import datetime

import cv2
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from PIL import Image, ImageTk


# ==========================================================
# DATASET RECORDING GUI - LABEL_MAP SOURCE OF TRUTH + AUTO BATCH
# ==========================================================
# Chuẩn nhãn:
# - label_map.json là nguồn chuẩn tên nhãn có dấu + label_id.
# - GUI hiển thị theo label_map.json.
# - Folder label_slug được suy ra theo label_id + 1:
#     "xin chào": 0 -> 0001_xin_chao
#     "biết ơn": 6 -> 0007_biet_on
# - Nếu folder đã tồn tại thì dùng folder cũ.
# - Nếu nhãn chưa có trong label_map.json thì thêm mới vào label_map.json và tạo folder mới.
#
# Chức năng:
# - Preview camera realtime.
# - Quay thủ công.
# - Quay tự động liên tiếp: thời gian/clip, số clip, nghỉ giữa clip.
# - Lưu raw/<label_slug>/.
# - Nếu chọn split train/test thì copy vào split_dataset/train|test/<label_slug>/.
# - Cập nhật database.csv, datatrain.csv/datatest.csv, database_split.csv.


# ==========================================================
# CONFIG
# ==========================================================
DATASET_ROOT = Path(r"D:\TESTTT\1\dataset")

RAW_DIR = DATASET_ROOT / "raw"
INCOMING_DIR = DATASET_ROOT / "incoming"
DATABASE_CSV = DATASET_ROOT / "database.csv"
LABEL_MAP_PATH = DATASET_ROOT / "label_map.json"

SPLIT_DATASET_DIR = DATASET_ROOT / "split_dataset"
SPLIT_TRAIN_DIR = SPLIT_DATASET_DIR / "train"
SPLIT_TEST_DIR = SPLIT_DATASET_DIR / "test"
DATATRAIN_CSV = SPLIT_DATASET_DIR / "datatrain.csv"
DATATEST_CSV = SPLIT_DATASET_DIR / "datatest.csv"
DATABASE_SPLIT_CSV = SPLIT_DATASET_DIR / "database_split.csv"

CAMERA_INDEX = 0
USE_DSHOW = True
MIRROR_DISPLAY = True
WINDOW_TITLE = "Dataset Recording Studio - Sign Language"

VIDEO_EXT = ".mp4"
VIDEO_CODEC = "mp4v"
TARGET_FPS = 10.0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
PREVIEW_W = 960
PREVIEW_H = 540
FOLDER_DIGITS = 4

UPDATE_SPLIT_DATASET_ON_RECORD = True

MIN_FRAME_TO_WARN = 5
MIN_DURATION_TO_WARN_SEC = 0.4

AUTO_DEFAULT_DURATION_SEC = 2.0
AUTO_DEFAULT_COUNT = 5
AUTO_DEFAULT_GAP_SEC = 1.0
AUTO_MIN_DURATION_SEC = 0.5
AUTO_MAX_DURATION_SEC = 20.0
AUTO_MAX_COUNT = 200
AUTO_MAX_GAP_SEC = 10.0

DATABASE_COLUMNS = [
    "video_id",
    "label_display",
    "label_slug",
    "label_id",
    "file_name",
    "file_ext",
    "relative_path",
    "full_path",
    "created_at",
    "session_id",
    "camera_index",
    "width",
    "height",
    "fps_est",
    "frame_count",
    "duration_sec",
    "valid",
    "codec",
    "split",
]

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
# BASIC HELPERS
# ==========================================================
def ensure_dirs():
    for p in [
        DATASET_ROOT,
        RAW_DIR,
        INCOMING_DIR,
        SPLIT_DATASET_DIR,
        SPLIT_TRAIN_DIR,
        SPLIT_TEST_DIR,
    ]:
        p.mkdir(parents=True, exist_ok=True)


def remove_vietnamese_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", str(text))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D")
    return text


def slugify(text: str) -> str:
    text = remove_vietnamese_accents(text)
    text = text.lower().strip()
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


def old_prefix_number(label_slug: str) -> int:
    first = str(label_slug).split("_", 1)[0]
    if first.isdigit():
        return int(first)
    return 10**9


# ==========================================================
# LABEL_MAP AS SOURCE OF TRUTH
# ==========================================================
def load_label_map() -> dict:
    if not LABEL_MAP_PATH.exists():
        save_label_map(DEFAULT_LABEL_MAP.copy())
        return DEFAULT_LABEL_MAP.copy()

    try:
        with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
            obj = json.load(f)

        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                try:
                    out[str(k).strip()] = int(v)
                except Exception:
                    pass

            return out

    except Exception as e:
        print(f"[WARN] Không đọc được label_map.json: {e}")

    return {}


def save_label_map(label_map: dict):
    LABEL_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    label_map_sorted = dict(sorted(label_map.items(), key=lambda item: int(item[1])))

    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(label_map_sorted, f, ensure_ascii=False, indent=2)


def get_label_map_slug_index(label_map: dict):
    index = {}

    for display, label_id in label_map.items():
        suffix = slugify(display)
        index.setdefault(suffix, []).append((display, int(label_id)))

    return index


def resolve_label_from_label_map(label_display: str):
    label_display_raw = str(label_display).strip()
    label_display_norm = normalize_display_text(label_display_raw)
    label_map = load_label_map()

    # 1. Match chính xác tên có dấu, không phân biệt hoa/thường
    for display, label_id in label_map.items():
        if normalize_display_text(display) == label_display_norm:
            return str(display), int(label_id)

    # 2. Match theo slug bỏ dấu nếu chỉ có 1 kết quả
    target_suffix = slugify(label_display_raw)
    slug_index = get_label_map_slug_index(label_map)
    matches = slug_index.get(target_suffix, [])

    if len(matches) == 1:
        display, label_id = matches[0]
        return str(display), int(label_id)

    if len(matches) > 1:
        raise RuntimeError(
            "Tên nhãn sau khi bỏ dấu bị trùng nhiều nhãn trong label_map.json.\n"
            f"Nhãn nhập: {label_display_raw}\n"
            f"Slug sau bỏ dấu: {target_suffix}\n"
            f"Các nhãn khớp: {[m[0] for m in matches]}\n\n"
            "Hãy nhập đúng tên có dấu trong label_map.json."
        )

    return None


def get_next_label_id(df: pd.DataFrame = None, label_map: dict = None) -> int:
    ids = []

    if label_map is None:
        label_map = load_label_map()

    for v in label_map.values():
        try:
            ids.append(int(v))
        except Exception:
            pass

    if df is not None and not df.empty and "label_id" in df.columns:
        s = pd.to_numeric(df["label_id"], errors="coerce")
        ids.extend(s.dropna().astype(int).tolist())

    if not ids:
        return 0

    return max(ids) + 1


def expected_slug_from_label(display: str, label_id: int) -> str:
    prefix = int(label_id) + 1
    return f"{prefix:0{FOLDER_DIGITS}d}_{slugify(display)}"


def get_existing_label_folders():
    folders = []

    for root_dir in [SPLIT_TRAIN_DIR, SPLIT_TEST_DIR, RAW_DIR]:
        if not root_dir.exists():
            continue

        for p in root_dir.iterdir():
            if not p.is_dir():
                continue

            if p.name not in folders:
                folders.append(p.name)

    return folders


def find_folder_for_label(display: str, label_id: int) -> str:
    suffix = slugify(display)
    expected_slug = expected_slug_from_label(display, label_id)
    folders = get_existing_label_folders()

    # 1. Ưu tiên folder đúng prefix theo label_id + 1
    if expected_slug in folders:
        return expected_slug

    # 2. Nếu không có folder đúng prefix, tìm theo suffix
    matched = [folder for folder in folders if slug_suffix(folder) == suffix]

    if len(matched) == 1:
        return matched[0]

    if len(matched) > 1:
        raise RuntimeError(
            "Có nhiều folder cùng suffix cho một nhãn.\n"
            f"Nhãn: {display}\n"
            f"Label ID: {label_id}\n"
            f"Slug kỳ vọng: {expected_slug}\n"
            f"Folder khớp suffix: {matched}\n\n"
            "Hãy giữ lại folder đúng prefix theo label_id + 1 hoặc dọn các folder trùng."
        )

    # 3. Chưa có folder, tạo theo slug kỳ vọng
    return expected_slug


def display_from_slug(label_slug: str) -> str:
    suffix = slug_suffix(label_slug)
    label_map = load_label_map()

    for display, _label_id in label_map.items():
        if slugify(display) == suffix:
            return str(display)

    return suffix.replace("_", " ")


def get_or_create_label(df: pd.DataFrame, label_display: str):
    label_display = str(label_display).strip()

    if not label_display:
        raise ValueError("Nhãn không được để trống.")

    label_map = load_label_map()
    resolved = resolve_label_from_label_map(label_display)

    if resolved is not None:
        display, label_id = resolved
        label_slug = find_folder_for_label(display, label_id)
        return display, label_slug, label_id

    # Chưa có trong label_map -> thêm mới
    label_id = get_next_label_id(df, label_map)
    display = label_display
    label_map[display] = label_id
    save_label_map(label_map)

    label_slug = find_folder_for_label(display, label_id)
    return display, label_slug, label_id


def get_existing_labels(df: pd.DataFrame):
    labels = []
    label_map = load_label_map()

    for display, label_id in sorted(label_map.items(), key=lambda item: int(item[1])):
        label_slug = find_folder_for_label(display, int(label_id))
        labels.append({
            "display": str(display),
            "slug": label_slug,
            "label_id": int(label_id),
        })

    return labels


# ==========================================================
# CSV HELPERS
# ==========================================================
def ensure_database_df() -> pd.DataFrame:
    if DATABASE_CSV.exists():
        df = pd.read_csv(DATABASE_CSV, encoding="utf-8-sig")
    else:
        df = pd.DataFrame(columns=DATABASE_COLUMNS)

    for col in DATABASE_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    return df[DATABASE_COLUMNS]


def save_database_df(df: pd.DataFrame):
    for col in DATABASE_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    df[DATABASE_COLUMNS].to_csv(DATABASE_CSV, index=False, encoding="utf-8-sig")


def ensure_csv_df(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_csv(path, encoding="utf-8-sig")
    else:
        df = pd.DataFrame(columns=DATABASE_COLUMNS)

    for col in DATABASE_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    return df[DATABASE_COLUMNS]


def append_rows_to_csv(path: Path, rows):
    if not rows:
        return

    df_old = ensure_csv_df(path)
    df_new = pd.DataFrame(rows)

    for col in DATABASE_COLUMNS:
        if col not in df_new.columns:
            df_new[col] = ""

    df_final = pd.concat([df_old, df_new[DATABASE_COLUMNS]], ignore_index=True)
    df_final.to_csv(path, index=False, encoding="utf-8-sig")


def remove_row_from_csv(path: Path, video_id):
    if not path.exists():
        return

    df = pd.read_csv(path, encoding="utf-8-sig")

    if "video_id" not in df.columns:
        return

    df = df[df["video_id"].astype(str) != str(video_id)]
    df.to_csv(path, index=False, encoding="utf-8-sig")


def get_next_video_id(df: pd.DataFrame) -> int:
    if df.empty or "video_id" not in df.columns:
        return 0

    s = pd.to_numeric(df["video_id"], errors="coerce")

    if s.dropna().empty:
        return 0

    return int(s.max()) + 1


# ==========================================================
# VIDEO HELPERS
# ==========================================================
def make_next_file_name(label_slug: str) -> str:
    suffix = slug_suffix(label_slug)
    folder = RAW_DIR / label_slug
    folder.mkdir(parents=True, exist_ok=True)

    max_idx = 0
    pat = re.compile(rf"^{re.escape(suffix)}_(\d+){re.escape(VIDEO_EXT)}$", re.IGNORECASE)

    for p in folder.iterdir():
        if not p.is_file():
            continue

        m = pat.match(p.name)
        if m:
            try:
                max_idx = max(max_idx, int(m.group(1)))
            except Exception:
                pass

    return f"{suffix}_{max_idx + 1:03d}{VIDEO_EXT}"


def make_unique_path(folder: Path, file_name: str):
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / file_name

    if not dst.exists():
        return dst, file_name

    base = dst.stem
    ext = dst.suffix
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_name = f"{base}_{stamp}{ext}"
    return folder / new_name, new_name


def decode_fourcc(fourcc_int):
    if not fourcc_int:
        return ""

    chars = []
    for i in range(4):
        chars.append(chr((int(fourcc_int) >> 8 * i) & 0xFF))

    return "".join(chars).strip()


def read_video_metadata(path: Path):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        return {
            "width": 0,
            "height": 0,
            "fps_est": 0.0,
            "frame_count": 0,
            "duration_sec": 0.0,
            "valid": 0,
            "codec": "",
        }

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)

    cap.release()

    duration = frames / fps if fps > 0 and frames > 0 else 0.0
    valid = 1 if frames > 0 and fps > 0 else 0

    return {
        "width": width,
        "height": height,
        "fps_est": round(fps, 4),
        "frame_count": frames,
        "duration_sec": round(duration, 4),
        "valid": valid,
        "codec": decode_fourcc(fourcc),
    }


def open_folder(path: Path):
    try:
        os.startfile(str(path))
    except Exception as e:
        messagebox.showerror("Lỗi", f"Không mở được thư mục:\n{path}\n\n{e}")


# ==========================================================
# GUI APP
# ==========================================================
class DatasetRecorderGUI:
    def __init__(self, root):
        ensure_dirs()

        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1500x900")
        self.root.minsize(1240, 760)

        self.df = ensure_database_df()
        self.labels = []

        self.current_label_display = ""
        self.current_label_slug = ""
        self.current_label_id = None

        self.cap = None
        self.writer = None
        self.recording = False
        self.record_start_time = None
        self.record_frame_count = 0
        self.current_raw_path = None
        self.current_file_name = None

        self.current_split = tk.StringVar(value="train")

        self.auto_duration_var = tk.StringVar(value=str(AUTO_DEFAULT_DURATION_SEC))
        self.auto_count_var = tk.StringVar(value=str(AUTO_DEFAULT_COUNT))
        self.auto_gap_var = tk.StringVar(value=str(AUTO_DEFAULT_GAP_SEC))

        self.auto_stop_job = None
        self.auto_next_job = None
        self.auto_batch_mode = False
        self.auto_recording_mode = False
        self.auto_record_end_time = None
        self.auto_duration_sec = AUTO_DEFAULT_DURATION_SEC
        self.auto_gap_sec = AUTO_DEFAULT_GAP_SEC
        self.auto_total_count = 0
        self.auto_done_count = 0

        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.photo = None
        self.recorded_rows = []

        self.frame_delay_ms = max(1, int(1000 / TARGET_FPS))
        self.last_write_time = 0.0
        self.write_interval_sec = 1.0 / TARGET_FPS

        self.init_camera()
        self.build_gui()
        self.refresh_labels()
        self.update_status("Sẵn sàng")
        self.update_loop()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def init_camera(self):
        if USE_DSHOW:
            self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(CAMERA_INDEX)
        else:
            self.cap = cv2.VideoCapture(CAMERA_INDEX)

        if not self.cap.isOpened():
            raise RuntimeError("Không mở được camera")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    def build_gui(self):
        try:
            ttk.Style().theme_use("clam")
        except Exception:
            pass

        top = ttk.Frame(self.root, padding=10)
        top.pack(side="top", fill="x")

        ttk.Label(top, text="Nhãn:").pack(side="left", padx=(0, 4))

        self.label_var = tk.StringVar()
        self.label_combo = ttk.Combobox(top, textvariable=self.label_var, width=34, state="readonly")
        self.label_combo.pack(side="left", padx=4)
        self.label_combo.bind("<<ComboboxSelected>>", self.on_label_selected)

        ttk.Button(top, text="Refresh nhãn", command=self.refresh_labels).pack(side="left", padx=4)
        ttk.Button(top, text="Thêm nhãn mới", command=self.add_new_label_dialog).pack(side="left", padx=4)

        ttk.Label(top, text="   Split:").pack(side="left", padx=(16, 4))
        ttk.Radiobutton(top, text="Train", variable=self.current_split, value="train").pack(side="left")
        ttk.Radiobutton(top, text="Test", variable=self.current_split, value="test").pack(side="left")
        ttk.Radiobutton(top, text="Chưa chia", variable=self.current_split, value="").pack(side="left")

        ttk.Button(top, text="Bắt đầu quay", command=self.start_recording).pack(side="left", padx=(18, 4))
        ttk.Button(top, text="Dừng quay", command=self.stop_recording).pack(side="left", padx=4)

        ttk.Label(top, text="  Auto:").pack(side="left", padx=(10, 2))
        ttk.Entry(top, textvariable=self.auto_duration_var, width=5).pack(side="left", padx=2)
        ttk.Label(top, text="s").pack(side="left", padx=(0, 4))

        ttk.Label(top, text="Số clip:").pack(side="left", padx=(8, 2))
        ttk.Entry(top, textvariable=self.auto_count_var, width=4).pack(side="left", padx=2)

        ttk.Label(top, text="Nghỉ:").pack(side="left", padx=(8, 2))
        ttk.Entry(top, textvariable=self.auto_gap_var, width=4).pack(side="left", padx=2)
        ttk.Label(top, text="s").pack(side="left", padx=(0, 4))

        ttk.Button(top, text="Quay tự động liên tiếp", command=self.start_auto_batch_recording).pack(side="left", padx=4)
        ttk.Button(top, text="Dừng auto", command=self.stop_auto_batch).pack(side="left", padx=4)
        ttk.Button(top, text="Xóa clip cuối", command=self.delete_last_clip).pack(side="left", padx=4)
        ttk.Button(top, text="Thoát", command=self.on_close).pack(side="right", padx=4)

        main = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(0, weight=1)

        left = ttk.LabelFrame(main, text="Camera Preview", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=8)
        self.preview_label = ttk.Label(left)
        self.preview_label.pack(fill="both", expand=True)

        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew", pady=8)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)

        info_box = ttk.LabelFrame(right, text="Thông tin hiện tại", padding=8)
        info_box.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.info_var = tk.StringVar(value="")
        ttk.Label(info_box, textvariable=self.info_var, justify="left", font=("Segoe UI", 10)).pack(anchor="w")

        btn_box = ttk.LabelFrame(right, text="Thao tác nhanh", padding=8)
        btn_box.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        ttk.Button(btn_box, text="Mở thư mục raw", command=lambda: open_folder(RAW_DIR)).pack(side="left", padx=4)
        ttk.Button(btn_box, text="Mở split_dataset", command=lambda: open_folder(SPLIT_DATASET_DIR)).pack(side="left", padx=4)
        ttk.Button(btn_box, text="Mở incoming", command=lambda: open_folder(INCOMING_DIR)).pack(side="left", padx=4)

        list_box = ttk.LabelFrame(right, text="Clip đã quay trong phiên", padding=8)
        list_box.grid(row=2, column=0, sticky="nsew")
        self.clip_list = tk.Listbox(list_box, font=("Consolas", 10), height=18)
        self.clip_list.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(list_box, orient="vertical", command=self.clip_list.yview)
        scroll.pack(side="right", fill="y")
        self.clip_list.configure(yscrollcommand=scroll.set)

        bottom = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        bottom.pack(side="bottom", fill="x")
        self.status_var = tk.StringVar(value="")
        ttk.Label(bottom, textvariable=self.status_var, font=("Segoe UI", 9)).pack(anchor="w")

    def refresh_labels(self):
        self.df = ensure_database_df()
        self.labels = get_existing_labels(self.df)

        values = [f"{item['display']}  |  {item['slug']}" for item in self.labels]
        self.label_combo["values"] = values

        if values:
            if self.label_var.get() not in values:
                self.label_combo.current(0)
            self.on_label_selected()
        else:
            self.label_var.set("")
            self.current_label_display = ""
            self.current_label_slug = ""
            self.current_label_id = None

        self.update_info()

    def on_label_selected(self, event=None):
        idx = self.label_combo.current()

        if idx < 0 or idx >= len(self.labels):
            return

        item = self.labels[idx]
        self.current_label_display = item["display"]
        self.current_label_slug = item["slug"]

        try:
            self.current_label_id = int(float(item["label_id"])) if item["label_id"] != "" else None
        except Exception:
            self.current_label_id = None

        self.update_info()

    def add_new_label_dialog(self):
        label = simpledialog.askstring("Thêm nhãn mới", "Nhập tên nhãn mới, ví dụ: tổ tiên")

        if label is None:
            return

        label = label.strip()

        if not label:
            messagebox.showwarning("Thiếu nhãn", "Tên nhãn không được để trống")
            return

        try:
            display, slug, label_id = get_or_create_label(self.df, label)
            (RAW_DIR / slug).mkdir(parents=True, exist_ok=True)

            messagebox.showinfo(
                "Đã thêm nhãn",
                f"Nhãn: {display}\nFolder: {slug}\nLabel ID: {label_id}"
            )
            self.refresh_labels()
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    def get_auto_duration_sec(self):
        try:
            duration = float(self.auto_duration_var.get())
        except Exception:
            messagebox.showwarning("Sai thời gian", "Thời gian mỗi clip phải là số")
            return None

        if duration < AUTO_MIN_DURATION_SEC or duration > AUTO_MAX_DURATION_SEC:
            messagebox.showwarning(
                "Sai thời gian",
                f"Thời gian phải trong [{AUTO_MIN_DURATION_SEC}, {AUTO_MAX_DURATION_SEC}] giây"
            )
            return None

        return duration

    def get_auto_count(self):
        try:
            count = int(self.auto_count_var.get())
        except Exception:
            messagebox.showwarning("Sai số clip", "Số clip phải là số nguyên")
            return None

        if count <= 0 or count > AUTO_MAX_COUNT:
            messagebox.showwarning("Sai số clip", f"Số clip phải trong [1, {AUTO_MAX_COUNT}]")
            return None

        return count

    def get_auto_gap_sec(self):
        try:
            gap = float(self.auto_gap_var.get())
        except Exception:
            messagebox.showwarning("Sai thời gian nghỉ", "Thời gian nghỉ phải là số")
            return None

        if gap < 0 or gap > AUTO_MAX_GAP_SEC:
            messagebox.showwarning("Sai thời gian nghỉ", f"Nghỉ phải trong [0, {AUTO_MAX_GAP_SEC}] giây")
            return None

        return gap

    def start_recording(self):
        if self.recording:
            return False

        if not self.current_label_slug:
            messagebox.showwarning("Chưa chọn nhãn", "Bạn cần chọn nhãn trước khi quay")
            return False

        label_folder = RAW_DIR / self.current_label_slug
        label_folder.mkdir(parents=True, exist_ok=True)

        file_name = make_next_file_name(self.current_label_slug)
        raw_path, final_name = make_unique_path(label_folder, file_name)

        writer = cv2.VideoWriter(
            str(raw_path),
            cv2.VideoWriter_fourcc(*VIDEO_CODEC),
            TARGET_FPS,
            (CAMERA_WIDTH, CAMERA_HEIGHT)
        )

        if not writer.isOpened():
            messagebox.showerror("Lỗi", f"Không tạo được video writer:\n{raw_path}")
            return False

        self.writer = writer
        self.current_raw_path = raw_path
        self.current_file_name = final_name
        self.recording = True
        self.record_start_time = time.time()
        self.record_frame_count = 0
        self.last_write_time = 0.0

        self.update_status(f"Đang quay: {final_name}")
        self.update_info()
        return True

    def stop_recording(self, called_from_auto=False):
        if self.auto_stop_job is not None and not called_from_auto:
            try:
                self.root.after_cancel(self.auto_stop_job)
            except Exception:
                pass
            self.auto_stop_job = None

        if not called_from_auto and not self.auto_batch_mode:
            self.auto_recording_mode = False
            self.auto_record_end_time = None

        if not self.recording:
            self.update_info()
            return False

        self.recording = False

        if self.writer is not None:
            self.writer.release()
            self.writer = None

        raw_path = self.current_raw_path

        if raw_path is None or not raw_path.exists():
            messagebox.showerror("Lỗi", "Không tìm thấy file video vừa quay")
            return False

        meta = read_video_metadata(raw_path)
        duration = meta.get("duration_sec", 0.0)
        frame_count = meta.get("frame_count", 0)

        keep = True

        if not called_from_auto and (frame_count < MIN_FRAME_TO_WARN or duration < MIN_DURATION_TO_WARN_SEC):
            keep = messagebox.askyesno(
                "Clip quá ngắn",
                f"Frame: {frame_count}\nDuration: {duration:.3f}s\n\nBạn có muốn giữ clip này không?"
            )

        if not keep:
            try:
                raw_path.unlink(missing_ok=True)
            except Exception:
                pass
            self.current_raw_path = None
            self.current_file_name = None
            self.update_info()
            return False

        try:
            row_db, row_split = self.register_video(raw_path, meta)
            self.recorded_rows.append({
                "video_id": row_db["video_id"],
                "raw_path": str(raw_path),
                "split_path": row_split.get("full_path", "") if row_split else "",
                "split": row_db["split"],
                "file_name": row_db["file_name"],
            })
            self.clip_list.insert(
                tk.END,
                f"{row_db['video_id']:>5} | "
                f"{row_db['split'] or '-':<5} | "
                f"{row_db['file_name']} | {frame_count}f | {duration:.2f}s"
            )
            self.update_status(f"Đã lưu clip: {row_db['file_name']}")
        except Exception as e:
            messagebox.showerror("Lỗi đăng ký video", str(e))
            return False

        self.current_raw_path = None
        self.current_file_name = None
        self.update_info()
        return True

    def start_auto_batch_recording(self):
        if self.recording:
            messagebox.showinfo("Đang quay", "Hãy dừng clip hiện tại trước.")
            return

        duration = self.get_auto_duration_sec()
        count = self.get_auto_count()
        gap = self.get_auto_gap_sec()

        if duration is None or count is None or gap is None:
            return

        self.auto_duration_sec = duration
        self.auto_gap_sec = gap
        self.auto_total_count = count
        self.auto_done_count = 0
        self.auto_batch_mode = True
        self.auto_recording_mode = True
        self.auto_record_end_time = None

        self.update_status(f"Bắt đầu auto: {count} clip, mỗi clip {duration:.1f}s, nghỉ {gap:.1f}s")
        self.start_next_auto_clip()
        self.update_info()

    def start_next_auto_clip(self):
        if not self.auto_batch_mode:
            return

        if self.auto_done_count >= self.auto_total_count:
            self.finish_auto_batch()
            return

        if not self.start_recording():
            self.stop_auto_batch()
            return

        self.auto_recording_mode = True
        self.auto_record_end_time = time.time() + self.auto_duration_sec
        self.update_status(f"Auto clip {self.auto_done_count + 1}/{self.auto_total_count}: {self.current_file_name}")
        self.auto_stop_job = self.root.after(int(self.auto_duration_sec * 1000), self.auto_stop_current_clip)

    def auto_stop_current_clip(self):
        self.auto_stop_job = None

        if not self.auto_batch_mode:
            return

        if self.recording:
            self.stop_recording(called_from_auto=True)

        self.auto_done_count += 1

        if self.auto_done_count >= self.auto_total_count:
            self.finish_auto_batch()
            return

        self.update_status(f"Đã quay {self.auto_done_count}/{self.auto_total_count}. Nghỉ {self.auto_gap_sec:.1f}s...")
        self.auto_next_job = self.root.after(int(self.auto_gap_sec * 1000), self.start_next_auto_clip)

    def stop_auto_batch(self):
        for job_name in ["auto_stop_job", "auto_next_job"]:
            job = getattr(self, job_name)
            if job is not None:
                try:
                    self.root.after_cancel(job)
                except Exception:
                    pass
                setattr(self, job_name, None)

        if self.recording:
            self.stop_recording(called_from_auto=True)

        self.auto_batch_mode = False
        self.auto_recording_mode = False
        self.auto_record_end_time = None
        self.update_status("Đã dừng auto.")
        self.update_info()

    def finish_auto_batch(self):
        self.auto_batch_mode = False
        self.auto_recording_mode = False
        self.auto_record_end_time = None
        self.update_status(f"Hoàn tất auto: {self.auto_done_count}/{self.auto_total_count} clip.")
        self.update_info()

    def register_video(self, raw_path: Path, meta: dict):
        self.df = ensure_database_df()
        video_id = get_next_video_id(self.df)
        chosen_split = self.current_split.get()
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        row_db = {
            "video_id": video_id,
            "label_display": self.current_label_display,
            "label_slug": self.current_label_slug,
            "label_id": self.current_label_id if self.current_label_id is not None else "",
            "file_name": raw_path.name,
            "file_ext": raw_path.suffix.lower(),
            "relative_path": f"raw/{self.current_label_slug}/{raw_path.name}",
            "full_path": str(raw_path.resolve()),
            "created_at": created_at,
            "session_id": self.session_id,
            "camera_index": CAMERA_INDEX,
            "width": meta["width"],
            "height": meta["height"],
            "fps_est": meta["fps_est"],
            "frame_count": meta["frame_count"],
            "duration_sec": meta["duration_sec"],
            "valid": meta["valid"],
            "codec": meta["codec"],
            "split": chosen_split,
        }

        self.df = pd.concat([self.df[DATABASE_COLUMNS], pd.DataFrame([row_db])[DATABASE_COLUMNS]], ignore_index=True)
        save_database_df(self.df)

        row_split = None

        if UPDATE_SPLIT_DATASET_ON_RECORD and chosen_split in ("train", "test"):
            split_folder = (SPLIT_TRAIN_DIR if chosen_split == "train" else SPLIT_TEST_DIR) / self.current_label_slug
            split_path, split_name = make_unique_path(split_folder, raw_path.name)
            shutil.copy2(raw_path, split_path)

            row_split = row_db.copy()
            row_split["file_name"] = split_name
            row_split["relative_path"] = f"{chosen_split}/{self.current_label_slug}/{split_name}"
            row_split["full_path"] = str(split_path.resolve())

            append_rows_to_csv(DATATRAIN_CSV if chosen_split == "train" else DATATEST_CSV, [row_split])
            append_rows_to_csv(DATABASE_SPLIT_CSV, [row_split])

        return row_db, row_split

    def delete_last_clip(self):
        if self.recording or self.auto_batch_mode:
            messagebox.showinfo("Đang bận", "Hãy dừng quay/auto trước khi xóa.")
            return

        if not self.recorded_rows:
            messagebox.showinfo("Không có clip", "Chưa có clip nào trong phiên để xóa")
            return

        item = self.recorded_rows[-1]
        if messagebox.askyesno("Xóa clip cuối", f"Bạn có chắc muốn xóa clip cuối?\n\n{item['file_name']}"):
            self.delete_record_item(len(self.recorded_rows) - 1)

    def delete_record_item(self, idx):
        item = self.recorded_rows.pop(idx)
        video_id = item["video_id"]

        for path_str in [item.get("raw_path", ""), item.get("split_path", "")]:
            if path_str:
                try:
                    Path(path_str).unlink(missing_ok=True)
                except Exception:
                    pass

        remove_row_from_csv(DATABASE_CSV, video_id)
        remove_row_from_csv(DATATRAIN_CSV, video_id)
        remove_row_from_csv(DATATEST_CSV, video_id)
        remove_row_from_csv(DATABASE_SPLIT_CSV, video_id)

        self.df = ensure_database_df()
        self.clip_list.delete(idx)
        self.update_status(f"Đã xóa clip: {item['file_name']}")
        self.refresh_labels()

    def update_info(self):
        next_file = make_next_file_name(self.current_label_slug) if self.current_label_slug else "(chưa chọn nhãn)"
        rec_text = "ĐANG QUAY" if self.recording else "CHỜ QUAY"
        elapsed = time.time() - self.record_start_time if self.recording and self.record_start_time else 0.0

        auto_text = ""
        if self.auto_batch_mode:
            auto_text += (
                f"\nAuto batch: {self.auto_done_count}/{self.auto_total_count}"
                f"\nThời gian/clip: {self.auto_duration_sec:.1f}s"
                f"\nNghỉ giữa clip: {self.auto_gap_sec:.1f}s"
            )

        if self.recording and self.auto_recording_mode and self.auto_record_end_time is not None:
            auto_text += f"\nAuto còn lại: {max(0.0, self.auto_record_end_time - time.time()):.2f}s"

        self.info_var.set(
            f"Trạng thái: {rec_text}\n"
            f"Nhãn: {self.current_label_display or '(chưa chọn)'}\n"
            f"Label slug: {self.current_label_slug or '(chưa chọn)'}\n"
            f"Label ID: {self.current_label_id if self.current_label_id is not None else '(chưa có)'}\n"
            f"Split chọn: {self.current_split.get() or 'chưa chia'}\n"
            f"File kế tiếp: {next_file}\n"
            f"Frame đang quay: {self.record_frame_count}\n"
            f"Thời lượng đang quay: {elapsed:.2f}s\n"
            f"Update split_dataset: {'ON' if UPDATE_SPLIT_DATASET_ON_RECORD else 'OFF'}"
            f"{auto_text}"
        )

    def update_status(self, msg):
        self.status_var.set(f"{datetime.now().strftime('%H:%M:%S')} | {msg}")

    def draw_overlay(self, frame):
        out = frame.copy()
        lines = [
            f"Label: {self.current_label_display or '-'}",
            f"Split: {self.current_split.get() or 'none'}",
            f"Frame: {self.record_frame_count}",
        ]

        if self.auto_batch_mode:
            lines.append(f"Auto: {self.auto_done_count}/{self.auto_total_count}")

        if self.recording:
            elapsed = time.time() - self.record_start_time if self.record_start_time else 0.0
            if self.auto_recording_mode and self.auto_record_end_time is not None:
                lines.insert(0, f"REC {elapsed:.2f}s | Left: {max(0.0, self.auto_record_end_time - time.time()):.2f}s")
            else:
                lines.insert(0, f"REC {elapsed:.2f}s")

        overlay = out.copy()
        cv2.rectangle(overlay, (5, 5), (560, 35 + 28 * len(lines)), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.35, out, 0.65, 0, out)

        y = 28
        for line in lines:
            color = (0, 0, 255) if line.startswith("REC") else (0, 255, 0)
            cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            y += 28

        return out

    def update_loop(self):
        ret, frame = self.cap.read()

        if not ret or frame is None:
            self.update_status("Không đọc được frame từ camera")
            self.root.after(self.frame_delay_ms, self.update_loop)
            return

        frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))

        if self.recording and self.writer is not None:
            now = time.time()
            if self.last_write_time == 0.0 or now - self.last_write_time >= self.write_interval_sec:
                self.writer.write(frame)
                self.record_frame_count += 1
                self.last_write_time = now

        display = cv2.flip(frame.copy(), 1) if MIRROR_DISPLAY else frame.copy()
        display = self.draw_overlay(display)
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(image=Image.fromarray(rgb).resize((PREVIEW_W, PREVIEW_H)))
        self.preview_label.configure(image=self.photo)

        if self.recording or self.auto_batch_mode:
            self.update_info()

        self.root.after(self.frame_delay_ms, self.update_loop)

    def on_close(self):
        if self.auto_stop_job is not None:
            try:
                self.root.after_cancel(self.auto_stop_job)
            except Exception:
                pass

        if self.auto_next_job is not None:
            try:
                self.root.after_cancel(self.auto_next_job)
            except Exception:
                pass

        if self.recording:
            if not messagebox.askyesno("Đang quay", "Bạn đang quay. Dừng quay và thoát?"):
                return
            self.stop_recording(called_from_auto=True)

        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass

        try:
            if self.writer is not None:
                self.writer.release()
        except Exception:
            pass

        self.root.destroy()


def main():
    root = tk.Tk()
    app = DatasetRecorderGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
