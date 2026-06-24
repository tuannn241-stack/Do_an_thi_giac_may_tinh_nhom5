import os
import re
import cv2
import json
import shutil
import pandas as pd
import unicodedata
from pathlib import Path
from datetime import datetime
import tkinter as tk


# ==============================
# ADD VIDEO FROM INCOMING - LABEL_MAP AS SOURCE OF TRUTH
# ==============================
# Luồng:
# incoming/*.mp4 -> raw/<label_slug>/ -> split_dataset/train|test/<label_slug>/
# Tự cập nhật database.csv, datatrain/datatest, database_split.csv.
#
# Chuẩn nhãn:
# - label_map.json là nguồn chuẩn tên nhãn + label_id.
# - Nhập label_display_input có dấu, ví dụ "xin chào".
# - Nếu "xin chào" có trong label_map.json -> dùng label_id trong label_map.
# - Folder mặc định theo quy ước: label_id + 1, ví dụ id=0 -> 0001_xin_chao.
# - Nếu folder đã có thì dùng folder cũ; nếu chưa có thì tạo folder mới.


# ==============================
# CONFIG
# ==============================
dataset_root = Path(r"D:\TESTTT\1\dataset")

database_csv = dataset_root / "database.csv"
label_map_path = dataset_root / "label_map.json"

incoming_dir = dataset_root / "incoming"
raw_dir = dataset_root / "raw"

split_dataset_dir = dataset_root / "split_dataset"
split_train_dir = split_dataset_dir / "train"
split_test_dir = split_dataset_dir / "test"

datatrain_csv = split_dataset_dir / "datatrain.csv"
datatest_csv = split_dataset_dir / "datatest.csv"
database_split_csv = split_dataset_dir / "database_split.csv"

# Chỉ cần sửa dòng này khi thêm video mới
label_display_input = "ngon"

# copy: giữ file trong incoming; move: chuyển file khỏi incoming
# Khuyên dùng copy để an toàn
ACTION = "copy"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
FOLDER_DIGITS = 4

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


# ==============================
# UI
# ==============================
def ask_split_choice():
    root = tk.Tk()
    root.withdraw()
    choice = {"value": None}

    win = tk.Toplevel(root)
    win.title("Chọn split")
    win.geometry("380x160")
    win.resizable(False, False)

    tk.Label(
        win,
        text="Bạn muốn thêm các video trong incoming vào đâu?",
        font=("Segoe UI", 11),
        pady=15,
    ).pack()

    btn_frame = tk.Frame(win)
    btn_frame.pack(pady=10)

    def choose(value):
        choice["value"] = value
        win.destroy()

    tk.Button(btn_frame, text="TRAIN", width=10, command=lambda: choose("train")).grid(row=0, column=0, padx=8)
    tk.Button(btn_frame, text="TEST", width=10, command=lambda: choose("test")).grid(row=0, column=1, padx=8)
    tk.Button(btn_frame, text="HỦY", width=10, command=lambda: choose(None)).grid(row=0, column=2, padx=8)

    win.protocol("WM_DELETE_WINDOW", lambda: choose(None))
    root.wait_window(win)
    root.destroy()
    return choice["value"]


# ==============================
# TEXT / LABEL UTILS
# ==============================
def remove_vietnamese_accents(text):
    text = unicodedata.normalize("NFD", str(text))
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D")
    return text


def slugify(text):
    text = remove_vietnamese_accents(text)
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def slug_suffix(label_slug):
    """
    0001_xin_chao -> xin_chao
    0007_biet_on  -> biet_on
    """
    label_slug = str(label_slug).strip()
    parts = label_slug.split("_", 1)

    if len(parts) == 2 and parts[0].isdigit():
        return parts[1]

    return label_slug


def normalize_display_text(text):
    return str(text).strip().lower()


# ==============================
# LABEL_MAP AS SOURCE OF TRUTH
# ==============================
def load_label_map():
    if not label_map_path.exists():
        return {}

    try:
        with open(label_map_path, "r", encoding="utf-8") as f:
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


def save_label_map(label_map):
    label_map_path.parent.mkdir(parents=True, exist_ok=True)

    # Sort theo label_id để file ổn định, dễ đọc
    label_map_sorted = dict(sorted(label_map.items(), key=lambda item: int(item[1])))

    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(label_map_sorted, f, ensure_ascii=False, indent=2)


def get_label_map_slug_index(label_map):
    """
    Tạo index:
        slugify("xin chào") -> [("xin chào", 0)]

    Nếu có trùng sau khi bỏ dấu, ví dụ "con rắn" và "con rận",
    index sẽ có nhiều phần tử và code sẽ báo cần nhập đúng tên có dấu.
    """
    index = {}

    for display, label_id in label_map.items():
        suffix = slugify(display)
        index.setdefault(suffix, []).append((display, int(label_id)))

    return index


def resolve_label_from_label_map(label_display):
    """
    Tìm label trong label_map.json.

    Ưu tiên:
    1. So khớp tên có dấu chính xác, không phân biệt hoa/thường.
    2. Nếu không thấy, so khớp slug bỏ dấu nếu chỉ có 1 kết quả.
    3. Nếu slug bị trùng nhiều nhãn thì báo lỗi.
    """
    label_display_raw = str(label_display).strip()
    label_display_norm = normalize_display_text(label_display_raw)

    label_map = load_label_map()

    # 1. So khớp chính xác theo tên có dấu
    for display, label_id in label_map.items():
        if normalize_display_text(display) == label_display_norm:
            return str(display), int(label_id)

    # 2. So khớp theo slug bỏ dấu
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


def get_next_label_id(df=None, label_map=None):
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


def expected_slug_from_label(display, label_id):
    """
    Quy ước:
        label_id = 0 -> 0001_xin_chao
        label_id = 6 -> 0007_biet_on
    """
    prefix = int(label_id) + 1
    return f"{prefix:0{FOLDER_DIGITS}d}_{slugify(display)}"


def get_existing_label_folders():
    """
    Lấy folder nhãn đang có trong split_dataset/train, split_dataset/test, raw.
    """
    folders = []

    for root_dir in [split_train_dir, split_test_dir, raw_dir]:
        if not root_dir.exists():
            continue

        for p in root_dir.iterdir():
            if not p.is_dir():
                continue

            if p.name not in folders:
                folders.append(p.name)

    return folders


def find_folder_for_label(display, label_id):
    """
    Tìm folder phù hợp cho label.

    Ưu tiên:
    1. Folder đúng prefix theo label_id + 1.
    2. Folder có cùng suffix.
    3. Nếu nhiều folder cùng suffix thì báo lỗi.
    4. Nếu chưa có folder thì trả về slug kỳ vọng để tạo mới.
    """
    suffix = slugify(display)
    expected_slug = expected_slug_from_label(display, label_id)
    folders = get_existing_label_folders()

    # 1. Folder đúng kỳ vọng
    if expected_slug in folders:
        return expected_slug

    # 2. Tìm theo suffix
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


def get_or_create_label(df, label_display):
    """
    Logic chính:
    - Nếu label_display có trong label_map.json: dùng đúng display, label_id, folder cũ.
    - Nếu chưa có: thêm vào label_map.json rồi tạo folder mới theo label_id + 1.
    """
    label_display = str(label_display).strip()

    if not label_display:
        raise ValueError("label_display_input đang rỗng.")

    label_map = load_label_map()
    resolved = resolve_label_from_label_map(label_display)

    if resolved is not None:
        display, label_id = resolved
        label_slug = find_folder_for_label(display, label_id)
        print(f"[LABEL] Dùng nhãn đã có: {display} -> {label_slug}, label_id={label_id}")
        return display, label_slug, label_id

    # Chưa có trong label_map -> thêm mới
    label_id = get_next_label_id(df, label_map)
    display = label_display
    label_map[display] = label_id
    save_label_map(label_map)

    label_slug = find_folder_for_label(display, label_id)
    print(f"🆕 Label mới: {display} -> {label_slug}, label_id={label_id}")

    return display, label_slug, label_id


# ==============================
# CSV HELPERS
# ==============================
def ensure_database():
    if database_csv.exists():
        df = pd.read_csv(database_csv, encoding="utf-8-sig")
        for col in DATABASE_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[DATABASE_COLUMNS]

    return pd.DataFrame(columns=DATABASE_COLUMNS)


def ensure_csv(path, columns):
    if path.exists():
        df = pd.read_csv(path, encoding="utf-8-sig")
        for col in columns:
            if col not in df.columns:
                df[col] = ""
        return df[columns]

    return pd.DataFrame(columns=columns)


def append_rows_to_csv(path, new_rows):
    if not new_rows:
        return

    df_old = ensure_csv(path, DATABASE_COLUMNS)
    df_new = pd.DataFrame(new_rows)

    for col in DATABASE_COLUMNS:
        if col not in df_new.columns:
            df_new[col] = ""

    df_final = pd.concat([df_old, df_new[DATABASE_COLUMNS]], ignore_index=True)
    df_final.to_csv(path, index=False, encoding="utf-8-sig")


# ==============================
# VIDEO HELPERS
# ==============================
def get_next_video_id(df):
    if df.empty:
        return 0

    s = pd.to_numeric(df["video_id"], errors="coerce")
    if s.dropna().empty:
        return 0

    return int(s.max()) + 1


def make_unique_path(dir_path, file_name):
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)

    dst = dir_path / file_name

    if not dst.exists():
        return dst, file_name

    base = dst.stem
    ext = dst.suffix
    new_name = f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"

    return dir_path / new_name, new_name


def decode_fourcc(fourcc_int):
    if not fourcc_int:
        return ""

    chars = []
    for i in range(4):
        chars.append(chr((int(fourcc_int) >> 8 * i) & 0xFF))

    return "".join(chars).strip()


def read_video_metadata(path):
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


def list_incoming_videos():
    if not incoming_dir.exists():
        return []

    files = []
    for f in sorted(os.listdir(incoming_dir)):
        src = incoming_dir / f
        if src.is_file() and src.suffix.lower() in VIDEO_EXTENSIONS:
            files.append(src)
    return files


# ==============================
# MAIN
# ==============================
def main():
    raw_dir.mkdir(parents=True, exist_ok=True)
    split_train_dir.mkdir(parents=True, exist_ok=True)
    split_test_dir.mkdir(parents=True, exist_ok=True)
    incoming_dir.mkdir(parents=True, exist_ok=True)

    incoming_videos = list_incoming_videos()
    if not incoming_videos:
        print(f"⚠️ Không có video hợp lệ trong incoming: {incoming_dir}")
        return

    chosen_split = ask_split_choice()
    if chosen_split not in ("train", "test"):
        print("Đã hủy thêm video.")
        return

    df = ensure_database()
    label_display, label_slug, label_id = get_or_create_label(df, label_display_input)

    target_raw_dir = raw_dir / label_slug
    target_split_dir = split_dataset_dir / chosen_split / label_slug
    target_raw_dir.mkdir(parents=True, exist_ok=True)
    target_split_dir.mkdir(parents=True, exist_ok=True)

    next_id = get_next_video_id(df)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    rows_for_database = []
    rows_for_split = []

    print("\n===== ADD VIDEO FROM INCOMING =====")
    print(f"Split chọn    : {chosen_split}")
    print(f"Label display : {label_display}")
    print(f"Label slug    : {label_slug}")
    print(f"Label id      : {label_id}")
    print(f"Số video      : {len(incoming_videos)}")
    print()

    for src in incoming_videos:
        ext = src.suffix.lower()

        # 1. Copy/move vào raw
        raw_dst, final_name = make_unique_path(target_raw_dir, src.name)

        if ACTION == "move":
            shutil.move(str(src), str(raw_dst))
        else:
            shutil.copy2(str(src), str(raw_dst))

        meta = read_video_metadata(raw_dst)

        if meta.get("valid", 0) != 1:
            print(f"[SKIP] Không đọc được video hợp lệ: {src.name}")
            try:
                raw_dst.unlink(missing_ok=True)
            except Exception:
                pass
            continue

        # 2. Copy từ raw sang split_dataset/train hoặc test
        split_dst, split_final_name = make_unique_path(target_split_dir, final_name)
        shutil.copy2(str(raw_dst), str(split_dst))

        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        row_database = {
            "video_id": next_id,
            "label_display": label_display,
            "label_slug": label_slug,
            "label_id": label_id,
            "file_name": final_name,
            "file_ext": ext,
            "relative_path": f"raw/{label_slug}/{final_name}",
            "full_path": str(raw_dst.resolve()),
            "created_at": created_at,
            "session_id": session_id,
            "camera_index": -1,
            "width": meta["width"],
            "height": meta["height"],
            "fps_est": meta["fps_est"],
            "frame_count": meta["frame_count"],
            "duration_sec": meta["duration_sec"],
            "valid": meta["valid"],
            "codec": meta["codec"],
            "split": chosen_split,
        }

        row_split = row_database.copy()
        row_split["file_name"] = split_final_name
        row_split["relative_path"] = f"{chosen_split}/{label_slug}/{split_final_name}"
        row_split["full_path"] = str(split_dst.resolve())

        rows_for_database.append(row_database)
        rows_for_split.append(row_split)

        print(f"[OK] {src.name} -> raw/{label_slug}/{final_name} -> {chosen_split}/{label_slug}/{split_final_name}")
        next_id += 1

    if not rows_for_database:
        print("\n⚠️ Không có video hợp lệ nào được thêm.")
        return

    # 3. Cập nhật database.csv
    df_new = pd.DataFrame(rows_for_database)

    for col in DATABASE_COLUMNS:
        if col not in df.columns:
            df[col] = ""
        if col not in df_new.columns:
            df_new[col] = ""

    df_final = pd.concat([df[DATABASE_COLUMNS], df_new[DATABASE_COLUMNS]], ignore_index=True)
    df_final.to_csv(database_csv, index=False, encoding="utf-8-sig")

    # 4. Cập nhật datatrain/datatest và database_split.csv
    append_rows_to_csv(datatrain_csv if chosen_split == "train" else datatest_csv, rows_for_split)
    append_rows_to_csv(database_split_csv, rows_for_split)

    print(f"\n✅ Đã thêm {len(rows_for_database)} video.")
    print(f"Database gốc   : {database_csv}")
    print(f"CSV split tổng : {database_split_csv}")
    print("\nGợi ý: chạy lại preprocess để cập nhật processed_manifest.")


if __name__ == "__main__":
    main()
