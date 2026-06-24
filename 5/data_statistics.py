import ast
from pathlib import Path

import numpy as np
import pandas as pd


# =========================================
# CHECK PROCESSED DATA STATS - LABEL_ID - NO VALIDATION VERSION
# =========================================
# File này chỉ đọc processed_manifest.csv và in thống kê.
# Không sửa dữ liệu, không train, không lưu file mới.
#
# Chuẩn mới:
# - Ưu tiên thống kê theo label_id.
# - label_display chỉ dùng để hiển thị tên nhãn đẹp.
# - Pipeline mới KHÔNG dùng validation.
# - Train dùng split=train.
# - Test dùng split=test để đánh giá cuối.
#
# Kiểm tra:
# - status ok/failed/skipped.
# - label_id consistency.
# - split train/test.
# - nhãn thiếu train/test.
# - mất cân bằng dữ liệu.
# - seq_len quá ngắn.
# - hand presence thấp.
# - quality video.
# - duplicate video_id/feature_file.
# - feature file tồn tại.
# - kiểm tra shape mẫu của .npy.


# =========================================
# PATH
# =========================================
PROCESSED_DIR = Path(r"D:\TESTTT\2\processed_arm_xyz_10fps_var")
MANIFEST_PATH = PROCESSED_DIR / "processed_manifest.csv"
SEQUENCE_DIR = PROCESSED_DIR / "sequences"


# =========================================
# CONFIG
# =========================================
EXPECTED_SPLITS = ["train", "test"]
OPTIONAL_SPLITS = ["val"]

FRAME_FEAT_DIM = 146

SHORT_SEQ_THRESHOLD = 3
LOW_HAND_RATIO_THRESHOLD = 0.2
IMBALANCE_WARNING_RATIO = 3.0

CHECK_FEATURE_FILES_EXIST = True
CHECK_NPY_SHAPE_SAMPLE = True
NPY_SHAPE_CHECK_LIMIT = 50


# =========================================
# HELPERS
# =========================================
def print_section(title: str):
    print("\n" + "=" * 12 + f" {title} " + "=" * 12)


def get_existing_columns(df, columns):
    return [col for col in columns if col in df.columns]


def safe_value_counts(series):
    return series.value_counts(dropna=False)


def to_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def resolve_feature_path(feature_file):
    feature_file = str(feature_file).strip()

    if not feature_file:
        return None

    p = Path(feature_file)

    if p.is_absolute() and p.exists():
        return p

    p1 = PROCESSED_DIR / feature_file
    if p1.exists():
        return p1

    p2 = SEQUENCE_DIR / feature_file
    if p2.exists():
        return p2

    matches = list(SEQUENCE_DIR.rglob(Path(feature_file).name))
    if matches:
        return matches[0]

    return None


def make_label_key_columns(df):
    """
    Tạo cột label_key để group ổn định theo label_id.
    Nếu thiếu label_id thì fallback về label_display/label_slug.
    """
    df = df.copy()

    if "label_id" in df.columns:
        label_id_num = pd.to_numeric(df["label_id"], errors="coerce")
        df["label_id_norm"] = label_id_num.astype("Int64")
    else:
        df["label_id_norm"] = pd.Series([pd.NA] * len(df), dtype="Int64")

    if "label_display" not in df.columns:
        df["label_display"] = ""

    if "label_slug" not in df.columns:
        df["label_slug"] = ""

    df["label_display"] = df["label_display"].fillna("").astype(str).str.strip()
    df["label_slug"] = df["label_slug"].fillna("").astype(str).str.strip()

    def build_key(row):
        label_id = row.get("label_id_norm")

        if pd.notna(label_id):
            return f"id_{int(label_id):04d}"

        display = str(row.get("label_display", "")).strip()
        if display:
            return f"display_{display}"

        slug = str(row.get("label_slug", "")).strip()
        if slug:
            return f"slug_{slug}"

        return "unknown"

    def build_name(row):
        display = str(row.get("label_display", "")).strip()
        label_id = row.get("label_id_norm")
        slug = str(row.get("label_slug", "")).strip()

        if display and pd.notna(label_id):
            return f"{display} [id={int(label_id)}]"

        if display:
            return display

        if slug and pd.notna(label_id):
            return f"{slug} [id={int(label_id)}]"

        if pd.notna(label_id):
            return f"label_id={int(label_id)}"

        return "unknown"

    df["label_key"] = df.apply(build_key, axis=1)
    df["label_name"] = df.apply(build_name, axis=1)

    return df


def parse_feature_shape(shape_text):
    if shape_text is None:
        return None

    shape_text = str(shape_text).strip()

    if not shape_text:
        return None

    try:
        obj = ast.literal_eval(shape_text)
        if isinstance(obj, tuple):
            return obj
        if isinstance(obj, list):
            return tuple(obj)
    except Exception:
        return None

    return None


def print_df_head(df, cols, n=20):
    show_cols = get_existing_columns(df, cols)

    if show_cols:
        print(df[show_cols].head(n))
    else:
        print("(Không có cột phù hợp để hiển thị)")


# =========================================
# LOAD DATA
# =========================================
def load_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy manifest: {MANIFEST_PATH}")

    return pd.read_csv(MANIFEST_PATH, encoding="utf-8-sig")


# =========================================
# MAIN
# =========================================
def main():
    df = load_manifest()

    print_section("DATA OVERVIEW")
    print("Manifest path:", MANIFEST_PATH)
    print("Processed dir :", PROCESSED_DIR)
    print("Total rows in manifest:", len(df))
    print("Columns:", list(df.columns))

    # =========================================
    # STATUS SUMMARY
    # =========================================
    print_section("STATUS SUMMARY")

    if "status" in df.columns:
        print(safe_value_counts(df["status"]))
        df_ok = df[df["status"].astype(str).str.lower() == "ok"].copy()
    else:
        print("[WARN] Manifest không có cột status. Sẽ coi toàn bộ là usable.")
        df_ok = df.copy()

    print("\nUsable samples (status=ok):", len(df_ok))

    if len(df_ok) == 0:
        print("\n❌ Không có sample usable. Hãy kiểm tra bước preprocess.")
        return

    # =========================================
    # NORMALIZE LABEL + SPLIT
    # =========================================
    df_ok = make_label_key_columns(df_ok)

    if "split" not in df_ok.columns:
        print("\n[WARN] Manifest không có cột split. Tạo split rỗng.")
        df_ok["split"] = ""

    df_ok["split"] = df_ok["split"].fillna("").astype(str).str.strip().str.lower()

    # =========================================
    # LABEL CONSISTENCY CHECK
    # =========================================
    print_section("LABEL CONSISTENCY CHECK")

    if "label_id" not in df_ok.columns:
        print("❌ Manifest thiếu cột label_id. Nên chạy lại 02_preprocess bản label_id.")
    else:
        invalid_label_id = df_ok[df_ok["label_id_norm"].isna()]
        print("Rows missing/invalid label_id:", len(invalid_label_id))

        if len(invalid_label_id) > 0:
            print_df_head(
                invalid_label_id,
                ["video_id", "label_display", "label_slug", "label_id", "split", "feature_file"]
            )

    display_per_id = (
        df_ok[df_ok["label_id_norm"].notna()]
        .groupby("label_id_norm")["label_display"]
        .nunique()
        .sort_values(ascending=False)
    )

    inconsistent_ids = display_per_id[display_per_id > 1]

    if len(inconsistent_ids) > 0:
        print("\n⚠️ Một số label_id có nhiều label_display khác nhau:")
        print(inconsistent_ids)

        for label_id in inconsistent_ids.index.tolist()[:10]:
            sub = df_ok[df_ok["label_id_norm"] == label_id]
            print(f"\nlabel_id={label_id} displays:")
            print(sub[["label_display", "label_slug"]].drop_duplicates().head(20))
    else:
        print("✅ Mỗi label_id chỉ có 1 label_display trong manifest usable.")

    ids_per_display = (
        df_ok[df_ok["label_display"].astype(str).str.strip() != ""]
        .groupby("label_display")["label_id_norm"]
        .nunique()
        .sort_values(ascending=False)
    )

    inconsistent_display = ids_per_display[ids_per_display > 1]

    if len(inconsistent_display) > 0:
        print("\n⚠️ Một số label_display đang map tới nhiều label_id:")
        print(inconsistent_display)
    else:
        print("✅ Mỗi label_display chỉ map tới 1 label_id.")

    # =========================================
    # SPLIT SUMMARY
    # =========================================
    print_section("SPLIT SUMMARY")

    split_counts_all = df_ok["split"].value_counts(dropna=False)
    print("\nAll split values:")
    print(split_counts_all)

    split_counts = df_ok["split"].value_counts().reindex(EXPECTED_SPLITS, fill_value=0)

    print("\nTrain/Test only:")
    print(split_counts)
    print("Total train/test:", int(split_counts.sum()))

    optional_counts = df_ok["split"].value_counts().reindex(OPTIONAL_SPLITS, fill_value=0)

    if int(optional_counts.sum()) > 0:
        print("\nOptional split values:")
        print(optional_counts)
        print("ℹ️ Pipeline no-val hiện tại sẽ bỏ qua split='val' khi train.")

    known_splits = EXPECTED_SPLITS + OPTIONAL_SPLITS
    unknown_split_df = df_ok[~df_ok["split"].isin(known_splits)]

    if len(unknown_split_df) > 0:
        print("\n[WARN] Có dòng split rỗng hoặc split lạ:")
        print(unknown_split_df["split"].value_counts(dropna=False))
        print("Số dòng split rỗng/lạ:", len(unknown_split_df))

    # =========================================
    # LABEL x SPLIT DISTRIBUTION
    # =========================================
    print_section("LABEL x SPLIT DISTRIBUTION")

    label_names = (
        df_ok[["label_key", "label_name"]]
        .drop_duplicates()
        .set_index("label_key")["label_name"]
        .to_dict()
    )

    label_split_table = pd.crosstab(df_ok["label_key"], df_ok["split"])

    for col in EXPECTED_SPLITS + OPTIONAL_SPLITS:
        if col not in label_split_table.columns:
            label_split_table[col] = 0

    label_split_table = label_split_table[EXPECTED_SPLITS + OPTIONAL_SPLITS]
    label_split_table["total"] = label_split_table.sum(axis=1)
    label_split_table.insert(
        0,
        "label",
        [label_names.get(k, k) for k in label_split_table.index]
    )
    label_split_table = label_split_table.sort_values("total", ascending=False)

    print(label_split_table)

    # =========================================
    # TRAIN / TEST COVERAGE CHECK
    # =========================================
    print_section("TRAIN / TEST COVERAGE CHECK")

    no_train = label_split_table[label_split_table["train"] == 0]
    no_test = label_split_table[label_split_table["test"] == 0]

    if len(no_train) > 0:
        print("\n❌ Các nhãn không có mẫu TRAIN:")
        print(no_train[["label", "train", "test", "total"]])
    else:
        print("✅ Mỗi nhãn đều có ít nhất 1 mẫu train.")

    if len(no_test) > 0:
        print("\n⚠️ Các nhãn không có mẫu TEST:")
        print(no_test[["label", "train", "test", "total"]])
    else:
        print("✅ Mỗi nhãn đều có ít nhất 1 mẫu test.")

    # =========================================
    # IMBALANCE CHECK - TOTAL
    # =========================================
    print_section("IMBALANCE CHECK - TOTAL")

    max_samples = int(label_split_table["total"].max())
    min_samples = int(label_split_table["total"].min())
    ratio = max_samples / max(min_samples, 1)

    print("Max samples in a class:", max_samples)
    print("Min samples in a class:", min_samples)
    print("Ratio max/min:", round(ratio, 3))

    if ratio >= IMBALANCE_WARNING_RATIO:
        print("⚠️ Dataset tổng đang lệch khá nhiều giữa các lớp.")
    else:
        print("✅ Dataset tổng tương đối ổn.")

    # =========================================
    # IMBALANCE CHECK - TRAIN ONLY
    # =========================================
    print_section("IMBALANCE CHECK - TRAIN ONLY")

    train_counts = label_split_table["train"]
    train_nonzero = train_counts[train_counts > 0]

    if len(train_nonzero) > 0:
        max_train = int(train_nonzero.max())
        min_train = int(train_nonzero.min())
        train_ratio = max_train / max(min_train, 1)

        print("Max train samples in a class:", max_train)
        print("Min train samples in a class:", min_train)
        print("Train ratio max/min:", round(train_ratio, 3))

        if train_ratio >= IMBALANCE_WARNING_RATIO:
            print("⚠️ Train set đang lệch nhiều giữa các lớp.")
        else:
            print("✅ Train set tương đối cân bằng.")
    else:
        print("❌ Không có mẫu train nào.")

    # =========================================
    # IMBALANCE CHECK - TEST ONLY
    # =========================================
    print_section("IMBALANCE CHECK - TEST ONLY")

    test_counts = label_split_table["test"]
    test_nonzero = test_counts[test_counts > 0]

    if len(test_nonzero) > 0:
        max_test = int(test_nonzero.max())
        min_test = int(test_nonzero.min())
        test_ratio = max_test / max(min_test, 1)

        print("Max test samples in a class:", max_test)
        print("Min test samples in a class:", min_test)
        print("Test ratio max/min:", round(test_ratio, 3))

        if test_ratio >= IMBALANCE_WARNING_RATIO:
            print("⚠️ Test set đang lệch nhiều giữa các lớp.")
        else:
            print("✅ Test set tương đối cân bằng.")
    else:
        print("⚠️ Không có mẫu test nào.")

    # =========================================
    # SEQUENCE LENGTH SUMMARY
    # =========================================
    print_section("SEQUENCE LENGTH SUMMARY")

    if "seq_len" in df_ok.columns:
        seq_len = to_numeric(df_ok["seq_len"])
        seq_len_valid = seq_len.dropna()

        if len(seq_len_valid) == 0:
            print("Không có seq_len hợp lệ.")
        else:
            print("Min seq_len   :", int(seq_len_valid.min()))
            print("Max seq_len   :", int(seq_len_valid.max()))
            print("Mean seq_len  :", round(seq_len_valid.mean(), 2))
            print("Median seq_len:", round(seq_len_valid.median(), 2))

            short_df = df_ok[seq_len <= SHORT_SEQ_THRESHOLD]
            print(f"\nShort sequences <= {SHORT_SEQ_THRESHOLD} frames:", len(short_df))

            if len(short_df) > 0:
                print_df_head(
                    short_df,
                    [
                        "video_id",
                        "label_name",
                        "label_id",
                        "label_slug",
                        "split",
                        "seq_len",
                        "feature_file",
                        "source_relative_path",
                    ]
                )
    else:
        print("[WARN] Manifest không có cột seq_len.")

    # =========================================
    # FEATURE SHAPE SUMMARY
    # =========================================
    print_section("FEATURE SHAPE SUMMARY")

    if "feature_shape" in df_ok.columns:
        shapes = df_ok["feature_shape"].apply(parse_feature_shape)
        valid_shapes = shapes.dropna()

        print("Rows with valid feature_shape:", len(valid_shapes))

        bad_shape_rows = []

        for idx, shape in shapes.items():
            if shape is None:
                continue

            if len(shape) != 2 or int(shape[1]) != FRAME_FEAT_DIM:
                bad_shape_rows.append(idx)

        print("Rows with bad feature_shape:", len(bad_shape_rows))

        if bad_shape_rows:
            bad_df = df_ok.loc[bad_shape_rows]
            print_df_head(
                bad_df,
                ["video_id", "label_name", "split", "feature_shape", "feature_file"]
            )
    else:
        print("[WARN] Manifest không có cột feature_shape.")

    # =========================================
    # HAND PRESENCE SUMMARY
    # =========================================
    print_section("HAND PRESENCE SUMMARY")

    presence_cols = [
        "left_presence_ratio",
        "right_presence_ratio",
        "both_hands_ratio",
        "any_hand_ratio",
    ]

    existing_presence_cols = get_existing_columns(df_ok, presence_cols)

    if existing_presence_cols:
        for col in existing_presence_cols:
            values = to_numeric(df_ok[col]).dropna()

            if len(values) == 0:
                continue

            print(
                f"{col}: "
                f"mean={values.mean():.4f}, "
                f"min={values.min():.4f}, "
                f"max={values.max():.4f}"
            )

        if "any_hand_ratio" in df_ok.columns:
            any_hand = to_numeric(df_ok["any_hand_ratio"])
            low_hand_df = df_ok[any_hand < LOW_HAND_RATIO_THRESHOLD]

            print(f"\nLow any_hand_ratio < {LOW_HAND_RATIO_THRESHOLD}:", len(low_hand_df))

            if len(low_hand_df) > 0:
                print_df_head(
                    low_hand_df,
                    [
                        "video_id",
                        "label_name",
                        "label_id",
                        "label_slug",
                        "split",
                        "any_hand_ratio",
                        "feature_file",
                        "source_relative_path",
                    ]
                )
    else:
        print("[WARN] Manifest không có các cột hand presence ratio.")

    # =========================================
    # QUALITY SUMMARY
    # =========================================
    print_section("QUALITY SUMMARY")

    quality_cols = ["blur_avg", "brightness_avg", "highlight_ratio_avg"]
    existing_quality_cols = get_existing_columns(df_ok, quality_cols)

    if existing_quality_cols:
        for col in existing_quality_cols:
            values = to_numeric(df_ok[col]).dropna()

            if len(values) == 0:
                continue

            print(
                f"{col}: "
                f"mean={values.mean():.4f}, "
                f"min={values.min():.4f}, "
                f"max={values.max():.4f}"
            )
    else:
        print("[WARN] Manifest không có các cột quality.")

    # =========================================
    # DUPLICATE CHECK
    # =========================================
    print_section("DUPLICATE CHECK")

    if "video_id" in df_ok.columns:
        dup_video_id = df_ok[df_ok.duplicated("video_id", keep=False)]
        print("Duplicate video_id rows:", len(dup_video_id))

        if len(dup_video_id) > 0:
            print_df_head(
                dup_video_id,
                ["video_id", "label_name", "label_id", "split", "feature_file"]
            )
    else:
        print("[WARN] Manifest không có cột video_id.")

    if "feature_file" in df_ok.columns:
        dup_feature = df_ok[df_ok.duplicated("feature_file", keep=False)]
        print("Duplicate feature_file rows:", len(dup_feature))

        if len(dup_feature) > 0:
            print_df_head(
                dup_feature,
                ["video_id", "label_name", "label_id", "split", "feature_file"]
            )
    else:
        print("[WARN] Manifest không có cột feature_file.")

    # =========================================
    # FEATURE FILE EXISTENCE CHECK
    # =========================================
    print_section("FEATURE FILE EXISTENCE CHECK")

    missing_feature_rows = []

    if CHECK_FEATURE_FILES_EXIST and "feature_file" in df_ok.columns:
        for idx, row in df_ok.iterrows():
            feature_path = resolve_feature_path(row.get("feature_file", ""))

            if feature_path is None or not feature_path.exists():
                missing_feature_rows.append(idx)

        print("Missing feature files:", len(missing_feature_rows))

        if missing_feature_rows:
            missing_df = df_ok.loc[missing_feature_rows]
            print_df_head(
                missing_df,
                ["video_id", "label_name", "split", "feature_file"]
            )
    else:
        print("[SKIP] Không kiểm tra feature file.")

    # =========================================
    # NPY SHAPE SAMPLE CHECK
    # =========================================
    print_section("NPY SHAPE SAMPLE CHECK")

    if CHECK_NPY_SHAPE_SAMPLE and "feature_file" in df_ok.columns:
        checked = 0
        bad_npy = []

        for idx, row in df_ok.iterrows():
            if checked >= NPY_SHAPE_CHECK_LIMIT:
                break

            feature_path = resolve_feature_path(row.get("feature_file", ""))

            if feature_path is None or not feature_path.exists():
                continue

            try:
                arr = np.load(feature_path, mmap_mode="r")

                if arr.ndim != 2 or arr.shape[1] != FRAME_FEAT_DIM:
                    bad_npy.append((idx, str(feature_path), tuple(arr.shape)))

                checked += 1

            except Exception as e:
                bad_npy.append((idx, str(feature_path), f"load_error: {e}"))
                checked += 1

        print(f"Checked npy files: {checked}")
        print("Bad npy shape/load:", len(bad_npy))

        if bad_npy:
            for item in bad_npy[:20]:
                print(item)
    else:
        print("[SKIP] Không kiểm tra npy shape.")

    # =========================================
    # RECOMMENDATION
    # =========================================
    print_section("RECOMMENDATION")

    train_total = int(split_counts.get("train", 0))
    test_total = int(split_counts.get("test", 0))

    if train_total == 0:
        print("❌ Không có train sample. Không train được model.")
    else:
        print("✅ Có train sample.")

    if test_total == 0:
        print("⚠️ Không có test sample. Không so sánh LSTM/GRU bằng test được.")
    else:
        print("✅ Có test sample để so sánh model.")

    if len(no_test) > 0:
        print("⚠️ Nên bổ sung test cho các nhãn chưa có test để đánh giá công bằng.")

    if len(no_train) > 0:
        print("❌ Cần bổ sung train cho các nhãn chưa có train.")

    if len(unknown_split_df) > 0:
        print("⚠️ Có split rỗng/lạ. Nếu muốn train/test sạch, nên xử lý lại split.")

    if len(inconsistent_ids) > 0 or len(inconsistent_display) > 0:
        print("⚠️ Có dấu hiệu nhãn chưa đồng bộ. Nên chạy lại 02_preprocess sau khi sửa label_map.json.")

    if int(optional_counts.sum()) > 0:
        print("ℹ️ Có split='val', nhưng pipeline train no-val hiện tại sẽ bỏ qua val.")

    if CHECK_FEATURE_FILES_EXIST and missing_feature_rows:
        print("❌ Có feature_file bị thiếu. Cần chạy lại preprocess hoặc kiểm tra đường dẫn.")

    print("\n✅ DONE - chỉ in thống kê, không lưu file")


if __name__ == "__main__":
    main()