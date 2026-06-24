import re
import unicodedata
import pandas as pd
from pathlib import Path


# ==========================================================
# TRAIN / TEST DATA STATISTICS - NORMALIZED LABEL VERSION
# ==========================================================
# File này chỉ thống kê so sánh train và test.
# Không sửa dữ liệu, không lưu file mới.
#
# Điểm quan trọng:
# - Không group trực tiếp theo label_display.
# - Group theo nhãn đã chuẩn hóa để tránh tách:
#     "biet on" và "biết ơn"
#     "hut thuoc la" và "hút thuốc lá"
#     "con bo" và "con bò"


# ==========================================================
# PATH
# ==========================================================
DATASET_ROOT = Path(__file__).resolve().parent
SPLIT_CSV_PATH = DATASET_ROOT / "split_dataset" / "database_split.csv"


# ==========================================================
# HELPERS
# ==========================================================
def print_section(title):
    print("\n" + "=" * 10 + f" {title} " + "=" * 10)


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
    0007_biet_on -> biet_on
    0011_biet_on -> biet_on
    """
    label_slug = str(label_slug).strip()
    parts = label_slug.split("_", 1)

    if len(parts) == 2 and parts[0].isdigit():
        return parts[1]

    return label_slug


def make_label_key(row):
    """
    Ưu tiên label_slug vì folder train/test đang theo label_slug.
    Nếu không có label_slug thì dùng label_display đã chuẩn hóa.
    """
    label_slug = str(row.get("label_slug", "")).strip()

    if label_slug:
        return slug_suffix(label_slug)

    label_display = str(row.get("label_display", "")).strip()
    return slugify(label_display)


def load_split_csv():
    if not SPLIT_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file split CSV:\n{SPLIT_CSV_PATH}\n"
            "Hãy kiểm tra thư mục split_dataset hoặc chạy script chia train/test trước."
        )

    return pd.read_csv(SPLIT_CSV_PATH, encoding="utf-8-sig")


# ==========================================================
# MAIN
# ==========================================================
def main():
    df = load_split_csv()

    print_section("TRAIN / TEST STATISTICS")
    print("CSV:", SPLIT_CSV_PATH)
    print("Tổng dòng:", len(df))

    if len(df) == 0:
        print("❌ File database_split.csv đang rỗng.")
        return

    if "split" not in df.columns:
        print("❌ CSV không có cột split. Chưa thể so sánh train/test.")
        return

    if "label_slug" not in df.columns and "label_display" not in df.columns:
        print("❌ CSV thiếu cả label_slug và label_display.")
        return

    df["split"] = df["split"].fillna("").astype(str).str.strip().str.lower()

    # Tạo label_key chuẩn hóa
    df["label_key"] = df.apply(make_label_key, axis=1)

    # Chỉ lấy train/test
    df_tt = df[df["split"].isin(["train", "test"])].copy()

    if len(df_tt) == 0:
        print("❌ Không có dòng train/test nào trong database_split.csv.")
        return

    train_count = int((df_tt["split"] == "train").sum())
    test_count = int((df_tt["split"] == "test").sum())
    total_tt = train_count + test_count

    print("\nTổng train:", train_count)
    print("Tổng test :", test_count)
    print("Tổng train + test:", total_tt)

    if total_tt > 0:
        print("Tỷ lệ train:", round(train_count / total_tt * 100, 2), "%")
        print("Tỷ lệ test :", round(test_count / total_tt * 100, 2), "%")

    # ======================================================
    # LABEL x TRAIN / TEST
    # ======================================================
    print_section("LABEL x TRAIN / TEST")

    table = pd.crosstab(
        df_tt["label_key"],
        df_tt["split"]
    )

    for col in ["train", "test"]:
        if col not in table.columns:
            table[col] = 0

    table = table[["train", "test"]]
    table["total"] = table["train"] + table["test"]

    table["test/train"] = table.apply(
        lambda row: round(row["test"] / row["train"], 3) if row["train"] > 0 else None,
        axis=1
    )

    table = table.sort_values("total", ascending=False)

    print(table)

    print("\nSố nhãn sau khi chuẩn hóa:", len(table))

    # ======================================================
    # CHECK DUPLICATE DISPLAY
    # ======================================================
    print_section("DUPLICATE DISPLAY CHECK")

    display_variants = {}

    for _, row in df_tt.iterrows():
        key = row["label_key"]
        display = str(row.get("label_display", "")).strip()
        slug = str(row.get("label_slug", "")).strip()

        if key not in display_variants:
            display_variants[key] = {
                "display": set(),
                "slug": set(),
            }

        if display:
            display_variants[key]["display"].add(display)

        if slug:
            display_variants[key]["slug"].add(slug)

    duplicated_names = {
        k: v for k, v in display_variants.items()
        if len(v["display"]) > 1 or len(v["slug"]) > 1
    }

    if duplicated_names:
        print("⚠️ Có nhãn đang bị nhiều cách ghi khác nhau:")
        for key, info in duplicated_names.items():
            print(f"\n- {key}")
            print("  label_display:", sorted(info["display"]))
            print("  label_slug   :", sorted(info["slug"]))
    else:
        print("✅ Không thấy nhãn bị trùng cách ghi.")

    # ======================================================
    # CHECK
    # ======================================================
    print_section("CHECK")

    no_train = table[table["train"] == 0]
    no_test = table[table["test"] == 0]

    if len(no_train) > 0:
        print("❌ Nhãn thiếu train:")
        print(no_train)
    else:
        print("✅ Mỗi nhãn đều có train.")

    if len(no_test) > 0:
        print("\n⚠️ Nhãn thiếu test:")
        print(no_test)
    else:
        print("✅ Mỗi nhãn đều có test.")

    # ======================================================
    # BALANCE
    # ======================================================
    print_section("BALANCE")

    train_nonzero = table[table["train"] > 0]["train"]

    if len(train_nonzero) > 0:
        max_train_label = train_nonzero.idxmax()
        min_train_label = train_nonzero.idxmin()

        max_train = int(train_nonzero.max())
        min_train = int(train_nonzero.min())
        train_ratio = max_train / max(min_train, 1)

        print(f"Lớp train nhiều nhất: {max_train_label} = {max_train}")
        print(f"Lớp train ít nhất   : {min_train_label} = {min_train}")
        print("Tỷ lệ lệch train:", round(train_ratio, 2), "x")

        if train_ratio >= 3:
            print("⚠️ Train đang lệch lớp khá nhiều.")
        else:
            print("✅ Train tương đối cân bằng.")

    test_nonzero = table[table["test"] > 0]["test"]

    if len(test_nonzero) > 0:
        max_test_label = test_nonzero.idxmax()
        min_test_label = test_nonzero.idxmin()

        max_test = int(test_nonzero.max())
        min_test = int(test_nonzero.min())
        test_ratio = max_test / max(min_test, 1)

        print(f"\nLớp test nhiều nhất: {max_test_label} = {max_test}")
        print(f"Lớp test ít nhất   : {min_test_label} = {min_test}")
        print("Tỷ lệ lệch test:", round(test_ratio, 2), "x")

        if test_ratio >= 3:
            print("⚠️ Test đang lệch lớp khá nhiều.")
        else:
            print("✅ Test tương đối cân bằng.")

    # ======================================================
    # RECOMMENDATION
    # ======================================================
    print_section("RECOMMENDATION")

    if train_count == 0:
        print("❌ Chưa có train. Cần chia dataset trước.")
    elif test_count == 0:
        print("❌ Chưa có test. Không thể đánh giá/so sánh model.")
    else:
        print("✅ Đã có train và test.")

    if len(no_test) > 0:
        print("⚠️ Nên bổ sung test cho các nhãn thiếu test.")
    else:
        print("✅ Không có nhãn thiếu test sau khi chuẩn hóa tên nhãn.")

    if len(no_train) > 0:
        print("❌ Cần bổ sung train cho các nhãn thiếu train.")

    if duplicated_names:
        print("⚠️ Nên chuẩn hóa lại label_display/label_slug trong CSV để tránh trùng tên hiển thị.")

    print("\n✅ DONE - chỉ thống kê train/test, không lưu file")


if __name__ == "__main__":
    main()
