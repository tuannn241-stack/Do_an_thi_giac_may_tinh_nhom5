import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

#   - Chỉ so sánh trên test set.
#   - Không dùng val.
#   - Chọn best model theo test Accuracy.
#   - Nếu Accuracy bằng nhau, chọn theo F1_macro.
#   - Nếu vẫn bằng nhau, ưu tiên BiLSTM.


# =========================================================
# PATH
# =========================================================
LSTM_DIR = Path(r"D:\TESTTT\5\lstm")
GRU_DIR = Path(r"D:\TESTTT\5\gru")

LSTM_SUMMARY_PATH = LSTM_DIR / "train_summary.json"
GRU_SUMMARY_PATH = GRU_DIR / "gru_train_summary.json"

LSTM_TRAIN_LABEL_MAP_PATH = LSTM_DIR / "train_label_map.json"
GRU_TRAIN_LABEL_MAP_PATH = GRU_DIR / "gru_train_label_map.json"

OUTPUT_DIR = Path(r"D:\TESTTT\5\comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS_CSV_PATH = OUTPUT_DIR / "metrics_table.csv"
PER_CLASS_CSV_PATH = OUTPUT_DIR / "per_class_metrics.csv"
CHART_PATH = OUTPUT_DIR / "comparison_chart.png"
LSTM_CM_PATH = OUTPUT_DIR / "confusion_matrix_lstm.png"
GRU_CM_PATH = OUTPUT_DIR / "confusion_matrix_gru.png"
BEST_MODEL_JSON_PATH = OUTPUT_DIR / "best_model_summary.json"


# =========================================================
# JSON HELPERS
# =========================================================
def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {path}")

    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_json_optional(path: Path, default=None):
    if default is None:
        default = {}

    if not path.exists():
        return default

    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8-sig") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =========================================================
# TEST DATA HELPERS
# =========================================================
def get_test_data(summary, model_name):
    y_true = summary.get("test_targets")
    y_pred = summary.get("test_preds")

    if y_true is None or y_pred is None:
        raise RuntimeError(
            f"{model_name} chưa có test_targets/test_preds. "
            "Hãy đảm bảo file train có test set và đã chạy đánh giá test."
        )

    if len(y_true) == 0 or len(y_pred) == 0:
        raise RuntimeError(
            f"{model_name} có test_targets/test_preds rỗng. "
            "Hãy kiểm tra processed_manifest.csv có split='test' hay không."
        )

    if len(y_true) != len(y_pred):
        raise RuntimeError(
            f"{model_name} có số lượng test_targets và test_preds không khớp: "
            f"{len(y_true)} vs {len(y_pred)}"
        )

    y_true = [int(x) for x in y_true]
    y_pred = [int(x) for x in y_pred]

    return y_true, y_pred


def compute_metrics(summary, model_name):
    y_true, y_pred = get_test_data(summary, model_name)

    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "Recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "F1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "F1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


# =========================================================
# LABEL HELPERS
# =========================================================
def normalize_idx_dict(d):
    """
    JSON thường lưu key dạng string.
    Hàm này chuẩn hóa về {int: value}.
    """
    out = {}

    if not isinstance(d, dict):
        return out

    for k, v in d.items():
        try:
            out[int(k)] = v
        except Exception:
            pass

    return out


def get_num_classes(summary, y_true=None, y_pred=None):
    num_classes = summary.get("num_classes")

    if num_classes is not None:
        try:
            return int(num_classes)
        except Exception:
            pass

    idx_to_label_info = summary.get("idx_to_label_info", {})
    if isinstance(idx_to_label_info, dict) and len(idx_to_label_info) > 0:
        return len(idx_to_label_info)

    idx_to_label = summary.get("idx_to_label", {})
    if isinstance(idx_to_label, dict) and len(idx_to_label) > 0:
        return len(idx_to_label)

    max_idx = -1

    if y_true:
        max_idx = max(max_idx, max(int(x) for x in y_true))

    if y_pred:
        max_idx = max(max_idx, max(int(x) for x in y_pred))

    return max_idx + 1


def get_labels_from_summary(summary, train_label_map=None):
    """
    Lấy danh sách label theo class index.

    Ưu tiên:
    1. summary["idx_to_label_info"][idx]["label_display"]
    2. summary["idx_to_label"]
    3. train_label_map["idx_to_label_info"]
    4. train_label_map["idx_to_label"]
    5. class_0, class_1, ...
    """
    if train_label_map is None:
        train_label_map = {}

    y_true = summary.get("test_targets") or []
    y_pred = summary.get("test_preds") or []
    num_classes = get_num_classes(summary, y_true, y_pred)

    idx_to_label_info = normalize_idx_dict(summary.get("idx_to_label_info", {}))

    if idx_to_label_info:
        labels = []

        for i in range(num_classes):
            item = idx_to_label_info.get(i, {})

            if isinstance(item, dict):
                labels.append(str(item.get("label_display", f"class_{i}")))
            else:
                labels.append(f"class_{i}")

        return labels

    idx_to_label = normalize_idx_dict(summary.get("idx_to_label", {}))

    if idx_to_label:
        return [
            str(idx_to_label.get(i, f"class_{i}"))
            for i in range(num_classes)
        ]

    idx_to_label_info = normalize_idx_dict(
        train_label_map.get("idx_to_label_info", {})
    )

    if idx_to_label_info:
        labels = []

        for i in range(num_classes):
            item = idx_to_label_info.get(i, {})

            if isinstance(item, dict):
                labels.append(str(item.get("label_display", f"class_{i}")))
            else:
                labels.append(f"class_{i}")

        return labels

    idx_to_label = normalize_idx_dict(train_label_map.get("idx_to_label", {}))

    if idx_to_label:
        return [
            str(idx_to_label.get(i, f"class_{i}"))
            for i in range(num_classes)
        ]

    return [f"class_{i}" for i in range(num_classes)]


def get_label_ids_from_summary(summary, train_label_map=None):
    if train_label_map is None:
        train_label_map = {}

    y_true = summary.get("test_targets") or []
    y_pred = summary.get("test_preds") or []
    num_classes = get_num_classes(summary, y_true, y_pred)

    idx_to_label_id = normalize_idx_dict(summary.get("idx_to_label_id", {}))

    if not idx_to_label_id:
        idx_to_label_id = normalize_idx_dict(
            train_label_map.get("idx_to_label_id", {})
        )

    if idx_to_label_id:
        return [
            int(idx_to_label_id.get(i, i))
            for i in range(num_classes)
        ]

    return list(range(num_classes))


def check_class_compatibility(lstm_summary, gru_summary, lstm_map, gru_map):
    lstm_labels = get_labels_from_summary(lstm_summary, lstm_map)
    gru_labels = get_labels_from_summary(gru_summary, gru_map)

    lstm_label_ids = get_label_ids_from_summary(lstm_summary, lstm_map)
    gru_label_ids = get_label_ids_from_summary(gru_summary, gru_map)

    warnings = []

    if len(lstm_labels) != len(gru_labels):
        warnings.append(
            f"Số class khác nhau: LSTM={len(lstm_labels)}, GRU={len(gru_labels)}"
        )

    if lstm_label_ids != gru_label_ids:
        warnings.append(
            f"Danh sách label_id khác nhau: LSTM={lstm_label_ids}, GRU={gru_label_ids}"
        )

    if lstm_labels != gru_labels:
        warnings.append(
            f"Danh sách label_display khác nhau: LSTM={lstm_labels}, GRU={gru_labels}"
        )

    return warnings


# =========================================================
# REPORT HELPERS
# =========================================================
def build_per_class_report(summary, train_label_map, model_name):
    y_true, y_pred = get_test_data(summary, model_name)
    labels = get_labels_from_summary(summary, train_label_map)
    num_classes = len(labels)
    class_indices = list(range(num_classes))

    report = classification_report(
        y_true,
        y_pred,
        labels=class_indices,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    rows = []

    for idx, label in enumerate(labels):
        item = report.get(label, {})

        rows.append({
            "model": model_name,
            "class_idx": idx,
            "label": label,
            "precision": float(item.get("precision", 0.0)),
            "recall": float(item.get("recall", 0.0)),
            "f1_score": float(item.get("f1-score", 0.0)),
            "support": int(item.get("support", 0)),
        })

    return rows


# =========================================================
# PLOT HELPERS
# =========================================================
def save_confusion_matrix(summary, train_label_map, model_name, save_path):
    y_true, y_pred = get_test_data(summary, model_name)
    labels = get_labels_from_summary(summary, train_label_map)

    num_classes = len(labels)
    class_indices = list(range(num_classes))

    cm = confusion_matrix(y_true, y_pred, labels=class_indices)
    row_sum = cm.sum(axis=1, keepdims=True)

    cm_percent = np.divide(
        cm.astype("float"),
        row_sum,
        out=np.zeros_like(cm, dtype=float),
        where=row_sum != 0,
    )

    annot = np.empty_like(cm, dtype=object)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n{cm_percent[i, j]:.2f}"

    plt.figure(
        figsize=(
            max(10, num_classes * 0.7),
            max(8, num_classes * 0.55)
        )
    )

    sns.heatmap(
        cm_percent,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
    )

    plt.xlabel("Dự đoán")
    plt.ylabel("Nhãn thật")
    plt.title(
        f"{model_name} - Ma trận nhầm lẫn trên tập test\n"
        "Ô = số lượng / tỷ lệ theo hàng"
    )
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.savefig(save_path, bbox_inches="tight", dpi=180)
    plt.close()


def save_comparison_chart(df, save_path):
    plt.figure(figsize=(10, 6))

    x = np.arange(len(df))
    width = 0.38

    plt.bar(
        x - width / 2,
        df["BiLSTM"],
        width=width,
        label="BiLSTM"
    )

    plt.bar(
        x + width / 2,
        df["BiGRU"],
        width=width,
        label="BiGRU"
    )

    plt.xticks(x, df["Metric"], rotation=30, ha="right")
    plt.ylim(0, 1.0)
    plt.ylabel("Điểm số")
    plt.title("So sánh BiLSTM và BiGRU trên tập test")
    plt.legend()

    plt.savefig(save_path, bbox_inches="tight", dpi=180)
    plt.close()


# =========================================================
# BEST MODEL
# =========================================================
def choose_best_model(lstm_summary, gru_summary, lstm_metrics, gru_metrics):
    """
    Ưu tiên chọn theo test Accuracy.
    Nếu Accuracy bằng nhau thì chọn theo F1_macro.
    Nếu vẫn bằng nhau thì ưu tiên BiLSTM.
    """
    lstm_test_acc = lstm_summary.get("test_acc")
    gru_test_acc = gru_summary.get("test_acc")

    if lstm_test_acc is None:
        lstm_test_acc = lstm_metrics.get("Accuracy")

    if gru_test_acc is None:
        gru_test_acc = gru_metrics.get("Accuracy")

    lstm_f1 = lstm_metrics.get("F1_macro")
    gru_f1 = gru_metrics.get("F1_macro")

    if gru_test_acc > lstm_test_acc:
        return "BiGRU", "BiGRU có test_acc cao hơn."

    if gru_test_acc < lstm_test_acc:
        return "BiLSTM", "BiLSTM có test_acc cao hơn."

    if gru_f1 > lstm_f1:
        return "BiGRU", "Hai model có test_acc bằng nhau, BiGRU có F1_macro cao hơn."

    if gru_f1 < lstm_f1:
        return "BiLSTM", "Hai model có test_acc bằng nhau, BiLSTM có F1_macro cao hơn."

    return "BiLSTM", "Hai model tương đương theo test_acc và F1_macro, ưu tiên BiLSTM."


# =========================================================
# MAIN
# =========================================================
def main():
    print("=== COMPARE BiLSTM vs BiGRU - TEST ONLY ===")
    print(f"LSTM summary: {LSTM_SUMMARY_PATH}")
    print(f"GRU summary : {GRU_SUMMARY_PATH}")
    print(f"Output dir  : {OUTPUT_DIR}")
    print()

    lstm = load_json(LSTM_SUMMARY_PATH)
    gru = load_json(GRU_SUMMARY_PATH)

    lstm_train_label_map = load_json_optional(
        LSTM_TRAIN_LABEL_MAP_PATH,
        default={}
    )

    gru_train_label_map = load_json_optional(
        GRU_TRAIN_LABEL_MAP_PATH,
        default={}
    )

    if lstm.get("test_used_for_training") is not False:
        print("⚠️ Cảnh báo: LSTM summary không xác nhận test_used_for_training=False.")

    if gru.get("test_used_for_training") is not False:
        print("⚠️ Cảnh báo: GRU summary không xác nhận test_used_for_training=False.")

    if lstm.get("use_validation") is not False:
        print("ℹ️ LSTM summary không phải bản no-val hoặc thiếu use_validation=False.")

    if gru.get("use_validation") is not False:
        print("ℹ️ GRU summary không phải bản no-val hoặc thiếu use_validation=False.")

    compatibility_warnings = check_class_compatibility(
        lstm,
        gru,
        lstm_train_label_map,
        gru_train_label_map,
    )

    if compatibility_warnings:
        print("\n⚠️ CLASS COMPATIBILITY WARNINGS:")
        for warning in compatibility_warnings:
            print("-", warning)

    lstm_metrics = compute_metrics(lstm, "BiLSTM")
    gru_metrics = compute_metrics(gru, "BiGRU")

    df = pd.DataFrame({
        "Metric": list(lstm_metrics.keys()),
        "BiLSTM": list(lstm_metrics.values()),
        "BiGRU": list(gru_metrics.values()),
    })

    print("\n===== MODEL COMPARISON =====\n")
    print(df)

    df.to_csv(
        METRICS_CSV_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    per_class_rows = []

    per_class_rows.extend(
        build_per_class_report(
            lstm,
            lstm_train_label_map,
            "BiLSTM"
        )
    )

    per_class_rows.extend(
        build_per_class_report(
            gru,
            gru_train_label_map,
            "BiGRU"
        )
    )

    per_class_df = pd.DataFrame(per_class_rows)

    per_class_df.to_csv(
        PER_CLASS_CSV_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    save_comparison_chart(df, CHART_PATH)

    save_confusion_matrix(
        lstm,
        lstm_train_label_map,
        "BiLSTM",
        LSTM_CM_PATH
    )

    save_confusion_matrix(
        gru,
        gru_train_label_map,
        "BiGRU",
        GRU_CM_PATH
    )

    best_model, reason = choose_best_model(
        lstm,
        gru,
        lstm_metrics,
        gru_metrics
    )

    best_summary = {
        "best_model": best_model,
        "reason": reason,

        "lstm_test_acc": lstm.get("test_acc", lstm_metrics.get("Accuracy")),
        "gru_test_acc": gru.get("test_acc", gru_metrics.get("Accuracy")),

        "lstm_metrics": lstm_metrics,
        "gru_metrics": gru_metrics,

        "lstm_num_classes": lstm.get("num_classes"),
        "gru_num_classes": gru.get("num_classes"),

        "lstm_labels": get_labels_from_summary(
            lstm,
            lstm_train_label_map
        ),
        "gru_labels": get_labels_from_summary(
            gru,
            gru_train_label_map
        ),

        "lstm_label_ids": get_label_ids_from_summary(
            lstm,
            lstm_train_label_map
        ),
        "gru_label_ids": get_label_ids_from_summary(
            gru,
            gru_train_label_map
        ),

        "class_compatibility_warnings": compatibility_warnings,

        "lstm_summary_path": str(LSTM_SUMMARY_PATH.resolve()),
        "gru_summary_path": str(GRU_SUMMARY_PATH.resolve()),

        "lstm_train_label_map_path": str(LSTM_TRAIN_LABEL_MAP_PATH.resolve()),
        "gru_train_label_map_path": str(GRU_TRAIN_LABEL_MAP_PATH.resolve()),

        "metrics_csv_path": str(METRICS_CSV_PATH.resolve()),
        "per_class_metrics_csv_path": str(PER_CLASS_CSV_PATH.resolve()),
        "comparison_chart_path": str(CHART_PATH.resolve()),
        "lstm_confusion_matrix_path": str(LSTM_CM_PATH.resolve()),
        "gru_confusion_matrix_path": str(GRU_CM_PATH.resolve()),
    }

    save_json(BEST_MODEL_JSON_PATH, best_summary)

    print("\n===== TEST ACC =====")
    print("BiLSTM:", best_summary["lstm_test_acc"])
    print("BiGRU :", best_summary["gru_test_acc"])

    print("\n✅ Best model:", best_model)
    print("Lý do:", reason)

    print("\nSaved to:")
    print(OUTPUT_DIR)
    print(f"- {METRICS_CSV_PATH}")
    print(f"- {PER_CLASS_CSV_PATH}")
    print(f"- {CHART_PATH}")
    print(f"- {LSTM_CM_PATH}")
    print(f"- {GRU_CM_PATH}")
    print(f"- {BEST_MODEL_JSON_PATH}")


if __name__ == "__main__":
    main()
