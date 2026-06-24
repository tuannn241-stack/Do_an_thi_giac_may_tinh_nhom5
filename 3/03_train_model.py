import csv
import json
import random
import copy
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ==========================================================
# TRAIN BiLSTM MODEL - NO VALIDATION - LABEL_ID SOURCE OF TRUTH
# ==========================================================
# Chuẩn mới:
# - 02_preprocess ghi processed_manifest.csv với label_display có dấu, label_id chuẩn từ label_map.json.
# - File train này dùng label_id làm class key chính.
# - Không dùng validation.
# - Không tự tách val từ train.
# - Test chỉ dùng để đánh giá cuối cùng, không dùng để train/chọn epoch/chọn hyperparameter.
#
# Quy trình:
#   split=train -> dùng train model
#   split=test  -> chỉ đánh giá cuối
#   split=val   -> bỏ qua nếu có trong manifest
#
# Best model:
#   - Vì không dùng val, best_model.pt được lưu theo train_loss thấp nhất.
#   - last_model.pt là model ở epoch cuối.


# ==========================================================
# CONFIG
# ==========================================================
ROOT_DIR = Path(r"D:\TESTTT\2")

PROCESSED_DIR = ROOT_DIR / "processed_arm_xyz_10fps_var"
SEQUENCE_DIR = PROCESSED_DIR / "sequences"
MANIFEST_PATH = PROCESSED_DIR / "processed_manifest.csv"

MODEL_DIR = Path(r"D:\TESTTT\5\lstm")
BEST_MODEL_PATH = MODEL_DIR / "best_model.pt"
LAST_MODEL_PATH = MODEL_DIR / "last_model.pt"
HISTORY_PATH = MODEL_DIR / "train_history.json"
SUMMARY_PATH = MODEL_DIR / "train_summary.json"
TRAIN_LABEL_MAP_PATH = MODEL_DIR / "train_label_map.json"

# Input từ 02_preprocess: mỗi file .npy có shape (T, 146)
INPUT_DIM = 146

# Không dùng validation
USE_VALIDATION = False
SAVE_BEST_BY_TRAIN_LOSS_WHEN_NO_VAL = True

# Train params
RANDOM_SEED = 42
BATCH_SIZE = 8

# Không dùng val thì không nên để epoch quá cao nếu dataset nhỏ.
# Có thể thử 40, 50, 60. Mặc định để 50 cho cân bằng.
EPOCHS = 50

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
GRAD_CLIP_NORM = 5.0

# Model params
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3
BIDIRECTIONAL = True

# Augmentation nhẹ cho train
USE_TRAIN_AUGMENT = True
AUG_NOISE_STD = 0.01
AUG_SCALE_MIN = 0.98
AUG_SCALE_MAX = 1.02

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================================
# REPRODUCIBILITY
# ==========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==========================================================
# HELPERS
# ==========================================================
def ensure_dirs():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def save_json(path, obj):
    with open(path, "w", encoding="utf-8-sig") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def safe_int(x, default=-1):
    try:
        if x is None or str(x).strip() == "":
            return default
        return int(float(x))
    except Exception:
        return default


def load_manifest_rows():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy manifest: {MANIFEST_PATH}")

    rows = []

    with open(MANIFEST_PATH, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    return rows


def resolve_feature_path(feature_file: str):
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


def get_label_id(row):
    return safe_int(row.get("label_id", ""), default=-1)


def get_label_key(row):
    """
    Class key chính. Dùng label_id để tránh lỗi tách nhãn do label_display có dấu/không dấu.
    """
    label_id = get_label_id(row)

    if label_id < 0:
        raise RuntimeError(
            f"Row thiếu label_id hợp lệ: video_id={row.get('video_id', '')}"
        )

    return str(label_id)


def filter_valid_rows(rows):
    out = []

    for row in rows:
        status = str(row.get("status", "")).strip().lower()
        feature_file = str(row.get("feature_file", "")).strip()

        if status != "ok" or not feature_file:
            continue

        feature_path = resolve_feature_path(feature_file)

        if feature_path is None or not feature_path.exists():
            continue

        label_id = get_label_id(row)

        if label_id < 0:
            continue

        label_display = str(row.get("label_display", "")).strip()
        if not label_display:
            label_display = f"label_{label_id}"

        row = dict(row)
        row["label_display"] = label_display
        row["_feature_path"] = str(feature_path)
        row["_label_key"] = str(label_id)

        out.append(row)

    return out


def split_rows_train_test_no_val(usable_rows):
    """
    Quy tắc no-val:
    - train_rows: chỉ lấy split=train
    - test_rows: chỉ lấy split=test
    - val hoặc split khác: ignored_rows
    - Không bao giờ tách val từ train.
    """
    train_rows = []
    test_rows = []
    ignored_rows = []

    for row in usable_rows:
        split = str(row.get("split", "")).strip().lower()

        if split == "train":
            train_rows.append(row)
        elif split == "test":
            test_rows.append(row)
        else:
            ignored_rows.append(row)

    if len(train_rows) == 0:
        raise RuntimeError(
            "Không có mẫu train. File train chỉ dùng các dòng có split='train'. "
            "Hãy kiểm tra processed_manifest.csv."
        )

    return train_rows, test_rows, ignored_rows


def build_training_label_map(rows):
    """
    Tạo class index cục bộ từ label_id trong train.
    label_id có thể là 0,1,5,6... nhưng class_idx phải liên tục 0..C-1.
    """
    label_ids = []
    display_by_id = {}
    slug_by_id = {}

    for row in rows:
        label_id = get_label_id(row)

        if label_id < 0:
            continue

        label_key = str(label_id)
        label_ids.append(label_id)

        if label_key not in display_by_id:
            display_by_id[label_key] = str(
                row.get("label_display", f"label_{label_id}")
            ).strip()

        if label_key not in slug_by_id:
            slug_by_id[label_key] = str(row.get("label_slug", "")).strip()

    unique_label_ids = sorted(set(label_ids))

    label_to_idx = {
        str(label_id): idx
        for idx, label_id in enumerate(unique_label_ids)
    }

    idx_to_label = {
        idx: display_by_id.get(str(label_id), f"label_{label_id}")
        for idx, label_id in enumerate(unique_label_ids)
    }

    idx_to_label_id = {
        idx: int(label_id)
        for idx, label_id in enumerate(unique_label_ids)
    }

    label_id_to_display = {
        str(label_id): display_by_id.get(str(label_id), f"label_{label_id}")
        for label_id in unique_label_ids
    }

    label_id_to_slug = {
        str(label_id): slug_by_id.get(str(label_id), "")
        for label_id in unique_label_ids
    }

    return label_to_idx, idx_to_label, idx_to_label_id, label_id_to_display, label_id_to_slug


def build_training_label_info(rows, label_to_idx):
    info = {}

    for row in rows:
        label_key = get_label_key(row)

        if label_key not in label_to_idx:
            continue

        class_idx = label_to_idx[label_key]
        key = str(class_idx)

        if key not in info:
            label_id = get_label_id(row)

            info[key] = {
                "class_idx": int(class_idx),
                "label_id": int(label_id),
                "label_display": str(
                    row.get("label_display", f"label_{label_id}")
                ).strip(),
                "label_slug": str(row.get("label_slug", "")).strip(),
            }

    return info


def count_samples_by_label(rows):
    counts = defaultdict(int)

    for row in rows:
        label_key = get_label_key(row)
        counts[label_key] += 1

    return dict(sorted(counts.items(), key=lambda x: int(x[0])))


def print_label_distribution(rows, title):
    print(f"\n=== {title} ===")

    counts = count_samples_by_label(rows)

    if not counts:
        print("(rỗng)")
        return

    for label_key, count in counts.items():
        display = ""
        for row in rows:
            if get_label_key(row) == label_key:
                display = str(row.get("label_display", f"label_{label_key}")).strip()
                break
        print(f"label_id={label_key:>3} | {display:<20} | samples={count}")


def check_test_labels_are_known(test_rows, label_to_idx):
    unknown = []

    for row in test_rows:
        label_key = get_label_key(row)

        if label_key not in label_to_idx:
            unknown.append({
                "label_id": label_key,
                "label_display": str(row.get("label_display", "")).strip(),
                "label_slug": str(row.get("label_slug", "")).strip(),
            })

    if unknown:
        raise RuntimeError(
            "Test set có nhãn không tồn tại trong train. "
            f"Model không thể đánh giá các nhãn này: {unknown}"
        )


# ==========================================================
# DATASET
# ==========================================================
class SignSequenceDataset(Dataset):
    def __init__(self, rows, label_to_idx, use_augment=False):
        self.rows = rows
        self.label_to_idx = label_to_idx
        self.use_augment = use_augment

    def __len__(self):
        return len(self.rows)

    def _augment_sequence(self, x):
        if not self.use_augment:
            return x

        scale = np.random.uniform(AUG_SCALE_MIN, AUG_SCALE_MAX)
        x = x * scale

        noise = np.random.normal(
            0.0,
            AUG_NOISE_STD,
            size=x.shape
        ).astype(np.float32)

        return x + noise

    def __getitem__(self, idx):
        row = self.rows[idx]

        feature_path = Path(str(row.get("_feature_path", "")).strip())

        if not feature_path.exists() or not feature_path.is_file():
            feature_path = resolve_feature_path(row.get("feature_file", ""))

        if feature_path is None or not feature_path.exists() or not feature_path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy feature file: {row.get('feature_file', '')}"
            )

        x = np.load(feature_path).astype(np.float32)

        if x.ndim != 2 or x.shape[1] != INPUT_DIM:
            raise RuntimeError(
                f"Shape không đúng ở {feature_path}: {x.shape}, "
                f"mong đợi (*, {INPUT_DIM})"
            )

        if x.shape[0] <= 0:
            raise RuntimeError(f"Sequence rỗng: {feature_path}")

        x = self._augment_sequence(x)

        label_key = get_label_key(row)

        if label_key not in self.label_to_idx:
            raise KeyError(f"Label ID '{label_key}' không có trong label_to_idx")

        y = self.label_to_idx[label_key]
        length = x.shape[0]

        return (
            torch.from_numpy(x),
            torch.tensor(y, dtype=torch.long),
            torch.tensor(length, dtype=torch.long),
        )


def collate_variable_length(batch):
    xs, ys, lengths = zip(*batch)

    lengths = torch.stack(lengths).long()
    ys = torch.stack(ys).long()

    max_len = int(lengths.max().item())
    batch_size = len(xs)
    feat_dim = xs[0].shape[1]

    x_padded = torch.zeros(
        (batch_size, max_len, feat_dim),
        dtype=torch.float32
    )

    for i, x in enumerate(xs):
        t = x.shape[0]
        x_padded[i, :t, :] = x

    return x_padded, ys, lengths


# ==========================================================
# MODEL
# ==========================================================
class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_size,
        num_layers,
        num_classes,
        dropout=0.3,
        bidirectional=True
    ):
        super().__init__()

        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        lstm_out_dim = hidden_size * self.num_directions

        self.head = nn.Sequential(
            nn.Linear(lstm_out_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, lengths):
        lengths_cpu = lengths.detach().cpu()

        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths_cpu,
            batch_first=True,
            enforce_sorted=False,
        )

        _, (h_n, _) = self.lstm(packed)

        if self.bidirectional:
            forward_last = h_n[-2]
            backward_last = h_n[-1]
            last_out = torch.cat([forward_last, backward_last], dim=1)
        else:
            last_out = h_n[-1]

        return self.head(last_out)


# ==========================================================
# METRICS / TRAIN HELPERS
# ==========================================================
def compute_class_weights(rows, label_to_idx):
    counts = np.zeros(len(label_to_idx), dtype=np.float32)

    for row in rows:
        label_key = get_label_key(row)
        idx = label_to_idx[label_key]
        counts[idx] += 1.0

    counts[counts <= 0] = 1.0

    weights = counts.sum() / (len(counts) * counts)

    return torch.tensor(weights, dtype=torch.float32)


def run_one_epoch(model, loader, criterion, optimizer=None, device="cpu"):
    is_train = optimizer is not None

    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_preds = []
    all_targets = []

    for xb, yb, lengths in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        lengths = lengths.to(device)

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            logits = model(xb, lengths)
            loss = criterion(logits, yb)

            if is_train:
                loss.backward()

                if GRAD_CLIP_NORM is not None and GRAD_CLIP_NORM > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        GRAD_CLIP_NORM
                    )

                optimizer.step()

        batch_size = xb.size(0)
        total_loss += float(loss.item()) * batch_size

        preds = torch.argmax(logits, dim=1)

        total_correct += int((preds == yb).sum().item())
        total_samples += batch_size

        all_preds.extend(preds.detach().cpu().numpy().tolist())
        all_targets.extend(yb.detach().cpu().numpy().tolist())

    return {
        "loss": total_loss / max(total_samples, 1),
        "acc": total_correct / max(total_samples, 1),
        "preds": all_preds,
        "targets": all_targets,
    }


def confusion_matrix_simple(y_true, y_pred, num_classes):
    mat = np.zeros((num_classes, num_classes), dtype=np.int32)

    for t, p in zip(y_true, y_pred):
        mat[int(t), int(p)] += 1

    return mat


def per_class_accuracy(conf_mat):
    out = {}

    for i in range(conf_mat.shape[0]):
        total = int(conf_mat[i].sum())
        correct = int(conf_mat[i, i])
        out[str(i)] = float(correct / total) if total > 0 else 0.0

    return out


# ==========================================================
# MAIN TRAIN
# ==========================================================
def main():
    set_seed(RANDOM_SEED)
    ensure_dirs()

    print("=== TRAIN BiLSTM MODEL - NO VALIDATION ===")
    print("ROOT_DIR      =", ROOT_DIR.resolve())
    print("PROCESSED_DIR =", PROCESSED_DIR.resolve())
    print("MANIFEST_PATH =", MANIFEST_PATH.resolve())
    print("MODEL_DIR     =", MODEL_DIR.resolve())
    print("DEVICE        =", DEVICE)
    print("USE_VALIDATION=", USE_VALIDATION)
    print()

    manifest_rows = load_manifest_rows()
    usable_rows = filter_valid_rows(manifest_rows)

    if len(usable_rows) == 0:
        raise RuntimeError(
            "Không có mẫu hợp lệ nào trong processed_manifest.csv để train."
        )

    train_rows, test_rows, ignored_rows = split_rows_train_test_no_val(usable_rows)

    # Label map CHỈ từ train. Test không tham gia label map.
    label_source_rows = train_rows

    (
        label_to_idx,
        idx_to_label,
        idx_to_label_id,
        label_id_to_display,
        label_id_to_slug,
    ) = build_training_label_map(label_source_rows)

    idx_to_label_info = build_training_label_info(
        label_source_rows,
        label_to_idx
    )

    num_classes = len(label_to_idx)

    if num_classes < 2:
        raise RuntimeError(
            f"Cần ít nhất 2 lớp trong train để train classifier. "
            f"Hiện tại chỉ có {num_classes} lớp."
        )

    check_test_labels_are_known(test_rows, label_to_idx)

    print("\n=== DATA SPLIT ===")
    print(f"Total usable : {len(usable_rows)}")
    print(f"Train samples: {len(train_rows)}")
    print(f"Test samples : {len(test_rows)}")
    print(f"Ignored rows : {len(ignored_rows)}")
    print(f"Num classes  : {num_classes}")
    print("Labels       :", [idx_to_label[i] for i in range(num_classes)])
    print("Label IDs    :", [idx_to_label_id[i] for i in range(num_classes)])

    print_label_distribution(train_rows, "TRAIN LABEL DISTRIBUTION")

    if len(test_rows) > 0:
        print_label_distribution(test_rows, "TEST LABEL DISTRIBUTION")
    else:
        print("\n⚠️ Không có test set. File compare model sẽ không có test metrics cho LSTM.")

    train_label_payload = {
        "source": "processed_manifest.label_id",
        "use_validation": USE_VALIDATION,
        "label_to_idx": label_to_idx,
        "idx_to_label": {str(k): v for k, v in idx_to_label.items()},
        "idx_to_label_id": {str(k): v for k, v in idx_to_label_id.items()},
        "idx_to_label_info": idx_to_label_info,
        "label_id_to_display": label_id_to_display,
        "label_id_to_slug": label_id_to_slug,
    }

    save_json(TRAIN_LABEL_MAP_PATH, train_label_payload)

    train_dataset = SignSequenceDataset(
        train_rows,
        label_to_idx,
        use_augment=USE_TRAIN_AUGMENT
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        drop_last=False,
        collate_fn=collate_variable_length,
    )

    test_loader = None

    if len(test_rows) > 0:
        test_dataset = SignSequenceDataset(
            test_rows,
            label_to_idx,
            use_augment=False
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=min(BATCH_SIZE, len(test_dataset)),
            shuffle=False,
            num_workers=NUM_WORKERS,
            drop_last=False,
            collate_fn=collate_variable_length,
        )

    model = BiLSTMClassifier(
        input_dim=INPUT_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_classes=num_classes,
        dropout=DROPOUT,
        bidirectional=BIDIRECTIONAL,
    ).to(DEVICE)

    class_weights = compute_class_weights(train_rows, label_to_idx).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Không dùng val nên scheduler theo train_loss.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5
    )

    history = {
        "use_validation": USE_VALIDATION,
        "train_loss": [],
        "train_acc": [],
        "best_epoch": None,
        "best_train_loss": None,
        "best_train_acc": None,
        "learning_rate": [],
    }

    best_train_loss = float("inf")
    best_train_acc = 0.0
    best_state = None
    best_epoch = -1

    for epoch in range(1, EPOCHS + 1):
        train_metrics = run_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer=optimizer,
            device=DEVICE
        )

        scheduler.step(train_metrics["loss"])

        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["acc"])
        history["learning_rate"].append(current_lr)

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"train_acc={train_metrics['acc']:.4f} | "
            f"lr={current_lr:.6f}"
        )

        if train_metrics["loss"] < best_train_loss:
            best_train_loss = train_metrics["loss"]
            best_train_acc = train_metrics["acc"]
            best_epoch = epoch

            best_state = {
                "model_state": copy.deepcopy(model.state_dict()),
                "label_to_idx": label_to_idx,
                "idx_to_label": idx_to_label,
                "idx_to_label_id": idx_to_label_id,
                "idx_to_label_info": idx_to_label_info,
                "label_id_to_display": label_id_to_display,
                "label_id_to_slug": label_id_to_slug,
                "config": {
                    "model_type": "BiLSTM",
                    "target_fps": 10.0,
                    "variable_length": True,
                    "input_dim": INPUT_DIM,
                    "hidden_size": HIDDEN_SIZE,
                    "num_layers": NUM_LAYERS,
                    "dropout": DROPOUT,
                    "bidirectional": BIDIRECTIONAL,
                    "num_classes": num_classes,
                    "label_source": "label_id",
                    "use_validation": USE_VALIDATION,
                    "best_monitor": "train_loss",
                },
                "best_train_loss": float(best_train_loss),
                "best_train_acc": float(best_train_acc),
                "epoch": int(epoch),
            }

            torch.save(best_state, BEST_MODEL_PATH)

    last_state = {
        "model_state": copy.deepcopy(model.state_dict()),
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "idx_to_label_id": idx_to_label_id,
        "idx_to_label_info": idx_to_label_info,
        "label_id_to_display": label_id_to_display,
        "label_id_to_slug": label_id_to_slug,
        "config": {
            "model_type": "BiLSTM",
            "target_fps": 10.0,
            "variable_length": True,
            "input_dim": INPUT_DIM,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "bidirectional": BIDIRECTIONAL,
            "num_classes": num_classes,
            "label_source": "label_id",
            "use_validation": USE_VALIDATION,
        },
        "epoch": int(len(history["train_loss"])),
    }

    torch.save(last_state, LAST_MODEL_PATH)

    # Đánh giá train cuối bằng model tốt nhất theo train_loss.
    if best_state is not None:
        model.load_state_dict(best_state["model_state"])

    final_train_metrics = run_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer=None,
        device=DEVICE
    )

    test_metrics = None
    test_conf_mat = None
    per_class_test_acc_named = None

    if test_loader is not None:
        test_metrics = run_one_epoch(
            model,
            test_loader,
            criterion,
            optimizer=None,
            device=DEVICE
        )

        print("\n✅ TEST RESULT:")
        print(f"Test loss = {test_metrics['loss']:.4f}")
        print(f"Test acc  = {test_metrics['acc']:.4f}")

        test_conf_mat = confusion_matrix_simple(
            test_metrics["targets"],
            test_metrics["preds"],
            num_classes
        )

        per_class_test_acc_idx = per_class_accuracy(test_conf_mat)
        per_class_test_acc_named = {
            idx_to_label[int(k)]: v
            for k, v in per_class_test_acc_idx.items()
        }

    else:
        print("\n⚠️ Không có test set. File compare model sẽ không có test metrics cho LSTM.")

    history["best_epoch"] = best_epoch
    history["best_train_loss"] = float(best_train_loss) if best_train_loss != float("inf") else None
    history["best_train_acc"] = float(best_train_acc)

    save_json(HISTORY_PATH, history)

    summary = {
        "use_validation": USE_VALIDATION,
        "best_monitor": "train_loss",
        "test_used_for_training": False,

        "test_loss": float(test_metrics["loss"]) if test_metrics else None,
        "test_acc": float(test_metrics["acc"]) if test_metrics else None,
        "test_targets": test_metrics["targets"] if test_metrics else None,
        "test_preds": test_metrics["preds"] if test_metrics else None,
        "test_confusion_matrix": test_conf_mat.tolist() if test_conf_mat is not None else None,
        "per_class_test_acc": per_class_test_acc_named,

        "device": DEVICE,

        "final_train_loss": float(final_train_metrics["loss"]),
        "final_train_acc": float(final_train_metrics["acc"]),

        "val_targets": None,
        "val_preds": None,
        "final_val_loss": None,
        "final_val_acc": None,
        "per_class_val_acc": None,
        "confusion_matrix": test_conf_mat.tolist() if test_conf_mat is not None else None,

        "root_dir": str(ROOT_DIR.resolve()),
        "processed_dir": str(PROCESSED_DIR.resolve()),
        "manifest_path": str(MANIFEST_PATH.resolve()),

        "num_total_usable_samples": len(usable_rows),
        "num_train_samples": len(train_rows),
        "num_test_samples": len(test_rows),
        "num_ignored_samples": len(ignored_rows),

        "num_classes": num_classes,
        "label_to_idx": label_to_idx,
        "idx_to_label": {str(k): v for k, v in idx_to_label.items()},
        "idx_to_label_id": {str(k): v for k, v in idx_to_label_id.items()},
        "idx_to_label_info": idx_to_label_info,
        "label_id_to_display": label_id_to_display,
        "label_id_to_slug": label_id_to_slug,

        "model_config": {
            "model_type": "BiLSTM",
            "target_fps": 10.0,
            "variable_length": True,
            "input_dim": INPUT_DIM,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "bidirectional": BIDIRECTIONAL,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "label_source": "label_id",
            "use_validation": USE_VALIDATION,
        },

        "best_epoch": best_epoch,
        "best_train_loss": float(best_train_loss) if best_train_loss != float("inf") else None,
        "best_train_acc": float(best_train_acc),

        "best_model_path": str(BEST_MODEL_PATH.resolve()),
        "last_model_path": str(LAST_MODEL_PATH.resolve()),
        "history_path": str(HISTORY_PATH.resolve()),
        "train_label_map_path": str(TRAIN_LABEL_MAP_PATH.resolve()),
    }

    save_json(SUMMARY_PATH, summary)

    print("\n===== TRAIN DONE =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()