import csv, glob, os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from model.model import TinyConv1D

DATA_DIR = "data"
OUT_MODEL_DIR = "trained_models"
OUT_RESULTS_DIR = "results"

WINDOW_SIZE = 80  # ~2s at 40hz
STRIDE = 40
BATCH_SIZE = 16
EPOCHS = 40
LR = 1e-3
SEED = 42

def get_label(path):
    name = os.path.basename(path).lower()
    if "not_ok" in name or "notok" in name or "fault" in name:
        return 1
    if "ok" in name:
        return 0
    raise ValueError("unknown label in " + path)

def load_windows(split):
    files = sorted(glob.glob(os.path.join(DATA_DIR, split, "*.csv")))
    windows, labels, sources = [], [], []
    for path in files:
        label = get_label(path)
        vals = []
        with open(path, "r", newline="") as f:
            for row in csv.DictReader(f):
                v = row.get("current_mA")
                if v is not None and v != "":
                    vals.append(float(v))
        arr = np.asarray(vals, dtype=np.float32)
        if len(arr) < WINDOW_SIZE:
            continue
        for s in range(0, len(arr) - WINDOW_SIZE + 1, STRIDE):
            windows.append(arr[s:s + WINDOW_SIZE])
            labels.append(label)
            sources.append(os.path.basename(path))
    X = np.asarray(windows, dtype=np.float32)[:, None, :]
    y = np.asarray(labels, dtype=np.int64)
    return X, y, sources

def get_metrics(y_true, y_pred):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"accuracy": acc, "precision_not_ok": prec, "recall_not_ok": rec, "f1_not_ok": f1, "tn": tn, "fp": fp, "fn": fn, "tp": tp}

def calc_roc(y_true, scores):
    order = np.argsort(-scores, kind="mergesort")
    ys = y_true[order]
    ss = scores[order]
    idx = np.r_[np.where(np.diff(ss))[0], ys.size - 1]
    tps = np.cumsum(ys == 1)[idx]
    fps = np.cumsum(ys == 0)[idx]
    tpr = np.r_[0.0, tps / np.sum(y_true == 1), 1.0]
    fpr = np.r_[0.0, fps / np.sum(y_true == 0), 1.0]
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, auc

def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    os.makedirs(OUT_MODEL_DIR, exist_ok=True)
    os.makedirs(OUT_RESULTS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_raw, y_train, _ = load_windows("train")
    X_val_raw, y_val, _ = load_windows("val")
    X_test_raw, y_test, test_sources = load_windows("test")

    # normalize using train stats only
    mean = float(X_train_raw.mean())
    std = float(X_train_raw.std()) + 1e-6
    X_train = (X_train_raw - mean) / std
    X_val = (X_val_raw - mean) / std
    X_test = (X_test_raw - mean) / std

    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=BATCH_SIZE, shuffle=True)

    model = TinyConv1D(2).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    best_val = float("inf")
    best_state = None
    history = []

    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(yb)
            n += len(yb)

        train_loss = loss_sum / max(n, 1)

        model.eval()
        with torch.no_grad():
            vl = model(X_val_t)
            val_loss = loss_fn(vl, y_val_t).item()
            val_acc = float((vl.argmax(dim=1).cpu().numpy() == y_val).mean())

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})

        if val_loss < best_val:
            best_val = val_loss
            best_state = {"model_state_dict": model.state_dict(), "mean": mean, "std": std, "window_size": WINDOW_SIZE}

    ckpt_path = os.path.join(OUT_MODEL_DIR, "tiny_conv1d.pt")
    torch.save(best_state, ckpt_path)

    # test best model
    model.load_state_dict(best_state["model_state_dict"])
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(X_test).to(device)), dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

    metrics = get_metrics(y_test, preds)
    fpr, tpr, auc = calc_roc(y_test, probs[:, 1])
    metrics["roc_auc"] = auc

    # save csvs
    with open(os.path.join(OUT_RESULTS_DIR, "training_history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_acc"])
        w.writeheader()
        w.writerows(history)

    with open(os.path.join(OUT_RESULTS_DIR, "test_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in metrics.items():
            w.writerow([k, v])

    with open(os.path.join(OUT_RESULTS_DIR, "test_predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window_idx", "source_file", "y_true", "y_pred", "prob_ok", "prob_not_ok"])
        for i in range(len(y_test)):
            w.writerow([i, test_sources[i], int(y_test[i]), int(preds[i]), round(float(probs[i, 0]), 4), round(float(probs[i, 1]), 4)])

    # plots
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, lw=2, label=f"TinyConv1D (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_title("Test ROC Curve (Not OK)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_RESULTS_DIR, "roc_curve.png"), dpi=200)
    plt.close(fig)

    ep = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(ep, [h["train_loss"] for h in history], label="Train Loss")
    ax1.plot(ep, [h["val_loss"] for h in history], label="Val Loss")
    ax1.set_title("Loss Curve")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax2.plot(ep, [h["val_acc"] for h in history], color="tab:green", label="Val Accuracy")
    ax2.set_title("Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylim(0, 1.05)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_RESULTS_DIR, "loss_and_val_acc.png"), dpi=200)
    plt.close(fig)

    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks([0, 1], labels=["OK (0)", "Not OK (1)"])
    ax.set_yticks([0, 1], labels=["OK (0)", "Not OK (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Test Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_RESULTS_DIR, "confusion_matrix.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    t = np.arange(WINDOW_SIZE) / 40.0
    ax.plot(t, X_test_raw[y_test == 0, 0, :].mean(axis=0), label="OK mean current")
    ax.plot(t, X_test_raw[y_test == 1, 0, :].mean(axis=0), color="tab:red", label="Not OK mean current")
    ax.set_title("Test Window Mean Current Curves")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Current (mA)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_RESULTS_DIR, "test_current_curves.png"), dpi=200)
    plt.close(fig)

    print(f"acc: {metrics['accuracy']:.4f} | f1: {metrics['f1_not_ok']:.4f} | auc: {auc:.4f}")

if __name__ == "__main__":
    main()
