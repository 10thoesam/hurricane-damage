"""Train the deep models. Usage:

    python src/train_deep.py cv       5-fold CV over learning rate, filters, dropout
    python src/train_deep.py final    final CNN (3 seeds) + class-weighted CNN
    python src/train_deep.py resnet   fine-tune an ImageNet ResNet18
    python src/train_deep.py all      everything above, in order

How each data split is used:
    train     CV, and fitting the final models
    val       early stopping / checkpoint choice, and the ResNet18 learning rate
    test_*    only scored once by the finished models; never used for a choice

CV results are stored after every configuration, so an interrupted run resumes.
Delete results/deep_cv.csv and results/deep_cv_folds.csv to redo the CV (needed if CV_EPOCHS or the model changes).
Everything is seeded, but GPU arithmetic is not bit-for-bit deterministic, so a
re-run can differ slightly.
"""
import argparse
import itertools
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

import data
from models import ResNet18Binary, SmallCNN, count_params, get_device

DEVICE = get_device()
BATCH_SIZE = 64
WEIGHT_DECAY = 1e-4

# --- CNN grid search ---
GRID = {"lr": [3e-4, 1e-3, 3e-3], "filters": [16, 32], "dropout": [0.2, 0.5]}
CV_EPOCHS = 10           # fixed length; the last epoch is scored (no peeking at the fold)

# --- final CNN ---
FINAL_EPOCHS = 30        # upper limit
FINAL_PATIENCE = 8       # stop after this many epochs without a lower val loss
SEEDS = [0, 1, 2]        # seed 0 is the reported "cnn", fixed before seeing any result
POS_WEIGHT = 8.0         # assumed deployment prior, damage : no_damage = 8 : 1

# --- ResNet18 ---
RESNET_LRS = [3e-5, 1e-4, 3e-4]
RESNET_EPOCHS = 10
RESNET_PATIENCE = 3
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

CV_CSV = data.RESULTS_DIR / "deep_cv.csv"
CV_FOLDS_CSV = data.RESULTS_DIR / "deep_cv_folds.csv"
HISTORY_CSV = data.RESULTS_DIR / "deep_history.csv"
BEST_JSON = data.RESULTS_DIR / "deep_best.json"
CKPT_DIR = data.ROOT / "checkpoints"
CKPT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------- data helpers

def to_device(X):
    """uint8 numpy [N, H, W, 3] -> uint8 tensor [N, 3, H, W] on the GPU."""
    return torch.from_numpy(X).permute(0, 3, 1, 2).contiguous().to(DEVICE)


def channel_stats(X):
    """Per-channel mean and std of uint8 images, on the [0, 1] scale."""
    pixels = X.reshape(-1, 3)
    # Counting the 256 possible values is exact and much faster than float conversion.
    counts = np.stack([np.bincount(pixels[:, c], minlength=256) for c in range(3)])
    values = np.arange(256) / 255.0
    mean = (counts * values).sum(1) / counts.sum(1)
    var = (counts * values**2).sum(1) / counts.sum(1) - mean**2
    return mean.tolist(), np.sqrt(var).tolist()


def normalize(batch, mean, std):
    """uint8 batch -> float batch scaled to [0, 1], then standardized per channel."""
    mean = torch.tensor(mean, device=DEVICE, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(std, device=DEVICE, dtype=torch.float32).view(1, 3, 1, 1)
    return (batch.float() / 255.0 - mean) / std


def augment(x):
    """Random flips and 90-degree rotations, drawn independently for every image.

    A horizontal flip, a vertical flip and a transpose, each with probability 1/2,
    produce all 8 combinations of flips and 90-degree rotations equally often.
    """
    def coin():
        return (torch.rand(len(x), device=DEVICE) < 0.5).view(-1, 1, 1, 1)

    x = torch.where(coin(), x.flip(3), x)
    x = torch.where(coin(), x.flip(2), x)
    # .contiguous() restores the normal memory order; without it training is ~3x slower on MPS.
    return torch.where(coin(), x.transpose(2, 3).contiguous(), x)


# ------------------------------------------------------------ training helpers

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the GPU


def train_epoch(model, X, y, idx, optimizer, scheduler, loss_fn, mean, std):
    """One pass over the rows idx of X. Returns (mean loss, accuracy) on augmented batches."""
    model.train()
    order = idx[torch.randperm(len(idx))].to(DEVICE)
    total_loss = torch.zeros((), device=DEVICE)
    correct = torch.zeros((), device=DEVICE)
    for batch in order.split(BATCH_SIZE):
        xb, yb = augment(normalize(X[batch], mean, std)), y[batch]
        logits = model(xb)
        loss = loss_fn(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.detach() * len(batch)
        correct += ((logits.detach() > 0) == (yb > 0.5)).sum()
    return total_loss.item() / len(idx), correct.item() / len(idx)


@torch.no_grad()
def predict_logits(model, X, mean, std, idx=None):
    """Logits without augmentation, as a CPU tensor."""
    model.eval()
    idx = torch.arange(len(X)) if idx is None else idx
    out = [model(normalize(X[b], mean, std)) for b in idx.to(DEVICE).split(256)]
    return torch.cat(out).float().cpu()


def make_optimizer(model, lr, steps):
    """AdamW with a cosine decay of the learning rate from lr to 0 over all steps."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)


def steps_for(n, epochs):
    return int(np.ceil(n / BATCH_SIZE)) * epochs


def fit_with_val(run, model, lr, max_epochs, patience, train, val, mean, std, pos_weight=1.0):
    """Train on the full train split and keep the epoch with the lowest val loss.

    The val loss uses the same class weight as the training loss.
    Returns (model with the best weights, summary dict); logs to deep_history.csv.
    """
    (Xtr, ytr), (Xva, yva) = train, val
    n_params = count_params(model)
    optimizer, scheduler = make_optimizer(model, lr, steps_for(len(Xtr), max_epochs))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=DEVICE))
    val_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    yva_cpu, idx = yva.cpu(), torch.arange(len(Xtr))
    best_loss, best_epoch, best_state, rows = np.inf, 0, None, []
    start = time.time()
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, Xtr, ytr, idx, optimizer, scheduler, loss_fn, mean, std)
        logits = predict_logits(model, Xva, mean, std)
        va_loss = val_loss_fn(logits, yva_cpu).item()
        pred = (logits > 0).numpy()
        va_acc = accuracy_score(yva_cpu, pred)
        va_f1 = f1_score(yva_cpu, pred, average="macro")
        rows.append(dict(run=run, params=n_params, lr=lr, epoch=epoch, train_loss=tr_loss,
                         train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc, val_f1=va_f1,
                         seconds=time.time() - t0))
        print(f"[{run}] epoch {epoch:2d}  train {tr_loss:.4f}/{tr_acc:.4f}  "
              f"val {va_loss:.4f}/{va_acc:.4f}  ({rows[-1]['seconds']:.1f}s)", flush=True)
        if va_loss < best_loss:
            best_loss, best_epoch = va_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    best = rows[best_epoch - 1]
    save_history(run, rows)
    summary = dict(params=n_params, lr=lr, best_epoch=best_epoch, epochs_run=len(rows),
                   max_epochs=max_epochs, patience=patience, pos_weight=pos_weight,
                   val_loss=best["val_loss"], val_acc=best["val_acc"], val_f1=best["val_f1"],
                   train_seconds=round(time.time() - start, 1))
    return model, summary


def save_history(run, rows):
    """Write the rows of one run, replacing rows from an earlier execution of that run."""
    new = pd.DataFrame(rows)
    if HISTORY_CSV.exists():
        old = pd.read_csv(HISTORY_CSV)
        new = pd.concat([old[old.run != run], new], ignore_index=True)
    new.to_csv(HISTORY_CSV, index=False)


def update_best(**entries):
    """Merge entries into deep_best.json."""
    best = json.loads(BEST_JSON.read_text()) if BEST_JSON.exists() else {}
    best.update(entries)
    BEST_JSON.write_text(json.dumps(best, indent=2))


def save_scores(name, model, mean, std, splits):
    """Save the checkpoint and P(damage) for val, test_bal and test_imb."""
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std}, CKPT_DIR / f"{name}.pt")
    data.save_predictions(name, {s: torch.sigmoid(predict_logits(model, X, mean, std).double()).numpy()
                                 for s, X in splits.items()})


def load_labeled(split):
    X, y = data.load_images(split)
    return to_device(X), torch.tensor(y, dtype=torch.float32, device=DEVICE)


def load_eval_splits():
    return {s: to_device(data.load_images(s)[0]) for s in ("val", "test_bal", "test_imb")}


# ----------------------------------------------------------------- subcommands

def run_cv():
    """Grid search with 5 folds grouped by building; scores at threshold 0.5."""
    X_np, y_np = data.load_images("train")
    X, y = to_device(X_np), torch.tensor(y_np, dtype=torch.float32, device=DEVICE)
    folds = data.cv_splits()
    stats = [channel_stats(X_np[tr]) for tr, _ in folds]  # from the training folds only
    done = pd.read_csv(CV_CSV) if CV_CSV.exists() else pd.DataFrame()

    for lr, filters, dropout in itertools.product(GRID["lr"], GRID["filters"], GRID["dropout"]):
        if len(done) and ((done.lr == lr) & (done.filters == filters) & (done.dropout == dropout)).any():
            print(f"skip lr={lr} filters={filters} dropout={dropout} (already in {CV_CSV.name})")
            continue
        start, rows = time.time(), []
        for k, (tr, te) in enumerate(folds):
            set_seed(data.SEED + k)  # same seed per fold for every config: a paired comparison
            model = SmallCNN(filters, dropout).to(DEVICE)
            opt, sched = make_optimizer(model, lr, steps_for(len(tr), CV_EPOCHS))
            loss_fn = nn.BCEWithLogitsLoss()
            for _ in range(CV_EPOCHS):
                train_epoch(model, X, y, torch.from_numpy(tr), opt, sched, loss_fn, *stats[k])
            pred = (predict_logits(model, X, *stats[k], idx=torch.from_numpy(te)) > 0).numpy()
            rows.append(dict(lr=lr, filters=filters, dropout=dropout, fold=k,
                             f1=f1_score(y_np[te], pred, average="macro"),
                             acc=accuracy_score(y_np[te], pred)))
        f1, acc = [r["f1"] for r in rows], [r["acc"] for r in rows]
        row = dict(lr=lr, filters=filters, dropout=dropout,
                   mean_f1=np.mean(f1), std_f1=np.std(f1, ddof=1),
                   mean_acc=np.mean(acc), std_acc=np.std(acc, ddof=1),
                   seconds=round(time.time() - start, 1))
        pd.DataFrame(rows).to_csv(CV_FOLDS_CSV, mode="a", header=not CV_FOLDS_CSV.exists(), index=False)
        pd.DataFrame([row]).to_csv(CV_CSV, mode="a", header=not CV_CSV.exists(), index=False)
        print({k: round(float(v), 4) for k, v in row.items()}, flush=True)

    best = best_config()
    update_best(cnn_config=dict(lr=best.lr, filters=int(best.filters), dropout=best.dropout),
                cnn_cv=dict(mean_f1=best.mean_f1, std_f1=best.std_f1, mean_acc=best.mean_acc,
                            std_acc=best.std_acc, folds=data.N_FOLDS, epochs=CV_EPOCHS),
                cv_total_seconds=float(pd.read_csv(CV_CSV).seconds.sum()),
                batch_size=BATCH_SIZE, weight_decay=WEIGHT_DECAY, device=str(DEVICE))
    print("best config:", best.to_dict())
    plot_cv()


def best_config():
    """Configuration with the highest mean CV macro-F1."""
    cv = pd.read_csv(CV_CSV)
    return cv.loc[cv.mean_f1.idxmax()]


def run_final():
    """Final CNN with the CV-selected configuration: 3 seeds, then the weighted version."""
    cfg = best_config()
    train, val = load_labeled("train"), load_labeled("val")
    mean, std = channel_stats(data.load_images("train")[0])
    splits = load_eval_splits()
    runs = [(f"cnn_seed{s}", s, 1.0) for s in SEEDS] + [("cnn_weighted", 0, POS_WEIGHT)]
    for name, seed, pos_weight in runs:
        set_seed(seed)
        model = SmallCNN(int(cfg.filters), cfg.dropout).to(DEVICE)
        model, summary = fit_with_val(name, model, cfg.lr, FINAL_EPOCHS, FINAL_PATIENCE,
                                      train, val, mean, std, pos_weight)
        save_scores(name, model, mean, std, splits)
        if name == "cnn_seed0":
            save_scores("cnn", model, mean, std, splits)
        update_best(**{name: dict(seed=seed, **summary)})
        print(name, summary, flush=True)
    update_best(reported_cnn="cnn_seed0 (fixed in advance)", normalization=dict(mean=mean, std=std))
    plot_learning_curves()


def run_resnet():
    """Fine-tune all layers of ResNet18. The learning rate is the one with the lowest val loss."""
    train, val = load_labeled("train"), load_labeled("val")
    trials, best_model, best = {}, None, None
    for lr in RESNET_LRS:
        set_seed(0)
        name = f"resnet18_lr{lr:g}"
        model, summary = fit_with_val(name, ResNet18Binary().to(DEVICE), lr, RESNET_EPOCHS,
                                      RESNET_PATIENCE, train, val, IMAGENET_MEAN, IMAGENET_STD)
        trials[f"{lr:g}"] = summary
        print(name, summary, flush=True)
        if best is None or summary["val_loss"] < best["val_loss"]:
            best_model, best = model, summary
    print(f"ResNet18 lr={best['lr']:g} chosen from {RESNET_LRS} by VALIDATION loss")
    save_scores("resnet18", best_model, IMAGENET_MEAN, IMAGENET_STD, load_eval_splits())
    update_best(resnet18=dict(seed=0, lr_selected_on="val loss", **best), resnet18_lr_trials=trials)
    plot_learning_curves()


# --------------------------------------------------------------------- figures

INK, GRAY, GRID_COLOR = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRAY)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9, colors=GRAY)


def plot_cv():
    """Mean CV macro-F1 (+- 1 std over folds) against learning rate."""
    cv = pd.read_csv(CV_CSV)
    drops = sorted(cv.dropout.unique())
    fig, axes = plt.subplots(1, len(drops), figsize=(6.5, 2.9), sharey=True, layout="constrained")
    lrs = sorted(cv.lr.unique())
    for ax, d in zip(np.atleast_1d(axes), drops):
        for filters, color, marker, dx in zip(sorted(cv.filters.unique()), (BLUE, ORANGE), "os", (-0.05, 0.05)):
            s = cv[(cv.dropout == d) & (cv.filters == filters)].sort_values("lr")
            x = np.array([lrs.index(v) for v in s.lr]) + dx
            ax.errorbar(x, s.mean_f1, yerr=s.std_f1, color=color, marker=marker, markersize=6,
                        linewidth=1.8, elinewidth=1.1, capsize=3, label=f"{filters} base filters")
        ax.set_title(f"Dropout = {d}", fontsize=10, color=INK)
        ax.set_xticks(range(len(lrs)), [f"{v:g}" for v in lrs])
        ax.set_xlabel("Learning rate", fontsize=10, color=INK)
        ax.margins(x=0.12)
        style_axes(ax)
    axes[0].set_ylabel("CV macro-F1 (mean ± std)", fontsize=10, color=INK)
    axes[0].legend(fontsize=9, frameon=False, loc="lower right")
    fig.savefig(data.FIGURES_DIR / "cv_cnn.png", dpi=200)
    plt.close(fig)


def plot_learning_curves():
    """Loss and accuracy per epoch for the reported CNN and, once trained, ResNet18."""
    hist, best = pd.read_csv(HISTORY_CSV), json.loads(BEST_JSON.read_text())
    runs = []
    if "cnn_seed0" in best:
        runs.append(("cnn_seed0", "CNN from scratch", best["cnn_seed0"]))
    if "resnet18" in best:
        runs.append((f"resnet18_lr{best['resnet18']['lr']:g}", "Fine-tuned ResNet18", best["resnet18"]))
    fig, axes = plt.subplots(2, len(runs), figsize=(6.5, 4.8), squeeze=False, sharey="row",
                             sharex="col", layout="constrained")
    for col, (run, title, info) in enumerate(runs):
        h = hist[hist.run == run]
        for row, (metric, label) in enumerate([("loss", "Loss (BCE)"), ("acc", "Accuracy")]):
            ax = axes[row, col]
            ax.plot(h.epoch, h[f"train_{metric}"], color=BLUE, linewidth=1.8, label="train (augmented)")
            ax.plot(h.epoch, h[f"val_{metric}"], color=ORANGE, linewidth=1.8, linestyle="--", label="validation")
            ax.axvline(info["best_epoch"], color=GRAY, linewidth=1, linestyle=":", label="kept epoch")
            if col == 0:
                ax.set_ylabel(label, fontsize=10, color=INK)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            style_axes(ax)
        axes[0, col].set_title(title, fontsize=10, color=INK)
        axes[1, col].set_xlabel("Epoch", fontsize=10, color=INK)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), fontsize=9, frameon=False, ncols=3,
               loc="outside upper center")
    fig.savefig(data.FIGURES_DIR / "learning_curves.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["cv", "final", "resnet", "all"])
    command = parser.parse_args().command
    print(f"device: {DEVICE}")
    if command in ("cv", "all"):
        run_cv()
    if command in ("final", "all"):
        run_final()
    if command in ("resnet", "all"):
        run_resnet()
