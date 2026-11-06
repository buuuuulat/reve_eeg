"""Training diagnostics: learning curves and calibration (model confidence) plots to spot overfitting.

Used in two ways:

1. Library, by dt_cross_fitting.py (cross_fitting.save_plots=true).
2. CLI for dt.py runs, without any change to dt.py: parses the per-epoch lines of the dt.py log and
   re-evaluates the saved checkpoint (model rebuilt from the run's .hydra/config.yaml) on train/val/test:

    python src/training_plots.py outputs/<run>/seed0 --log logs/<run>_seed0.log

   Writes <run_dir>/plots/: learning_curves.png, calibration.png, history.csv, summary.json.
"""

import argparse
import csv
import json
import os
import re
from itertools import pairwise
from os.path import join as pjoin

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Palette (categorical slots 1-3 of the validated reference palette, light mode) and neutral inks.
SPLIT_COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}
INK, INK_2, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "semibold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "legend.labelcolor": INK_2,
    "font.size": 9,
    "lines.linewidth": 2,
}


# METRICS


def calibration_metrics(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    preds = probs.argmax(1)
    conf = probs.max(1)
    correct = preds == labels
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    acc = float(correct.mean())
    per_class = [correct[labels == c].mean() for c in np.unique(labels)]
    return {
        "n": len(labels),
        "acc": acc,
        "balanced_acc": float(np.mean(per_class)),
        "mean_max_prob": float(conf.mean()),
        "overconfidence": float(conf.mean() - acc),
        "nll": float(-np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean()),
        "ece": float(ece),
    }


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / temperature
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# HISTORY


def save_history_csv(history: list[dict], path: str):
    keys: list[str] = []
    for rec in history:
        keys += [k for k in rec if k not in keys]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


# dt.py prints, once per epoch:
# "Stage lp | Val (  3 best test: 0.612,best val: 0.571,val: 0.571,  LR 0.00010000, patience  0/  6, train_loss: 1.2 "
_DT_EPOCH_RE = re.compile(
    r"Stage (?P<stage>\w+) \| Val \(\s*(?P<epoch>\d+) best test: (?P<best_test>[-\d.]+),"
    r"best val: (?P<best_val>[-\d.]+),"
    r"val: (?P<val>[-\d.]+),\s+LR (?P<lr>[-\d.eE+]+), patience\s*(?P<patience>\d+)/\s*\d+, "
    r"train_loss: (?P<train_loss>[-\w.]+)",
)


def parse_dt_log(path: str) -> tuple[list[dict], int | None]:
    """Parses a dt.py stdout log. Returns the epoch history and the index of the epoch of model_best.pth.

    dt.py resets the best val at every stage and keeps overwriting model_best.pth, so the saved checkpoint is the
    first epoch with the maximal val of the LAST stage.
    """
    with open(path, errors="replace") as f:
        text = f.read()
    history = []
    for m in _DT_EPOCH_RE.finditer(text):  # finditer: robust to tqdm "\r" on the same line
        history.append(
            {
                "stage": m["stage"],
                "epoch": int(m["epoch"]),
                "train_loss": float(m["train_loss"]),
                "lr": float(m["lr"]),
                "val_balanced_acc": float(m["val"]),
                "test_balanced_acc_at_best_val": float(m["best_test"]),
            },
        )
    best_idx = None
    if history:
        last_stage = history[-1]["stage"]
        idx = [i for i, r in enumerate(history) if r["stage"] == last_stage]
        best_idx = max(idx, key=lambda i: (history[i]["val_balanced_acc"], -i))
    return history, best_idx


# PLOTS


def _series(history, key):
    xs = [i for i, r in enumerate(history) if r.get(key) is not None and np.isfinite(r[key])]
    return xs, [history[i][key] for i in xs]


def plot_learning_curves(  # noqa: C901, PLR0912
    history: list[dict],
    path: str,
    title: str = "",
    best_idx: int | None = None,
):
    """Small multiples over epochs (x = global epoch across stages). Keys used when present:
    train_loss, train_nll, val_nll, {train,val,test}_balanced_acc, test_balanced_acc_at_best_val,
    {train,val}_mean_max_prob, {train,val}_acc (for overconfidence), lr.
    """
    if not history:
        return
    hist = [dict(r) for r in history]
    for r in hist:  # overconfidence = mean max prob - accuracy (0 = calibrated)
        for split in ("train", "val"):
            if r.get(f"{split}_mean_max_prob") is not None and r.get(f"{split}_acc") is not None:
                r[f"{split}_overconfidence"] = r[f"{split}_mean_max_prob"] - r[f"{split}_acc"]

    panels = [
        (
            "Loss (cross-entropy)",
            [
                ("train loss (batches)", "train_loss", SPLIT_COLORS["train"], "-"),
                ("train NLL (eval)", "train_nll", SPLIT_COLORS["train"], "--"),
                ("val NLL", "val_nll", SPLIT_COLORS["val"], "-"),
            ],
        ),
        (
            "Balanced accuracy",
            [
                ("train", "train_balanced_acc", SPLIT_COLORS["train"], "-"),
                ("val", "val_balanced_acc", SPLIT_COLORS["val"], "-"),
                ("test", "test_balanced_acc", SPLIT_COLORS["test"], "-"),
                ("test at best val", "test_balanced_acc_at_best_val", SPLIT_COLORS["test"], "steps"),
            ],
        ),
        (
            "Confidence (mean max prob)",
            [
                ("train", "train_mean_max_prob", SPLIT_COLORS["train"], "-"),
                ("val", "val_mean_max_prob", SPLIT_COLORS["val"], "-"),
            ],
        ),
        (
            "Overconfidence (mean max prob - accuracy)",
            [
                ("train", "train_overconfidence", SPLIT_COLORS["train"], "-"),
                ("val", "val_overconfidence", SPLIT_COLORS["val"], "-"),
            ],
        ),
        ("Learning rate", [("lr", "lr", INK_2, "-")]),
    ]
    panels = [(t, [s for s in ss if _series(hist, s[1])[0]]) for t, ss in panels]
    panels = [(t, ss) for t, ss in panels if ss]

    # stage boundaries
    boundaries = [(i, hist[i]["stage"]) for i in range(len(hist)) if i == 0 or hist[i]["stage"] != hist[i - 1]["stage"]]

    with plt.rc_context(STYLE):
        ncols = 2
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.1 * nrows), squeeze=False)
        for ax, (ptitle, series) in zip(axes.flat, panels):
            for label, key, color, style in series:
                xs, ys = _series(hist, key)
                if style == "steps":
                    ax.step(xs, ys, where="post", color=color, linewidth=1.5, linestyle=":", label=label)
                else:
                    ax.plot(xs, ys, color=color, linestyle=style, label=label)
                    if len(xs) <= 40:
                        ax.plot(xs, ys, "o", color=color, markersize=3.5, markeredgecolor=SURFACE, markeredgewidth=1)
            if ptitle.startswith("Overconfidence"):
                ax.axhline(0, color=BASELINE, linewidth=1)
            if ptitle == "Learning rate":
                ax.set_yscale("log")
            for i, stage in boundaries[1:]:
                ax.axvline(i - 0.5, color=BASELINE, linestyle="--", linewidth=1)
            if best_idx is not None:
                ax.axvline(best_idx, color=INK_MUTED, linestyle=":", linewidth=1.2)
            ax.set_title(ptitle, loc="left")
            ax.set_xlabel("epoch (all stages)")
            if len(series) > 1:
                ax.legend(loc="best")
        for ax in list(axes.flat)[len(panels) :]:
            ax.axis("off")

        # stage names and the checkpoint marker on the first panel only (selective labels)
        ax0 = axes.flat[0]
        top = ax0.get_ylim()[1]
        for i, stage in boundaries:
            ax0.text(i, top, f" {stage}", color=INK_MUTED, fontsize=8, va="top")
        if best_idx is not None:
            ax0.text(best_idx, ax0.get_ylim()[0], " checkpoint", color=INK_MUTED, fontsize=8, va="bottom")

        if title:
            fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11, fontweight="semibold")
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)


def _reliability(probs, labels, n_bins=10):
    conf, correct = probs.max(1), probs.argmax(1) == labels
    edges = np.linspace(0, 1, n_bins + 1)
    xs, ys = [], []
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    return xs, ys


def plot_calibration(splits: dict[str, dict], path: str, title: str = "", temperature: float | None = None):
    """One column per split: reliability diagram (top) and confidence histogram, correct vs wrong (bottom).

    splits: name -> {"probs": [N, C] at T=1, "labels": [N], optional "probs_t": [N, C] at `temperature`}.
    The color of a column comes from the split family in its name (train/val/test).
    """

    def color_of(name):
        return next((c for k, c in SPLIT_COLORS.items() if k in name), SPLIT_COLORS["train"])

    with plt.rc_context(STYLE):
        n = len(splits)
        fig, axes = plt.subplots(2, n, figsize=(3.7 * n, 7.0), squeeze=False)
        for j, (name, d) in enumerate(splits.items()):
            probs, labels, color = d["probs"], d["labels"], color_of(name)
            m1 = calibration_metrics(probs, labels)
            lines = [
                f"T=1    acc {m1['acc']:.3f}  conf {m1['mean_max_prob']:.3f}  NLL {m1['nll']:.2f}  ECE {m1['ece']:.3f}",
            ]
            ax = axes[0, j]
            ax.plot([0, 1], [0, 1], color=BASELINE, linestyle="--", linewidth=1)
            xs, ys = _reliability(probs, labels)
            ax.plot(xs, ys, "-o", color=color, markersize=4.5, markeredgecolor=SURFACE)
            if d.get("probs_t") is not None and temperature is not None:
                mt = calibration_metrics(d["probs_t"], labels)
                xs, ys = _reliability(d["probs_t"], labels)
                ax.plot(xs, ys, "--s", color=color, markersize=4.5, markeredgecolor=SURFACE)
                lines.append(
                    f"T={temperature:<5.1f}            conf {mt['mean_max_prob']:.3f}  "
                    f"NLL {mt['nll']:.2f}  ECE {mt['ece']:.3f}",
                )
            ax.set_xlim(0, 1.02)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{name} (n={len(labels)})", loc="left", pad=12 + 10 * len(lines))
            ax.text(
                0,
                1.03,
                "\n".join(lines),
                transform=ax.transAxes,
                va="bottom",
                fontsize=7,
                color=INK_2,
                family="monospace",
            )
            ax.set_xlabel("confidence (max prob)")
            ax.set_ylabel("accuracy")

            ax = axes[1, j]
            conf, correct = probs.max(1), probs.argmax(1) == labels
            bins = np.linspace(1.0 / probs.shape[1], 1.0, 21)
            w = np.full(len(conf), 1.0 / len(conf))
            ax.hist(
                conf[correct],
                bins=bins,
                weights=w[correct],
                color=color,
                edgecolor=SURFACE,
                linewidth=1,
                label="correct",
            )
            ax.hist(
                conf[~correct],
                bins=bins,
                weights=w[~correct],
                histtype="step",
                hatch="////",
                color=INK_2,
                linewidth=1.2,
                label="wrong",
            )
            ax.set_title("confidence distribution, T=1", loc="left")
            ax.set_xlabel("confidence (max prob)")
            ax.set_ylabel("fraction of samples")
            ax.legend(loc="upper left")

        # one shared legend for the line styles of the reliability diagrams (colors = splits, named in titles)
        handles = [
            plt.Line2D([], [], color=BASELINE, linestyle="--", linewidth=1, label="perfect calibration"),
            plt.Line2D([], [], color=INK_2, linestyle="-", marker="o", markersize=4.5, label="T=1"),
        ]
        if temperature is not None:
            handles.append(
                plt.Line2D(
                    [],
                    [],
                    color=INK_2,
                    linestyle="--",
                    marker="s",
                    markersize=4.5,
                    label=f"T={temperature:.1f}",
                ),
            )
        fig.legend(handles=handles, loc="upper right", ncol=len(handles), bbox_to_anchor=(0.995, 0.995))
        if title:
            fig.suptitle(title, x=0.01, y=0.99, ha="left", color=INK, fontsize=11, fontweight="semibold")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(path, dpi=130)
        plt.close(fig)


# CLI FOR dt.py RUNS


def _evaluate_checkpoint(run_dir, config_path, checkpoint, max_samples, device):
    """Rebuilds the model from the run config, loads the checkpoint, returns {split: (logits, labels)}."""
    import hydra  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from omegaconf import OmegaConf  # noqa: PLC0415
    from torch.utils.data import Subset  # noqa: PLC0415

    import dt_cross_fitting as cf  # noqa: PLC0415  (registers the OmegaConf resolvers)

    args = OmegaConf.load(config_path or pjoin(run_dir, ".hydra", "config.yaml"))
    args.trainer.device = device
    state = torch.load(checkpoint or pjoin(run_dir, "model_best.pth"), map_location="cpu")

    # Build the architecture without downloading the pretrained weights (they are overwritten by the checkpoint
    # anyway); fall back to the original pretrained_path if the local encoder config does not match.
    pretrained = args.pretrained_path
    args.pretrained_path = None
    model = cf.build_model(args)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        args.pretrained_path = pretrained
        model = cf.build_model(args)
        model.load_state_dict(state, strict=True)
    model.to(device)

    splits = list(args.task.data_loader.get("splits", ["train", "val", "test"]))
    bs = args.task.data_loader.batch_size or 64
    out = {}
    for name, split in zip(("train", "val", "test"), splits):
        ds = hydra.utils.instantiate(args.task.data_loader.dataset, mode=split)
        idx = np.arange(len(ds))
        if max_samples and len(idx) > max_samples:
            idx = np.sort(np.random.default_rng(0).choice(idx, max_samples, replace=False))
        loader = torch.utils.data.DataLoader(Subset(ds, idx.tolist()), batch_size=bs, collate_fn=ds.collate)
        out[name] = cf.predict(model, loader, args)
        print(f"{name}: {len(idx)} samples evaluated")
    return out


def main():
    parser = argparse.ArgumentParser(description="Learning curves + calibration plots for a dt.py run.")
    parser.add_argument("run_dir", help="Hydra run dir of dt.py (contains model_best.pth and .hydra/config.yaml)")
    parser.add_argument("--log", help="stdout log of the run (e.g. logs/<run>_seed0.log) -> learning curves")
    parser.add_argument("--checkpoint", help="default: <run_dir>/model_best.pth")
    parser.add_argument("--config", help="default: <run_dir>/.hydra/config.yaml")
    parser.add_argument("--out", help="default: <run_dir>/plots")
    parser.add_argument("--max-samples", type=int, default=0, help="evaluate at most N samples per split (0 = all)")
    parser.add_argument("--no-eval", action="store_true", help="only learning curves from the log, no checkpoint eval")
    parser.add_argument("--device", default=None, help="default: cuda > mps > cpu")
    a = parser.parse_args()

    out_dir = a.out or pjoin(a.run_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.relpath(os.path.abspath(a.run_dir), os.path.abspath(pjoin(a.run_dir, "..", "..")))
    summary: dict = {"run_dir": os.path.abspath(a.run_dir)}

    if a.log:
        history, best_idx = parse_dt_log(a.log)
        if history:
            save_history_csv(history, pjoin(out_dir, "history.csv"))
            plot_learning_curves(history, pjoin(out_dir, "learning_curves.png"), f"{name}: learning curves", best_idx)
            summary["epochs"] = len(history)
            summary["checkpoint_epoch"] = None if best_idx is None else history[best_idx]
            print(f"learning curves: {len(history)} epochs parsed from {a.log}")
        else:
            print(f"WARNING: no dt.py epoch lines found in {a.log}")

    if not a.no_eval:
        import torch  # noqa: PLC0415

        device = a.device or (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        res = _evaluate_checkpoint(a.run_dir, a.config, a.checkpoint, a.max_samples, device)
        from dt_cross_fitting import fit_temperature  # noqa: PLC0415

        t_val = fit_temperature(*res["val"])  # temperature scaling fitted on val only
        splits = {s: {"probs": _softmax(lg), "probs_t": _softmax(lg, t_val), "labels": y} for s, (lg, y) in res.items()}
        plot_calibration(splits, pjoin(out_dir, "calibration.png"), f"{name}: calibration (T fitted on val)", t_val)
        summary["temperature_fitted_on_val"] = t_val
        summary["metrics_T1"] = {s: calibration_metrics(d["probs"], d["labels"]) for s, d in splits.items()}
        summary["metrics_T_val"] = {s: calibration_metrics(d["probs_t"], d["labels"]) for s, d in splits.items()}
        for s, m in summary["metrics_T1"].items():
            print(
                f"{s:5}: bal_acc {m['balanced_acc']:.3f}, conf {m['mean_max_prob']:.3f}, "
                f"overconf {m['overconfidence']:+.3f}, NLL {m['nll']:.2f}, ECE {m['ece']:.3f}",
            )
        print(f"temperature fitted on val: {t_val:.2f}")

    with open(pjoin(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"plots saved to {out_dir}")


if __name__ == "__main__":
    main()
