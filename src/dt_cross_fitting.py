"""Cross-fitted (out-of-fold) teacher training for knowledge distillation of REVE.

REVE overfits the train split (~99% train accuracy), so its predictions on the samples it was trained on are
almost one-hot and useless as soft targets. This script splits the *train* split into K folds (by subject by
default), trains one teacher per fold on the other K-1 folds and predicts the held-out fold. Every train sample
thus gets a soft label from a teacher that has never seen it (nor its subject). Val/test samples get the mean
prediction of all K teachers. Val/test are never used for training: val is used for early stopping exactly as
in dt.py, test is only reported.

Same CLI as dt.py, plus the `cross_fitting.*` options (see configs/config_dt_cross_fitting.yaml):

    torchrun --nproc_per_node=1 src/dt_cross_fitting.py task=physio training_mode=lp \
        pretrained_path=hf:brain-bzh/reve-base +data_root=/path/to/data \
        cross_fitting.n_folds=5 cross_fitting.save_teachers=true cross_fitting.save_soft_labels=true

Output layout (one directory per run):

    runs/cross_fitting/<run_name>/
        README.md                     human-readable description of the run + results
        manifest.json                 machine-readable: folds, held-out subjects, metrics, paths
        config.yaml                   fully resolved config
        train.log                     stdout of the run
        models/fold_<i>/teacher.pth   ReveClassifier state_dict (same format as dt.py's model_best.pth)
        models/fold_<i>/teacher_info.json
        data/soft_labels/{train_oof,val_ensemble,test_ensemble}.npz
                                      soft labels only, keyed by sample id (= LMDB key): the dataset itself is
                                      never modified, so there is no need to copy it
        data/<dataset_name>/          optional (save_dataset=true): LMDB copy of the dataset with the soft-label
                                      fields added to every record
"""

import json
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
import time
from builtins import print as bprint
from contextlib import nullcontext
from datetime import datetime
from os.path import join as pjoin
from types import SimpleNamespace

import hydra
import idr_torch
import lmdb
import numpy as np
import torch
import torch.distributed as dist
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

import training_plots
from configs.resolver import register_resolvers
from downstream_tasks.dataloaders import LMDBDataset
from dt import FREQ, classifier_dropout, dtype_map, set_stage_dropout, train_one_epoch
from models.classifier import ReveClassifier
from models.encoder import REVE
from utils.model_utils import (
    freeze_model,
    get_flattened_output_dim,
    load_cls_query_token,
    load_encoder_checkpoint,
    unfreeze_model,
)
from utils.optim import get_lr_scheduler, get_optimizer


register_resolvers()

MANIFEST_NAME = "manifest.json"

# Patterns tried (in order) to extract the subject id from a sample id when cross_fitting.group_regex is null.
KNOWN_GROUP_PATTERNS = (
    ("PhysioNet-MI", re.compile(r"^(S\d{3})R\d{2}-\d+$")),  # S001R04-12 -> S001
    ("Mumtaz", re.compile(r"^((?:H|MDD)\s*S\d+)\b")),  # "H S1 EC_3" -> "H S1"
)
_TRAILING_INDEX = re.compile(r"[-_]\d+$")
_FILE_EXT = re.compile(r"\.(pkl|pickle|npy|npz|edf|mat|fif|set)$", re.IGNORECASE)


# UTILS


def print(*args, **kwargs):
    if idr_torch.is_master or kwargs.pop("force", False):
        bprint(*args, **kwargs)


class _Tee:
    """Duplicates stdout into the run log file."""

    def __init__(self, stream, path):
        self.stream = stream
        self.file = open(path, "a", buffering=1)  # noqa: SIM115

    def write(self, data):
        self.stream.write(data)
        self.file.write(data)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def isatty(self):
        return self.stream.isatty()


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def barrier():
    if is_dist():
        dist.barrier()


def broadcast_object(obj):
    """Broadcast a picklable object from rank 0 to all ranks."""
    if not is_dist():
        return obj
    container = [obj]
    dist.broadcast_object_list(container, src=0)
    return container[0]


def seed_everything(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def write_json(path, obj):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(to_jsonable(obj), f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def git_commit() -> str | None:
    try:
        src_dir = os.path.dirname(os.path.abspath(__file__))
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src_dir, capture_output=True, text=True, check=True)
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=src_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:  # noqa: BLE001
        return None


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / temperature
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll_at_temperature(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    probs = softmax(logits, temperature)
    return float(-np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature scaling: T minimizing the NLL of softmax(logits / T), searched in log-space on [0.05, 150]."""
    res = minimize_scalar(
        lambda log_t: nll_at_temperature(logits, labels, float(np.exp(log_t))),
        bounds=(np.log(0.05), np.log(150.0)),
        method="bounded",
    )
    return float(np.exp(res.x))


def loader_kwargs(args: DictConfig) -> dict:
    kw = OmegaConf.to_container(args.loader, resolve=True)
    assert isinstance(kw, dict)
    if kw.get("num_workers", 0) == 0:
        kw.pop("persistent_workers", None)
        kw.pop("prefetch_factor", None)
    return kw


def make_loader(dataset, subset_idx, batch_size, shuffle, args, seed=0) -> DataLoader:  # noqa: PLR0913
    ds = dataset if subset_idx is None else Subset(dataset, subset_idx.tolist())
    return DataLoader(
        ds,
        batch_size=batch_size,
        collate_fn=dataset.collate,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        **loader_kwargs(args),
    )


# MODEL


def build_model(args: DictConfig) -> ReveClassifier:
    """Same model construction as dt.py."""
    cls_query_token = None
    if args.pretrained_path and "hf:" in args.pretrained_path:
        model_id = args.pretrained_path.split("hf:")[-1]
        print(f"Loading encoder from Hugging Face: {model_id}")
        encoder, cls_query_token = REVE.from_pretrained(
            model_id,
            cache_dir=hydra.utils.to_absolute_path(args.get("cache_dir", ".cache")),
        )
    else:
        backbone_args = SimpleNamespace(
            embed_dim=args.encoder.transformer.embed_dim,
            depth=args.encoder.transformer.depth,
            heads=args.encoder.transformer.heads,
            head_dim=args.encoder.transformer.head_dim,
            mlp_dim_ratio=args.encoder.transformer.mlp_dim_ratio,
            use_geglu=args.encoder.transformer.use_geglu,
        )
        encoder = REVE(
            args_backbone=backbone_args,
            freqs=args.encoder.freqs,
            patch_size=args.encoder.patch_size,
            overlap_size=args.encoder.patch_overlap,
            noise_ratio=args.encoder.noise_ratio,
        )
        if args.pretrained_path and os.path.exists(args.pretrained_path):
            load_encoder_checkpoint(encoder, args.pretrained_path)
        else:
            print(f"Warning: Pretrained path {args.pretrained_path} not found or not specified.")

    if "n_chans" not in args.task:
        raise ValueError("n_chans must be specified in the task config")
    if "duration" not in args.task:
        raise ValueError("duration must be specified in the task config")

    n_chans = args.task.n_chans
    n_timepoints = int(args.task.duration * FREQ)
    print(f"Detected input shape: Chans={n_chans}, Timepoints={n_timepoints}")

    out_shape = None
    if args.task.classifier.pooling == "no":
        out_shape = get_flattened_output_dim(args, n_timepoints, n_chans)

    model = ReveClassifier(
        encoder=encoder,
        n_classes=args.task.classifier.n_classes,
        dropout=classifier_dropout(args),
        pooling=args.task.classifier.pooling,
        out_shape=out_shape,
    )

    if args.pretrained_path and "hf:" in args.pretrained_path:
        if cls_query_token is not None:
            print("Loading cls_query_token from Hugging Face checkpoint")
            model.cls_query_token.data.copy_(cls_query_token)
        else:
            print("WARNING: cls_query_token not found in Hugging Face checkpoint")
    elif args.pretrained_path and os.path.exists(args.pretrained_path):
        load_cls_query_token(model, args.pretrained_path)
    else:
        print(
            f"Warning: Pretrained path {args.pretrained_path} not found or not specified. cls_query_token not loaded.",
        )

    return model


def cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


# EVALUATION


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, config: DictConfig) -> tuple[np.ndarray, np.ndarray]:
    """Returns (logits [N, C] float32, labels [N] int64) in loader order."""
    model.eval()
    device = config.trainer.device
    dtype_str = config.trainer.get("torch_dtype", "fp32")
    amp_dtype = dtype_map.get(dtype_str, torch.float32)
    ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if "cuda" in device else nullcontext()

    all_logits, all_labels = [], []
    for batch in tqdm(loader, disable=not idr_torch.is_master, leave=False, desc="predict"):
        data = batch["sample"].to(device, non_blocking=True)
        pos = batch["pos"].to(device, non_blocking=True)
        with ctx:
            output = model(data, pos)
        all_logits.append(output.float().cpu())
        all_labels.append(batch["label"].reshape(-1).long().cpu())
    return torch.cat(all_logits).numpy().astype(np.float32), torch.cat(all_labels).numpy()


def compute_metrics(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> dict:
    probs = softmax(logits, temperature)
    return compute_metrics_from_probs(probs, labels)


def compute_metrics_from_probs(probs: np.ndarray, labels: np.ndarray) -> dict:
    n_classes = probs.shape[1]
    preds = probs.argmax(axis=1)
    eps = 1e-12
    entropy = -(probs * np.log(probs + eps)).sum(axis=1)
    metrics = {
        "n": len(labels),
        "acc": float((preds == labels).mean()),
        "balanced_acc": float(balanced_accuracy_score(labels, preds)),
        "cohen_kappa": float(cohen_kappa_score(labels, preds)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted")),
        "nll": float(-np.log(probs[np.arange(len(labels)), labels] + eps).mean()),
        "mean_max_prob": float(probs.max(axis=1).mean()),
        "mean_entropy_normalized": float(entropy.mean() / np.log(n_classes)),
    }
    if n_classes == 2 and len(np.unique(labels)) == 2:
        metrics["auroc"] = float(roc_auc_score(labels, probs[:, 1]))
        metrics["auc_pr"] = float(average_precision_score(labels, probs[:, 1]))
    return metrics


def evaluate(model: nn.Module, loader: DataLoader, config: DictConfig) -> dict:
    """Evaluated on master, broadcast to all ranks (as in dt.py)."""
    metrics = compute_metrics(*predict(model, loader, config)) if idr_torch.is_master else None
    return broadcast_object(metrics)


def fmt_metrics(m: dict, keys=("acc", "balanced_acc", "cohen_kappa", "f1_weighted", "mean_max_prob")) -> str:
    return ", ".join(f"{k}={m[k]:.4f}" for k in keys if k in m)


# TRAINING


def train_stage(  # noqa: PLR0913
    config: DictConfig,
    current_cfg: DictConfig,
    model: ReveClassifier | DDP,
    train_loader: DataLoader,
    val_loader: DataLoader,
    stage_name: str,
    tracker: dict,
):
    """Same loop as dt.train_stage, but keeps the best (by val) weights in memory instead of writing to CWD.

    `tracker` is shared across stages (lp -> ft) and holds the overall best weights and the epoch history.
    """
    device = config.trainer.device
    dtype_str = config.trainer.get("torch_dtype", "fp32")
    scaler = torch.amp.GradScaler(device="cuda", enabled="cuda" in device and dtype_str in ("fp16", "float16"))
    criterion = nn.CrossEntropyLoss()
    selection_metric = config.cross_fitting.selection_metric

    optimizer = get_optimizer(filter(lambda p: p.requires_grad, model.parameters()), current_cfg.optimizer)
    scheduler = get_lr_scheduler(optimizer, current_cfg, len(train_loader))

    warmup_epochs = current_cfg.warmup_epochs
    warmup_scheduler = None
    if warmup_epochs > 0:
        total_steps = len(train_loader) * warmup_epochs

        def exponential_warmup_lambda(step):
            return (10 ** (step / total_steps) - 1) / 9 if step < total_steps else 1.0

        warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=exponential_warmup_lambda)

    og_model = model.module if isinstance(model, DDP) else model
    n_epochs = current_cfg.n_epochs
    patience_limit = current_cfg.patience
    best_stage_val, patience = -float("inf"), 0

    print(f"[{tracker['tag']}] Starting stage {stage_name} for {n_epochs} epochs. Device: {device}")
    for epoch in range(n_epochs):
        warmup = epoch < warmup_epochs
        train_loss = train_one_epoch(
            model,
            criterion,
            optimizer,
            scaler,
            train_loader,
            warmup_scheduler if warmup else None,
            config,
            current_cfg,
        )
        val_metrics = evaluate(og_model, val_loader, config)
        score = val_metrics[selection_metric]
        # train subset in eval mode: the train/val gap per epoch shows overfitting (only for plots, not for selection)
        train_metrics = (
            evaluate(og_model, tracker["train_eval_loader"], config) if tracker.get("train_eval_loader") else {}
        )

        if score > best_stage_val:
            best_stage_val, patience = score, 0
        else:
            patience += 1

        if score > tracker["best_score"]:
            tracker.update(best_score=score, best_epoch=epoch, best_stage=stage_name, best_val_metrics=val_metrics)
            tracker["best_history_index"] = len(tracker["history"])
            if idr_torch.is_master:
                tracker["best_state"] = cpu_state_dict(og_model)

        lr_curr = optimizer.param_groups[0]["lr"]
        tracker["history"].append(
            {
                "stage": stage_name,
                "epoch": epoch,
                "train_loss": train_loss,
                "lr": lr_curr,
                **{f"val_{k}": v for k, v in val_metrics.items()},
                **{f"train_{k}": v for k, v in train_metrics.items()},
            },
        )
        print(
            f"[{tracker['tag']}] Stage {stage_name} | epoch {epoch:3d} | train_loss {train_loss:.4f} | "
            f"val {selection_metric} {score:.4f} (best {tracker['best_score']:.4f}) | "
            f"LR {lr_curr:.8f} | patience {patience:3d}/{patience_limit + 1:3d}",
        )

        if epoch > warmup_epochs:
            scheduler.step(val_metrics["acc"])
        if patience > patience_limit:
            print(f"[{tracker['tag']}] Stage {stage_name} finished due to patience limit.")
            break


def train_teacher(  # noqa: PLR0913
    args,
    og_model,
    init_state,
    modes,
    train_ds,
    train_idx,
    val_loader,
    fold,
    n_folds,
) -> dict:
    """Trains one teacher from the initial weights on `train_idx`; returns the tracker with the chosen weights."""
    seed_everything(args.seed + 1000 * fold + idr_torch.rank)
    og_model.load_state_dict(init_state)

    tracker = {
        "tag": f"fold {fold}/{n_folds - 1}",
        "best_score": -float("inf"),
        "best_epoch": None,
        "best_stage": None,
        "best_val_metrics": None,
        "best_state": None,
        "best_history_index": None,
        "history": [],
        "train_eval_loader": None,
    }
    n_train_eval = int(args.cross_fitting.get("plots_train_samples", 0) or 0) if args.cross_fitting.save_plots else 0
    if n_train_eval > 0:
        rng = np.random.default_rng(args.seed * 1000 + fold)
        sub = np.sort(rng.choice(train_idx, min(n_train_eval, len(train_idx)), replace=False))
        tracker["train_eval_loader"] = make_loader(train_ds, sub, args.task.data_loader.batch_size, False, args)

    model: ReveClassifier | DDP = og_model
    for mode in modes:
        if mode == "lp":
            print(">>> Setup Linear Probing (LP)")
            freeze_model(og_model)
            current_cfg = args.task.linear_probing
        else:
            print(">>> Setup Fine-Tuning (FT)")
            unfreeze_model(og_model)
            current_cfg = args.task.fine_tuning
        print(f"Head dropout for stage {mode}: {set_stage_dropout(og_model, current_cfg, args)}")

        if args.cross_fitting.checkpoint_scope == "last_stage":
            # as in dt.py: the best checkpoint is searched within the last stage only (lp+ft -> best of ft)
            tracker.update(
                best_score=-float("inf"),
                best_epoch=None,
                best_stage=None,
                best_val_metrics=None,
                best_history_index=None,
            )
            tracker["best_state"] = None

        if idr_torch.size > 1:
            model = DDP(og_model, device_ids=[idr_torch.local_rank], find_unused_parameters=mode == "lp")
        else:
            model = og_model

        batch_size = current_cfg.get("batch_size", None) or args.task.data_loader.batch_size
        train_loader = make_loader(
            train_ds,
            train_idx,
            batch_size,
            shuffle=True,
            args=args,
            seed=args.task.data_loader.seed * 1000 + fold,
        )
        train_stage(args, current_cfg, model, train_loader, val_loader, mode, tracker)

    if args.cross_fitting.teacher_checkpoint == "last" or tracker["best_state"] is None:
        tracker["checkpoint"] = "last"
    else:
        tracker["checkpoint"] = "best"
        if idr_torch.is_master:
            og_model.load_state_dict(tracker["best_state"])
    if idr_torch.is_master:
        tracker["best_state"] = None  # free memory, the weights are in og_model now
    tracker["train_eval_loader"] = None
    return tracker


def safe_plot(fn, *args, **kwargs):
    """Plots are diagnostics: a plotting error must never kill a training run."""
    try:
        fn(*args, **kwargs)
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: plot {getattr(fn, '__name__', fn)} failed: {e!r}")


# FOLDS


def get_sample_ids(dataset: Dataset) -> tuple[list[str], str]:
    """Returns a string id for every sample of the dataset (used to recover subjects) and its source."""
    keys = getattr(dataset, "keys", None)
    if isinstance(keys, (list, tuple)):
        return [str(k) for k in keys], "lmdb_key"
    if isinstance(getattr(dataset, "files", None), list):  # NeuroLMDataset
        return [os.path.basename(f) for f in dataset.files], "file_name"  # type: ignore[attr-defined]
    if isinstance(getattr(dataset, "file_names", None), list):  # TUEV
        return [os.path.basename(f) for f in dataset.file_names], "file_name"  # type: ignore[attr-defined]
    if isinstance(getattr(dataset, "seqs_labels_path_pair", None), list):  # ISRUC
        ids = [
            f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}#{i}"
            for (p, i), _ in dataset.seqs_labels_path_pair  # type: ignore[attr-defined]
        ]
        return ids, "file_path"
    if isinstance(getattr(dataset, "segs", None), list):  # TUAB: no subject information available
        return [f"seg{s}" for s in dataset.segs], "segment_index"  # type: ignore[attr-defined]
    return [f"idx{i}" for i in range(len(dataset))], "index"  # type: ignore[arg-type]


def auto_group(sample_id: str) -> str:
    for _, pattern in KNOWN_GROUP_PATTERNS:
        m = pattern.match(sample_id)
        if m:
            return m.group(1)
    if "/" in sample_id:  # ISRUC: "<subject dir>/<file>#<idx>"
        return sample_id.split("/", maxsplit=1)[0]
    prev, cur = None, sample_id
    while prev != cur:
        prev = cur
        cur = _TRAILING_INDEX.sub("", _FILE_EXT.sub("", cur))
    return cur or sample_id


def get_groups(sample_ids: list[str], cf: DictConfig) -> np.ndarray:
    if cf.group_by == "sample":
        return np.array(sample_ids)
    if cf.group_by != "subject":
        raise ValueError(f"Unknown cross_fitting.group_by {cf.group_by!r} (expected 'subject' or 'sample')")
    if cf.group_regex:
        pattern = re.compile(cf.group_regex)
        groups = []
        for sid in sample_ids:
            m = pattern.search(sid)
            if m is None:
                raise ValueError(f"group_regex {cf.group_regex!r} does not match sample id {sid!r}")
            groups.append(m.group(1) if m.groups() else m.group(0))
        return np.array(groups)
    return np.array([auto_group(sid) for sid in sample_ids])


def get_labels(dataset: Dataset) -> np.ndarray:
    labels = getattr(dataset, "labels", None)
    if isinstance(labels, (list, np.ndarray)) and len(labels) == len(dataset):  # type: ignore[arg-type]
        return np.asarray(labels, dtype=np.int64)
    out = np.empty(len(dataset), dtype=np.int64)  # type: ignore[arg-type]
    for i in tqdm(range(len(out)), desc="reading train labels", disable=not idr_torch.is_master):
        out[i] = int(np.asarray(dataset[i]["label"]).reshape(-1)[0])
    # LMDBDataset opens its environment lazily on first read. Close it so that DataLoader workers forked later
    # open their own environment: an LMDB environment must not be used after fork().
    db = getattr(dataset, "db", None)
    if db is not None:
        db.close()
        dataset.db = None  # type: ignore[attr-defined]
    return out


def build_folds(labels: np.ndarray, groups: np.ndarray, cf: DictConfig) -> list[tuple[np.ndarray, np.ndarray]]:
    k, seed = cf.n_folds, cf.fold_seed
    if k < 2:
        raise ValueError("cross_fitting.n_folds must be >= 2")
    n_groups = len(np.unique(groups))
    if n_groups < k:
        raise ValueError(f"Only {n_groups} groups in the train split, cannot build {k} folds")

    x = np.zeros(len(labels))
    if cf.group_by == "subject":
        splitter = (
            StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
            if cf.stratify
            else GroupKFold(n_splits=k, shuffle=True, random_state=seed)
        )
        splits = splitter.split(x, labels, groups)
    else:
        splitter = (
            StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            if cf.stratify
            else KFold(n_splits=k, shuffle=True, random_state=seed)
        )
        splits = splitter.split(x, labels)

    folds = [(np.sort(tr), np.sort(ho)) for tr, ho in splits]

    # Sanity checks: held-out folds partition the train split, no subject leaks into its own teacher.
    covered = np.concatenate([ho for _, ho in folds])
    assert len(covered) == len(labels) and len(np.unique(covered)) == len(labels), "folds do not partition the data"
    if cf.group_by == "subject":
        for tr, ho in folds:
            assert not set(groups[tr]) & set(groups[ho]), "subject leakage between train folds and held-out fold"
    return folds


# OUTPUT


def default_task_key(args: DictConfig) -> str:
    try:
        key = HydraConfig.get().runtime.choices.get("task")
    except Exception:  # noqa: BLE001
        key = None
    key = key or str(args.task.get("name", "task"))
    return re.sub(r"[^A-Za-z0-9._-]+", "-", key).strip("-").lower()


def resolve_run_dir(cf: DictConfig, default_name: str) -> str:
    root = hydra.utils.to_absolute_path(cf.output_root)
    run_dir = pjoin(root, cf.run_name or default_name)

    if os.path.exists(run_dir):
        if cf.overwrite:
            if not os.path.isfile(pjoin(run_dir, MANIFEST_NAME)):
                raise RuntimeError(
                    f"Refusing to overwrite {run_dir}: it does not look like a cross-fitting run "
                    f"(no {MANIFEST_NAME}). Remove it manually or choose another run_name.",
                )
            print(f"overwrite=true -> removing previous run {run_dir}")
            shutil.rmtree(run_dir)
        else:
            i = 2
            while os.path.exists(f"{run_dir}_v{i}"):
                i += 1
            print(f"{run_dir} already exists (overwrite=false) -> using {run_dir}_v{i}")
            run_dir = f"{run_dir}_v{i}"

    os.makedirs(run_dir)
    return run_dir


def write_soft_lmdb(src_path: str, dst_path: str, payloads: dict[str, dict[str, dict]], meta: dict) -> dict:
    """Copies the source LMDB and adds soft-label fields to the records listed in `payloads[split][key]`.

    Records keep the original "sample" (unscaled, as in the source) and "label", so the result is a drop-in
    replacement for the source dataset path (same `__keys__`).
    """
    src_env = lmdb.open(src_path, readonly=True, lock=False, readahead=False, meminit=False, max_readers=1024)
    data_file = pjoin(src_path, "data.mdb")
    src_size = os.path.getsize(data_file) if os.path.isfile(data_file) else src_env.info()["map_size"]
    map_size = int(src_size * 1.5) + (1 << 30)

    os.makedirs(dst_path, exist_ok=False)
    dst_env = lmdb.open(dst_path, map_size=map_size)

    with src_env.begin(write=False) as stxn:
        src_keys = pickle.loads(stxn.get(b"__keys__"))

    counts = {}
    for split, split_keys in src_keys.items():
        split_payload = payloads.get(split, {})
        n_soft = 0
        txn = dst_env.begin(write=True)
        with src_env.begin(write=False) as stxn:
            for n, key in enumerate(tqdm(split_keys, desc=f"writing {split}", disable=not idr_torch.is_master)):
                value = stxn.get(key.encode())
                extra = split_payload.get(key)
                if extra is not None:
                    record = pickle.loads(value)
                    record.update(extra)
                    value = pickle.dumps(record)
                    n_soft += 1
                txn.put(key.encode(), value)
                if (n + 1) % 1000 == 0:
                    txn.commit()
                    txn = dst_env.begin(write=True)
        txn.commit()
        counts[split] = {"n_records": len(split_keys), "n_with_soft_label": n_soft}

    with dst_env.begin(write=True) as txn:
        txn.put(b"__keys__", pickle.dumps(src_keys))
        txn.put(b"__meta__", pickle.dumps(meta))
    dst_env.sync()
    dst_env.close()
    src_env.close()
    return counts


def make_payload(keys, logits, probs, folds, groups, source) -> dict[str, dict]:  # noqa: PLR0913
    return {
        key: {
            "soft_label": probs[i].astype(np.float32),
            "teacher_logits": logits[i].astype(np.float32),
            "teacher_fold": int(folds[i]),
            "soft_label_source": source,
            "group": str(groups[i]),
        }
        for i, key in enumerate(keys)
    }


def write_readme(path: str, manifest: dict):
    cf = manifest["cross_fitting"]
    temp = manifest.get("temperature")
    if temp:
        temp_str = f"T={temp['value']:.3f} ({'auto: fitted on OOF logits' if temp['auto'] else 'fixed'})"
    else:
        temp_str = "T=auto (fitted at the end of the run)" if cf["auto_temperature"] else f"T={cf['temperature']}"
    lines = [
        f"# Cross-fitting run `{manifest['run_name']}`",
        "",
        f"- status: **{manifest['status']}**",
        f"- started: {manifest['started_at']}"
        + (f", finished: {manifest['finished_at']}" if manifest.get("finished_at") else ""),
        f"- task: `{manifest['task_key']}` ({manifest['task_name']}), {manifest['n_classes']} classes",
        f"- training_mode: `{manifest['training_mode']}`, pretrained: `{manifest['pretrained_path']}`",
        (
            f"- folds: {cf['n_folds']} by `{cf['group_by']}` (stratify={cf['stratify']}, fold_seed={cf['fold_seed']}), "
            f"built only from split `{manifest['splits']['train']}` ({manifest['n_train_samples']} samples, "
            f"{manifest['n_train_groups']} groups)"
        ),
        (
            f"- teacher checkpoint: `{cf['teacher_checkpoint']}` by val `{cf['selection_metric']}` "
            f"(scope: `{cf['checkpoint_scope']}`); soft labels: softmax(logits / T), {temp_str}"
        ),
        f"- git: `{manifest['git_commit']}`",
        "",
        "Command:",
        "",
        "```bash",
        manifest["command"],
        "```",
        "",
        "## How it works",
        "",
        "The train split is divided into K folds. Teacher *i* is trained on all folds except *i* (val split is used",
        "for early stopping, as in `dt.py`) and then predicts fold *i*, which it has never seen. Concatenating the",
        "held-out predictions gives out-of-fold (OOF) soft labels for the whole train split. Val/test samples get the",
        "average prediction of all K teachers (ensemble).",
        "",
        "## Folds",
        "",
        (
            "| fold | train | held-out | best val | held-out acc | held-out bal_acc | held-out max_prob "
            "| test bal_acc | groups held out |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def num(x):
        return "-" if x is None else f"{x:.4f}"

    for f in manifest["folds"]:
        ho, te = f.get("holdout_metrics") or {}, f.get("test_metrics") or {}
        groups = f["holdout_groups"]
        groups_str = ", ".join(groups[:12]) + (f", ... (+{len(groups) - 12})" if len(groups) > 12 else "")
        cells = [
            str(f["fold"]),
            str(f["n_train"]),
            str(f["n_holdout"]),
            num(f.get("best_val_score")),
            num(ho.get("acc")),
            num(ho.get("balanced_acc")),
            num(ho.get("mean_max_prob")),
            num(te.get("balanced_acc")),
            groups_str,
        ]
        lines.append("| " + " | ".join(cells) + " |")

    res = manifest.get("results", {})
    if res:
        lines += [
            "",
            "## Soft-label quality",
            "",
            "| split | source | n | acc | bal_acc | kappa | nll | mean max prob | norm. entropy |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, m in res.items():
            lines.append(
                f"| {name} | {m['source']} | {m['n']} | {m['acc']:.4f} | {m['balanced_acc']:.4f} | "
                f"{m['cohen_kappa']:.4f} | {m['nll']:.4f} | {m['mean_max_prob']:.4f} | "
                f"{m['mean_entropy_normalized']:.4f} |",
            )

    out = manifest["outputs"]
    lines += ["", "## Files", ""]
    lines.append(
        "- `models/fold_<i>/teacher.pth` — " + ("saved" if cf["save_teachers"] else "not saved (save_teachers=false)"),
    )
    if out.get("dataset"):
        lines.append(f"- `{out['dataset']}` — LMDB copy of the dataset with soft labels")
    else:
        lines.append(f"- dataset — not saved ({out.get('dataset_skipped_reason', 'save_dataset=false')})")
    if out.get("soft_labels"):
        lines.append(
            f"- `{out['soft_labels']}/*.npz` — soft labels: ids (= LMDB keys), labels, logits, probs per split",
        )
    else:
        lines.append("- soft labels npz — not saved (save_soft_labels=false)")
    if out.get("plots"):
        lines.append(
            "- `plots/fold_<i>/{learning_curves,calibration}.png`, `history.csv` — per-teacher diagnostics; "
            "`plots/soft_labels_calibration.png` — final soft labels",
        )
    lines += [
        "- `manifest.json` — all of the above in machine-readable form, `config.yaml` — resolved config",
        "",
        "## Usage",
        "",
        "The source dataset is not modified by cross-fitting. Soft labels are stored separately and are joined",
        "with the source dataset by sample id (`ids` = LMDB key, row order = `__keys__[split]`).",
        "`train_oof.npz`: ids, groups, labels, logits, probs = softmax(logits / T), fold (OOF teacher),",
        "temperature. `val_ensemble.npz` / `test_ensemble.npz`: ids, labels, logits (mean over teachers), probs",
        "(mean of the teachers' probs), teacher_logits [K, N, C], temperature.",
        "",
        "```python",
        "import numpy as np",
        "z = np.load('data/soft_labels/train_oof.npz')",
        "soft = dict(zip(z['ids'].tolist(), z['probs']))  # LMDB key -> soft label",
        "",
        "import torch",
        "from models.classifier import ReveClassifier",
        "# build the model exactly as in dt.py, then:",
        "model.load_state_dict(torch.load('models/fold_0/teacher.pth', map_location='cpu'))",
        "```",
        "",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines))


### MAIN


@hydra.main(version_base=None, config_name="config_dt_cross_fitting", config_path="configs")
def main(args: DictConfig):  # noqa: C901, PLR0912, PLR0915
    if idr_torch.world_size > 1:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            world_size=idr_torch.world_size,
            rank=idr_torch.rank,
        )
    device = f"cuda:{idr_torch.local_rank}"
    torch.cuda.set_device(device)

    cf = args.cross_fitting
    if cf.teacher_checkpoint not in ("best", "last"):
        raise ValueError(f"cross_fitting.teacher_checkpoint must be 'best' or 'last', got {cf.teacher_checkpoint!r}")
    if cf.temperature <= 0:
        raise ValueError("cross_fitting.temperature must be > 0")
    if cf.checkpoint_scope not in ("last_stage", "all_stages"):
        raise ValueError(
            f"cross_fitting.checkpoint_scope must be 'last_stage' or 'all_stages', got {cf.checkpoint_scope!r}",
        )
    if cf.auto_temperature:
        print(
            "Auto temperature: ON  -> T will be fitted on the out-of-fold logits (min NLL vs true train labels) "
            "and used for all soft labels. Disable with cross_fitting.auto_temperature=false",
        )
    else:
        print(f"Auto temperature: OFF -> fixed T={cf.temperature} (cross_fitting.temperature)")
    if cf.save_plots:
        print(
            f"Plots: ON  -> <run_dir>/plots (per-epoch train subset: {cf.plots_train_samples} samples). "
            "Disable with cross_fitting.save_plots=false",
        )
    else:
        print("Plots: OFF")
    if not (cf.save_soft_labels or cf.save_dataset):
        print("WARNING: save_soft_labels=false and save_dataset=false -> soft labels will NOT be saved anywhere")

    training_mode = args.get("training_mode", "lp")
    modes = {"lp": ["lp"], "ft": ["ft"], "lp+ft": ["lp", "ft"]}.get(training_mode)
    if modes is None:
        raise ValueError(f"Unknown training_mode {training_mode}")

    task_key = default_task_key(args)
    k = cf.n_folds
    default_run_name = f"{task_key}_{training_mode.replace('+', '-')}_{k}fold_seed{args.seed}"

    # ---- run directory ----
    run_dir = resolve_run_dir(cf, default_run_name) if idr_torch.is_master else None
    run_dir = broadcast_object(run_dir)
    assert run_dir is not None
    run_name = os.path.basename(run_dir)
    models_dir, data_dir, plots_dir = pjoin(run_dir, "models"), pjoin(run_dir, "data"), pjoin(run_dir, "plots")
    dataset_name = cf.dataset_name or f"{task_key}_oof_soft_k{k}"

    if idr_torch.is_master:
        sys.stdout = _Tee(sys.stdout, pjoin(run_dir, "train.log"))  # type: ignore[assignment]
        with open(pjoin(run_dir, "config.yaml"), "w") as f:
            f.write(OmegaConf.to_yaml(args, resolve=True))

    print(f"Running cross-fitting with task: {args.task.name}")
    print(f"Run directory: {run_dir}")

    # ---- data ----
    splits = list(args.task.data_loader.get("splits", ["train", "val", "test"]))
    dataset_cfg = args.task.data_loader.dataset
    train_ds = hydra.utils.instantiate(dataset_cfg, mode=splits[0])
    val_ds = hydra.utils.instantiate(dataset_cfg, mode=splits[1])
    test_ds = hydra.utils.instantiate(dataset_cfg, mode=splits[2])
    print(f"Train: {len(train_ds):,} | Valid: {len(val_ds):,} | Test: {len(test_ds):,}")

    # ---- folds (computed on master, shared with other ranks) ----
    fold_info = None
    if idr_torch.is_master:
        sample_ids, id_source = get_sample_ids(train_ds)
        groups = get_groups(sample_ids, cf)
        labels = get_labels(train_ds)
        uniq, counts = np.unique(groups, return_counts=True)
        print(
            f"Grouping train samples by {cf.group_by} (ids from {id_source}): {len(uniq)} groups, "
            f"{counts.min()}-{counts.max()} samples per group. Examples: "
            + ", ".join(
                f"{sample_ids[i]!r}->{str(groups[i])!r}" for i in np.linspace(0, len(groups) - 1, 3, dtype=int)
            ),
        )
        if cf.group_by == "subject" and len(uniq) == len(groups):
            print(
                "WARNING: every sample is its own group, subjects could not be recovered from the sample ids. "
                "Set cross_fitting.group_regex or use cross_fitting.group_by=sample.",
            )
        folds = build_folds(labels, groups, cf)
        fold_info = {"folds": folds, "groups": groups, "labels": labels, "sample_ids": sample_ids}
    fold_info = broadcast_object(fold_info)
    assert fold_info is not None
    folds, groups, train_labels, sample_ids = (
        fold_info["folds"],
        fold_info["groups"],
        fold_info["labels"],
        fold_info["sample_ids"],
    )
    for i, (tr, ho) in enumerate(folds):
        print(
            f"fold {i}: train {len(tr)} samples / {len(np.unique(groups[tr]))} groups, "
            f"held-out {len(ho)} samples / {len(np.unique(groups[ho]))} groups",
        )

    # ---- model (built once; every teacher restarts from the same initial weights) ----
    seed_everything(args.seed + idr_torch.rank)
    og_model = build_model(args)
    og_model.to(args.trainer.device)
    init_state = cpu_state_dict(og_model)

    eval_bs = args.task.data_loader.batch_size or max(
        args.task.linear_probing.get("batch_size", 0) or 0,
        args.task.fine_tuning.get("batch_size", 0) or 0,
    )
    if not eval_bs:
        raise ValueError("Batch size is not defined (task.data_loader.batch_size or stage batch_size)")
    val_loader = make_loader(val_ds, None, eval_bs, shuffle=False, args=args)
    test_loader = make_loader(test_ds, None, eval_bs, shuffle=False, args=args)

    n_classes = int(args.task.classifier.n_classes)
    oof_logits = np.full((len(train_ds), n_classes), np.nan, dtype=np.float32)  # type: ignore[arg-type]
    oof_fold = np.full(len(train_ds), -1, dtype=np.int64)  # type: ignore[arg-type]
    val_logits_all = np.zeros((k, len(val_ds), n_classes), dtype=np.float32)  # type: ignore[arg-type]
    test_logits_all = np.zeros((k, len(test_ds), n_classes), dtype=np.float32)  # type: ignore[arg-type]
    val_labels = test_labels = None

    manifest = {
        "run_name": run_name,
        "run_dir": run_dir,
        "status": "running",
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "command": "python " + " ".join(sys.argv),
        "git_commit": git_commit(),
        "task_key": task_key,
        "task_name": str(args.task.name),
        "n_classes": n_classes,
        "training_mode": training_mode,
        "pretrained_path": str(args.pretrained_path),
        "seed": args.seed,
        "splits": {"train": splits[0], "val": splits[1], "test": splits[2]},
        "source_dataset": OmegaConf.to_container(dataset_cfg, resolve=True),
        "n_train_samples": len(train_ds),  # type: ignore[arg-type]
        "n_train_groups": len(np.unique(groups)),
        "cross_fitting": OmegaConf.to_container(cf, resolve=True),
        "folds": [],
        "results": {},
        "outputs": {"models": "models" if cf.save_teachers else None},
    }

    def save_manifest():
        if idr_torch.is_master:
            write_json(pjoin(run_dir, MANIFEST_NAME), manifest)
            write_readme(pjoin(run_dir, "README.md"), manifest)

    save_manifest()

    # ---- cross-fitting loop ----
    for fold, (train_idx, holdout_idx) in enumerate(folds):
        t0 = time.time()
        print(f"\n========== Fold {fold}/{k - 1}: train {len(train_idx)}, held-out {len(holdout_idx)} ==========")
        tracker = train_teacher(args, og_model, init_state, modes, train_ds, train_idx, val_loader, fold, k)

        fold_entry = {
            "fold": fold,
            "n_train": len(train_idx),
            "n_holdout": len(holdout_idx),
            "holdout_groups": sorted({str(g) for g in groups[holdout_idx]}),
            "checkpoint": tracker["checkpoint"],
            "best_stage": tracker["best_stage"],
            "best_epoch": tracker["best_epoch"],
            "best_val_score": tracker["best_score"] if tracker["best_epoch"] is not None else None,
        }

        if idr_torch.is_master:
            holdout_loader = make_loader(train_ds, holdout_idx, eval_bs, shuffle=False, args=args)
            ho_logits, ho_labels = predict(og_model, holdout_loader, args)
            if not np.array_equal(ho_labels, train_labels[holdout_idx]):
                raise RuntimeError("Held-out predictions are not aligned with the dataset labels")
            oof_logits[holdout_idx] = ho_logits
            oof_fold[holdout_idx] = fold

            val_logits_all[fold], val_labels = predict(og_model, val_loader, args)
            test_logits_all[fold], test_labels = predict(og_model, test_loader, args)

            fold_entry["holdout_metrics"] = compute_metrics(ho_logits, ho_labels)
            fold_entry["val_metrics"] = compute_metrics(val_logits_all[fold], val_labels)
            fold_entry["test_metrics"] = compute_metrics(test_logits_all[fold], test_labels)
            fold_entry["time_min"] = round((time.time() - t0) / 60, 2)
            print(f"[fold {fold}] held-out: {fmt_metrics(fold_entry['holdout_metrics'])}")
            print(f"[fold {fold}] val:      {fmt_metrics(fold_entry['val_metrics'])}")
            print(f"[fold {fold}] test:     {fmt_metrics(fold_entry['test_metrics'])}")

            if cf.save_plots:
                fold_plot_dir = pjoin(plots_dir, f"fold_{fold}")
                os.makedirs(fold_plot_dir, exist_ok=True)
                training_plots.save_history_csv(tracker["history"], pjoin(fold_plot_dir, "history.csv"))
                safe_plot(
                    training_plots.plot_learning_curves,
                    tracker["history"],
                    pjoin(fold_plot_dir, "learning_curves.png"),
                    f"{run_name} · fold {fold}: learning curves (train = {cf.plots_train_samples} train-fold samples)",
                    tracker["best_history_index"] if tracker["checkpoint"] == "best" else len(tracker["history"]) - 1,
                )
                safe_plot(
                    training_plots.plot_calibration,
                    {
                        "held-out (train)": {"probs": softmax(ho_logits), "labels": ho_labels},
                        "val": {"probs": softmax(val_logits_all[fold]), "labels": val_labels},
                        "test": {"probs": softmax(test_logits_all[fold]), "labels": test_labels},
                    },
                    pjoin(fold_plot_dir, "calibration.png"),
                    f"{run_name} · fold {fold}: teacher calibration (T=1)",
                )

            if cf.save_teachers:
                fold_dir = pjoin(models_dir, f"fold_{fold}")
                os.makedirs(fold_dir, exist_ok=True)
                torch.save(og_model.state_dict(), pjoin(fold_dir, "teacher.pth"))
                write_json(
                    pjoin(fold_dir, "teacher_info.json"),
                    {
                        **fold_entry,
                        "task_key": task_key,
                        "training_mode": training_mode,
                        "pretrained_path": str(args.pretrained_path),
                        "n_classes": n_classes,
                        "pooling": str(args.task.classifier.pooling),
                        "train_groups": sorted({str(g) for g in groups[train_idx]}),
                        "history": tracker["history"],
                    },
                )
                fold_entry["teacher_path"] = f"models/fold_{fold}/teacher.pth"
                print(f"[fold {fold}] teacher saved to {pjoin(fold_dir, 'teacher.pth')}")

        manifest["folds"].append(fold_entry)
        save_manifest()
        barrier()

    # ---- assemble soft labels ----
    if idr_torch.is_master:
        assert val_labels is not None and test_labels is not None
        if (oof_fold < 0).any():
            raise RuntimeError(f"{(oof_fold < 0).sum()} train samples got no out-of-fold prediction")

        nll_t1 = nll_at_temperature(oof_logits, train_labels, 1.0)
        if cf.auto_temperature:
            T = fit_temperature(oof_logits, train_labels)
            if not 0.06 < T < 140.0:
                print(
                    f"WARNING: fitted T={T:.3f} is at the search bound [0.05, 150]: the OOF predictions carry almost "
                    "no information (T -> inf) or are degenerate. Check the held-out metrics of the teachers.",
                )
            print(
                f"Auto temperature: fitted T={T:.3f} on OOF logits (OOF NLL {nll_t1:.4f} at T=1 -> "
                f"{nll_at_temperature(oof_logits, train_labels, T):.4f} at T={T:.3f})",
            )
        else:
            T = float(cf.temperature)
            print(f"Fixed temperature T={T} (OOF NLL at T=1: {nll_t1:.4f})")
        manifest["temperature"] = {
            "auto": bool(cf.auto_temperature),
            "value": T,
            "oof_nll_at_T1": nll_t1,
            "oof_nll_at_T": nll_at_temperature(oof_logits, train_labels, T),
        }
        oof_probs = softmax(oof_logits, T).astype(np.float32)
        # Ensemble = mean of the teachers' probabilities (and mean logits for re-softening).
        val_probs = np.mean([softmax(lg, T) for lg in val_logits_all], axis=0).astype(np.float32)
        test_probs = np.mean([softmax(lg, T) for lg in test_logits_all], axis=0).astype(np.float32)
        val_mean_logits, test_mean_logits = val_logits_all.mean(0), test_logits_all.mean(0)

        manifest["results"] = {
            "train_oof": {"source": "oof", **compute_metrics_from_probs(oof_probs, train_labels)},
            "val_ensemble": {"source": f"ensemble of {k}", **compute_metrics_from_probs(val_probs, val_labels)},
            "test_ensemble": {"source": f"ensemble of {k}", **compute_metrics_from_probs(test_probs, test_labels)},
        }
        for name, m in manifest["results"].items():
            print(f"[{name}] {fmt_metrics(m)}, entropy={m['mean_entropy_normalized']:.4f}")

        if cf.save_plots:
            safe_plot(
                training_plots.plot_calibration,
                {
                    "train OOF": {"probs": softmax(oof_logits), "probs_t": oof_probs, "labels": train_labels},
                    "val ensemble": {
                        "probs": np.mean([softmax(lg) for lg in val_logits_all], axis=0),
                        "probs_t": val_probs,
                        "labels": val_labels,
                    },
                    "test ensemble": {
                        "probs": np.mean([softmax(lg) for lg in test_logits_all], axis=0),
                        "probs_t": test_probs,
                        "labels": test_labels,
                    },
                },
                pjoin(plots_dir, "soft_labels_calibration.png"),
                f"{run_name}: soft labels calibration",
                T,
            )
            manifest["outputs"]["plots"] = "plots"
            print(f"Plots saved to {plots_dir}")

        val_ids, _ = get_sample_ids(val_ds)
        test_ids, _ = get_sample_ids(test_ds)

        if cf.save_soft_labels:
            pred_dir = pjoin(data_dir, "soft_labels")
            os.makedirs(pred_dir, exist_ok=True)
            np.savez_compressed(
                pjoin(pred_dir, "train_oof.npz"),
                ids=np.array(sample_ids),
                groups=groups.astype(str),
                labels=train_labels,
                logits=oof_logits,
                probs=oof_probs,
                fold=oof_fold,
                temperature=T,
            )
            for name, ids, lbl, all_lg, mean_lg, probs in (
                ("val_ensemble", val_ids, val_labels, val_logits_all, val_mean_logits, val_probs),
                ("test_ensemble", test_ids, test_labels, test_logits_all, test_mean_logits, test_probs),
            ):
                np.savez_compressed(
                    pjoin(pred_dir, f"{name}.npz"),
                    ids=np.array(ids),
                    labels=lbl,
                    logits=mean_lg,
                    probs=probs,
                    teacher_logits=all_lg,  # [K, N, C]
                    temperature=T,
                )
            manifest["outputs"]["soft_labels"] = "data/soft_labels"
            print(f"Soft labels saved to {pred_dir}")

        if cf.save_dataset:
            if isinstance(train_ds, LMDBDataset):
                payloads = {splits[0]: make_payload(train_ds.keys, oof_logits, oof_probs, oof_fold, groups, "oof")}
                if cf.soft_label_val_test:
                    for split, ds, lg, pr in (
                        (splits[1], val_ds, val_mean_logits, val_probs),
                        (splits[2], test_ds, test_mean_logits, test_probs),
                    ):
                        ids, _ = get_sample_ids(ds)
                        payloads[split] = make_payload(
                            ds.keys,  # type: ignore[attr-defined]
                            lg,
                            pr,
                            np.full(len(ids), -1),
                            get_groups(ids, cf),
                            "ensemble",
                        )
                dst = pjoin(data_dir, dataset_name)
                meta = {
                    "created_by": "dt_cross_fitting.py",
                    "run_name": run_name,
                    "source_path": train_ds.path,
                    "n_classes": n_classes,
                    "n_folds": k,
                    "group_by": str(cf.group_by),
                    "temperature": T,
                    "soft_label_val_test": bool(cf.soft_label_val_test),
                    "fields": [
                        "sample",
                        "label",
                        "soft_label",
                        "teacher_logits",
                        "teacher_fold",
                        "soft_label_source",
                        "group",
                    ],
                }
                print(f"Writing soft-label dataset to {dst}")
                counts = write_soft_lmdb(train_ds.path, dst, payloads, meta)
                manifest["outputs"]["dataset"] = f"data/{dataset_name}"
                manifest["outputs"]["dataset_records"] = counts
                print(f"Dataset saved: {counts}")
            else:
                reason = f"{type(train_ds).__name__} is not an LMDBDataset; use data/soft_labels/*.npz instead"
                manifest["outputs"]["dataset_skipped_reason"] = reason
                print(f"WARNING: dataset not saved: {reason}")
        else:
            manifest["outputs"]["dataset_skipped_reason"] = "save_dataset=false"

        manifest["status"] = "finished"
        manifest["finished_at"] = datetime.now().isoformat(timespec="seconds")
        save_manifest()
        print(f"Done. Everything is in {run_dir}")

    barrier()
    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
