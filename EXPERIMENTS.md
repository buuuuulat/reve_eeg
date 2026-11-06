# Experiment log

Task: PhysioNet-MI (4 classes, 70/19/20 subjects train/val/test), REVE-Base (`hf:brain-bzh/reve-base`).
Metric: balanced accuracy, test reported at the best-val checkpoint.

## Setup

```bash
# data
D=data/downstream/PhysioNet-MI
mkdir -p $D/raw
curl -L -C - -o $D/eegmmidb.zip https://www.physionet.org/content/eegmmidb/get-zip/1.0.0/
unzip -q $D/eegmmidb.zip -d $D/unzipped
mv "$(dirname "$(find $D/unzipped -type d -name S001 | head -1)")"/* $D/raw/
rm -rf $D/unzipped $D/eegmmidb.zip

# preprocessing
uv run python preprocessing/preprocessing_physio.py \
  --root data/downstream/PhysioNet-MI/raw \
  --processed data/downstream/PhysioNet-MI/processed --type reve
```

## 2026-11-05 · Baseline (pre-fix `dt.py`), lp+ft, ft 20 epochs, 10 seeds

Ran before the `dt.py` fixes in `7bf7231`: GradScaler was effectively off under fp16, head dropout was always 0.
Not comparable with runs on the current code.

```bash
for s in $(seq 0 9); do
  uv run torchrun --nproc_per_node=1 src/dt.py --config-name config_dt.yaml \
    task=physio +data_root="$PWD/data/downstream" task.fine_tuning.n_epochs=20 \
    pretrained_path=hf:brain-bzh/reve-base training_mode=lp+ft seed=$s
done
```

| | test | val |
|---|---|---|
| mean ± std (10 seeds) | **0.621 ± 0.016** | 0.574 ± 0.008 |
| min / max | 0.579 / 0.635 | 0.557 / 0.585 |

Paper (REVE-Base): 0.648 ± 0.014.

Seed 9 checkpoint, all splits: train 0.994, val 0.577, test 0.633, so the model heavily overfits train.

Calibration of the same checkpoint (T fitted by NLL on val):

| split | T | acc | mean max prob | NLL | ECE |
|---|---|---|---|---|---|
| val | 1 | 0.577 | 0.948 | 5.13 | 0.371 |
| val | 13 | 0.577 | 0.561 | 1.04 | 0.025 |
| test | 1 | 0.633 | 0.954 | 4.26 | 0.321 |
| test | 13 | 0.633 | 0.574 | 0.95 | 0.060 |

The model is strongly overconfident on unseen subjects too (71% of val predictions have max prob > 0.99), so
soft labels need temperature scaling (`auto_temperature` in `dt_cross_fitting.py`).

## 2026-11-06 · Fixed `dt.py` + overfitting ablation, lp+ft, 3 seeds per run

Cumulative changes, so the effect of each one is visible.

```bash
set -o pipefail
mkdir -p logs

PLOTS=1  # 1: after each seed save diagnostics plots to outputs/<name>/seed<s>/plots, 0: off

run() {  # usage: run NAME [hydra overrides...]
  local name=$1; shift
  for s in 0 1 2; do
    uv run torchrun --standalone --nproc_per_node=1 src/dt.py --config-name config_dt.yaml \
      task=physio +data_root="$PWD/data/downstream" \
      pretrained_path=hf:brain-bzh/reve-base training_mode=lp+ft seed=$s \
      hydra.run.dir=outputs/$name/seed$s "$@" \
      2>&1 | tee logs/${name}_seed$s.log || return 1
    if [ "$PLOTS" = 1 ]; then
      uv run python src/training_plots.py outputs/$name/seed$s --log logs/${name}_seed$s.log \
        || echo "plots failed: $name seed $s"
    fi
  done
}

# a) baseline re-run on fixed code (GradScaler, head dropout lp 0.1 / ft 0.5)
run physio_fixed_ft20 task.fine_tuning.n_epochs=20

# b) + mixup
run physio_mixup_ft20 task.fine_tuning.n_epochs=20 \
  task.linear_probing.mixup=true task.fine_tuning.mixup=true

# c) + small head
run physio_mixup_last_ft20 task.fine_tuning.n_epochs=20 \
  task.linear_probing.mixup=true task.fine_tuning.mixup=true task.classifier.pooling=last

# d) + shorter fine-tuning
run physio_mixup_last_ft10 task.fine_tuning.n_epochs=10 \
  task.linear_probing.mixup=true task.fine_tuning.mixup=true task.classifier.pooling=last

# e) + stronger weight decay, only if d) still overfits (train >> val/test)
run physio_mixup_last_ft10_wd005 task.fine_tuning.n_epochs=10 \
  task.linear_probing.mixup=true task.fine_tuning.mixup=true task.classifier.pooling=last \
  task.fine_tuning.optimizer.weight_decay=0.05
```

- Small head: `pooling=last` (attention pooling with the pretrained `cls_query_token` → 512-d → linear,
  ~2k params) instead of `pooling=no` (flattened tokens, 131k-d → linear, 526k params on ~6.4k train trials).
- Shorter FT: 10 epochs instead of 20 (the `physio.yaml` default is 5).
- Plots (`src/training_plots.py`, no change to `dt.py`): `learning_curves.png` from the log (train loss, val
  balanced acc, test at best val, LR per epoch), `calibration.png` from `model_best.pth` on train/val/test
  (reliability diagram, confidence of correct vs wrong, T fitted on val), `summary.json` with the numbers.
  Overfitting shows as train acc ≈ 1 and conf ≈ 1 while val acc stays low and val overconfidence > 0.
  Re-plot any finished run: `uv run python src/training_plots.py outputs/<name>/seed0 --log logs/<name>_seed0.log`.

**Results (RTX 5090, `runs/other/big_train_results`).** Balanced accuracy mean ± std;
train acc, val confidence (mean max prob), val NLL and T (fitted on val) at T=1 from `model_best.pth`.

| run | test | val | train acc | val conf | val NLL | T |
|---|---|---|---|---|---|---|
| a) fixed, ft20 | 0.646 ± 0.013 | 0.592 ± 0.005 | 0.997 | 0.943 | 4.04 | 10.3 |
| b) + mixup | 0.605 ± 0.014 | 0.560 ± 0.013 | 1.000 | 0.651 | 1.15 | 1.6 |
| c) + `pooling=last` | 0.653 ± 0.015 | 0.604 ± 0.006 | 0.884 | 0.644 | 1.05 | 1.2 |
| **d) + ft10** | **0.650 ± 0.002** | 0.602 ± 0.006 | 0.895 | 0.674 | 1.06 | 1.3 |
| e) + wd 0.05 | 0.658 ± 0.000 | 0.600 ± 0.008 | 0.885 | 0.655 | 1.06 | 1.3 |

- The fixes alone (a) give +0.025 over the old baseline (0.621) and match the paper (0.648).
- Mixup with the huge head (b) is better calibrated but loses 0.04 accuracy; with `pooling=last` (c–e) it is
  the best: train acc 0.99 → 0.89, T 10 → 1.3 (almost calibrated), same or better test.
- c/d/e are equal within noise. FT 10 epochs is enough (checkpoints at FT epochs 4–8) and the most stable
  across seeds; weight decay 0.05 changes nothing significant.
- **Chosen config: d)** `task.fine_tuning.n_epochs=10 task.linear_probing.mixup=true
  task.fine_tuning.mixup=true task.classifier.pooling=last`.
- With `pooling=last` the LP stage barely learns (20 epochs, LP loss ≈ ln 4, val 0.33–0.35): about 1/3 of the
  training time is spent for nothing.

## TODO

### 1. Follow-ups to the ablation

- [ ] LP with `pooling=last`: try `training_mode=ft` (skip LP) and LP `task.linear_probing.optimizer.lr=5e-3`;
  keep d) if neither helps.
- [ ] Isolate the head: `pooling=last` without mixup (`run physio_last_ft10 task.fine_tuning.n_epochs=10
  task.classifier.pooling=last`).

### 2. Cross-fitting teachers (done)

Config d), 5 folds by subject, seeds 0–2 (`src/dt_cross_fitting.py`); then average the OOF probs over the seeds.
Teachers start from the pretrained REVE (`hf:brain-bzh/reve-base`), never from the `dt.py` checkpoints above:
those saw the whole train split, so their held-out predictions would leak.

```bash
for s in 0 1 2; do
  uv run torchrun --standalone --nproc_per_node=1 src/dt_cross_fitting.py \
    task=physio +data_root="$PWD/data/downstream" \
    pretrained_path=hf:brain-bzh/reve-base training_mode=lp+ft seed=$s \
    task.fine_tuning.n_epochs=10 task.linear_probing.mixup=true task.fine_tuning.mixup=true \
    task.classifier.pooling=last cross_fitting.run_name=physio_cf5_mixup_last_ft10_seed$s \
    2>&1 | tee logs/physio_cf5_mixup_last_ft10_seed$s.log || break
done
```

- At start the log must show `Grouping train samples by subject ... 70 groups` (70 train subjects), plus
  `Auto temperature: ON` and `Plots: ON`.
- Output: `runs/cross_fitting/physio_cf5_mixup_last_ft10_seed<s>/` with `README.md` (per-fold metrics, fitted T,
  soft-label quality), `models/fold_<i>/teacher.pth`, `plots/`, and `data/soft_labels/train_oof.npz`:
  `ids` (= LMDB keys), `labels`, `logits`, `probs` (= softmax(logits / T), T fitted on the OOF logits), `fold`.
  Join by key: `soft = dict(zip(z["ids"].tolist(), z["probs"]))`.

**Results (2026-11-06, done, `runs/cross-fitting/`).** ~21 min per seed (5 teachers) on RTX 5090.

| | seed 0 | seed 1 | seed 2 | avg of 3 seeds |
|---|---|---|---|---|
| teachers test bal_acc (5 folds) | 0.645 | 0.624 | 0.634 | 0.634 ± 0.022 (15 teachers) |
| fitted T | 1.04 | 1.02 | 0.92 | |
| `train_oof` acc / NLL | 0.652 / 0.913 | 0.630 / 0.949 | 0.644 / 0.914 | **0.671 / 0.861** |
| `train_oof` mean max prob | 0.649 | 0.626 | 0.642 | 0.606 |
| test ensemble bal_acc (teachers) | 0.662 | 0.676 | 0.666 | **0.677** (15 teachers) |

- Teachers trained on 80% of train are ~0.016 below config d) (0.650): acceptable, keep K=5.
- OOF labels are calibrated without help (T ≈ 1, confidence ≈ accuracy) and far from one-hot
  (normalized entropy ~0.66). Teacher checkpoints: train-subset acc 0.85 vs val 0.58.
- Seeds disagree a lot (argmax agreement 0.71), so averaging pays off: OOF acc 0.65 → 0.67, NLL 0.91 → 0.86.
  The average is slightly underconfident (conf 0.61 < acc 0.67): sharpening with T = 0.78 on its log-probs
  (fitted on train OOF) gives NLL 0.844.
- The 15-teacher ensemble reaches 0.677 on test vs 0.650 for a single full-data model: a target for the student.
- 2 of 70 subjects have OOF acc < 0.4 (one at chance level): their soft labels are close to noise.

### 3. Student distillation on `train_oof`, compared with config d) over ≥3 seeds
