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

Ran before the `dt.py` fixes in `db7cd39`: GradScaler was effectively off under fp16, head dropout was always 0.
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

## TODO

### 1. Full-data training on the fixed `dt.py`

The changes are cumulative, so the effect of each one is visible. Use 3 seeds per run; check train accuracy as
well (`src/eval_dt.py`) to see whether the train/test gap shrinks.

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

| run | test | val | train |
|---|---|---|---|
| a) fixed, ft20 | | | |
| b) + mixup | | | |
| c) + `pooling=last` | | | |
| d) + ft10 | | | |
| e) + wd 0.05 | | | |

### 2. Cross-fitting teachers

Use the best config from step 1, 5 folds, seeds 0–2 (`src/CROSS_FITTING.md`):

```bash
# add the overrides of the best run from step 1 after seed=$s
for s in 0 1 2; do
  uv run torchrun --standalone --nproc_per_node=1 src/dt_cross_fitting.py \
    task=physio +data_root="$PWD/data/downstream" \
    pretrained_path=hf:brain-bzh/reve-base training_mode=lp+ft seed=$s \
    2>&1 | tee logs/physio_cf5_seed$s.log || break
done
```

### 3. Student distillation on `train_oof`, compared with step 1 over ≥3 seeds
