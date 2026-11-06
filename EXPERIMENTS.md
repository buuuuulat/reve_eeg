# Лог экспериментов

## 05-11-2026 · Baseline: REVE-Base, PhysioNet-MI, lp+ft, 10 сидов

### Запуск

1. Данные

```bash
D=data/downstream/PhysioNet-MI
mkdir -p $D/raw
curl -L -C - -o $D/eegmmidb.zip https://www.physionet.org/content/eegmmidb/get-zip/1.0.0/
unzip -q $D/eegmmidb.zip -d $D/unzipped
mv "$(dirname "$(find $D/unzipped -type d -name S001 | head -1)")"/* $D/raw/
rm -rf $D/unzipped $D/eegmmidb.zip
```

2. Препроцессинг

```bash
uv run python preprocessing/preprocessing_physio.py \
  --root data/downstream/PhysioNet-MI/raw \
  --processed data/downstream/PhysioNet-MI/processed --type reve
```

3. Обучение

```bash
set -o pipefail
mkdir -p logs checkpoints
for s in $(seq 0 9); do
  uv run torchrun --nproc_per_node=1 src/dt.py --config-name config_dt.yaml \
    task=physio +data_root="$PWD/data/downstream" \
    task.fine_tuning.n_epochs=20 \
    pretrained_path=hf:brain-bzh/reve-base training_mode=lp+ft seed=$s \
    2>&1 | tee logs/physio_ft20_seed$s.log || break
  cp -r outputs/dt_train checkpoints/physio_ft20_seed$s
done
```

### Результаты (balanced accuracy)

| | test (best-val ckpt) | val (best) |
|---|---|---|
| mean ± std, 10 сидов | **0.621 ± 0.016** | 0.574 ± 0.008 |
| min / max | 0.579 (сид 1) / 0.635 (сид 6) | 0.557 / 0.585 |

- Статья, REVE-Base: 0.648 ± 0.014.
- Test стабильно выше val: в среднем на +0.047.

Отдельный эвал `model_best.pth` (сид 9, `src/eval_dt.py`):

| сплит | acc | bal_acc | κ | F1 |
|---|---|---|---|---|
| train | 0.994 | 0.994 | 0.992 | 0.994 |
| val | 0.577 | 0.577 | 0.436 | 0.577 |
| test | 0.633 | 0.633 | 0.511 | 0.635 |

Вывод: на train модель сильно переобучается (0.994), предсказания там почти one-hot и как soft labels для
дистилляции бесполезны. Отсюда cross-fitting (`src/dt_cross_fitting.py`, см. `src/CROSS_FITTING.md`).

Калибровка этого же чекпойнта (T подобрана по NLL на val):

| сплит | T | acc | mean max prob | max prob на ошибках | NLL | ECE |
|---|---|---|---|---|---|---|
| val | 1 | 0.577 | 0.948 | 0.923 | 5.13 | 0.371 |
| val | 13 | 0.577 | 0.561 | 0.484 | 1.04 | 0.025 |
| test | 1 | 0.633 | 0.954 | 0.922 | 4.26 | 0.321 |
| test | 13 | 0.633 | 0.574 | 0.476 | 0.95 | 0.060 |

Вывод: сеть сильно переуверена и на новых субъектах (71% предсказаний на val с max prob > 0.99), так что
без температуры даже OOF-метки будут почти one-hot. В cross-fitting T теперь подбирается автоматически.

**Важно:** baseline выше получен до исправлений в `dt.py` (GradScaler при fp16 был фактически выключен,
dropout головы всегда 0). С текущим кодом обучение идёт иначе, поэтому baseline нужно перезапустить.

---

## TODO

- [ ] Перезапустить baseline (10 сидов, те же команды) на исправленном `dt.py`: GradScaler при fp16 и dropout
  из task-конфига (physio: lp 0.1, ft 0.5). Сравнить с 0.621 ± 0.016, отдельно проверить разрыв со статьёй (0.648).
- [ ] Cross-fitting с теми же параметрами (lp+ft, `task.fine_tuning.n_epochs=20`), 5 фолдов, сиды 0–2:

```bash
for s in 0 1 2; do
  uv run torchrun --standalone --nproc_per_node=1 src/dt_cross_fitting.py \
    task=physio +data_root="$PWD/data/downstream" \
    task.fine_tuning.n_epochs=20 \
    pretrained_path=hf:brain-bzh/reve-base training_mode=lp+ft seed=$s \
    2>&1 | tee logs/physio_cf5_ft20_seed$s.log || break
done
```

- [ ] Сравнить с baseline:
  - test/val учителей (обучены на ~80% train) против baseline 0.621 / 0.574;
  - точность held-out фолдов (`train_oof`) против val/test, должна быть ~0.6, а не 0.99;
  - уверенность и энтропия OOF-меток (`mean_max_prob`, `norm. entropy`), NLL;
  - ансамбль K учителей на test против одиночной модели;
  - один сид против усреднения 3 сидов (accuracy и NLL для `train_oof`).
- [ ] Дистилляция студента на `train_oof` и сравнение с baseline по ≥3 сидам.

### Борьба с переобучением (каждый пункт ≥3 сида, сравнивать acc + NLL / mean max prob на val)

Только флаги:
- [ ] Mixup: `task.linear_probing.mixup=true task.fine_tuning.mixup=true` (в `physio.yaml` выключен).
- [ ] Маленькая голова: `task.classifier.pooling=last` / `last_avg` (сейчас `no`: голова на 526k параметров
  при ~6.4k train-трайлов).
- [ ] Короче или мягче FT: `task.fine_tuning.n_epochs` 5–10 (дефолт конфига 5, у нас 20), lr 5e-5,
  weight_decay 0.05.
- [ ] Только LP (`training_mode=lp`) как точка отсчёта.

Правки кода:
- [ ] LoRA на стадии ft: в `config_dt.yaml` есть `lora.enabled: True`, но `dt.py` её не применяет
  (`get_lora_model` вызывается только в `downstream_tasks/train_core.py`).
- [ ] EMA / SWA весов (`torch.optim.swa_utils.AveragedModel`).
- [ ] Аугментации ЭЭГ: сдвиг или кроп по времени, масштаб амплитуды, шум, channel dropout вместе с позициями.
- [ ] Layer-wise LR decay при FT.
- [ ] Drop path в бэкбоне (сейчас в энкодере нет ни dropout, ни stochastic depth).
- Label smoothing для учителей не использовать: учителя с ним хуже дистиллируют (Müller et al., 2019).
  Для baseline и студента можно.
