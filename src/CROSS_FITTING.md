# Cross-fitting учителей REVE для дистилляции (`dt_cross_fitting.py`)

## Зачем

REVE сильно переобучается на train (точность ~99%), поэтому её предсказания на train почти one-hot. Как soft
targets для дистилляции они бесполезны. Скрипт решает это через cross-fitting (out-of-fold предсказания):

1. **Только train-сплит** делится на K фолдов, по умолчанию по субъектам: один субъект целиком попадает в
   один фолд.
2. Учитель *i* обучается на K−1 фолдах. Val-сплит используется для early stopping и выбора лучшего
   чекпойнта, ровно как в `dt.py`.
3. Сразу после обучения учитель предсказывает фолд *i*, которого он не видел. На нём точность
   реалистичная (~0.6), а распределение вероятностей осмысленное.
4. После K фолдов у каждого train-семпла есть soft label от учителя, который не видел ни этот семпл, ни
   этого субъекта.
5. Val/test получают среднее предсказание всех K учителей (ансамбль). Для обучения они не используются.

Сам датасет при этом не меняется: фолды — это только наборы индексов (`Subset`), данные лишь читаются.
Поэтому результатом прогона являются только **soft labels** (небольшие `.npz` с привязкой к ключам LMDB),
сохранённые учителя и README/manifest с описанием прогона. Полную копию датасета с метками внутри можно
включить отдельно (`save_dataset=true`), но для дистилляции она не нужна.

## Файлы

| файл | что это |
|---|---|
| `src/dt_cross_fitting.py` | скрипт |
| `src/configs/config_dt_cross_fitting.yaml` | конфиг: наследует `config_dt.yaml` и добавляет секцию `cross_fitting` |

## Подготовка (на GPU-машине)

```bash
git clone <repo> && cd reve_eeg
uv sync                      # или: pip install -e .
source .venv/bin/activate

# Если доступ к весам brain-bzh/reve-base на Hugging Face ограничен:
huggingface-cli login
```

Данные готовятся так же, как для `dt.py`. Пример для PhysioNet-MI:

```bash
python preprocessing/preprocessing_physio.py \
    --root /path/to/physionet/files \
    --processed /path/to/data/PhysioNet-MI/processed
```

Путь в task-конфиге собирается как `${data_root}/PhysioNet-MI/processed`, поэтому в запуск передаётся
`+data_root=/path/to/data`.

## Запуск

Скрипты запускаются из корня репозитория. CLI тот же, что у `dt.py` (Hydra), плюс параметры
`cross_fitting.*`.

```bash
# Базовый запуск: 5 фолдов по субъектам, linear probing
torchrun --nproc_per_node=1 src/dt_cross_fitting.py \
    task=physio \
    training_mode=lp \
    pretrained_path=hf:brain-bzh/reve-base \
    +data_root=/path/to/data
```

```bash
# lp+ft, 10 фолдов, своё имя прогона, фиксированная температура 2 вместо автоподбора
torchrun --nproc_per_node=1 src/dt_cross_fitting.py \
    task=physio training_mode=lp+ft \
    pretrained_path=hf:brain-bzh/reve-base +data_root=/path/to/data \
    cross_fitting.n_folds=10 \
    cross_fitting.auto_temperature=false cross_fitting.temperature=2.0 \
    cross_fitting.run_name=physio_teachers_lpft_k10
```

```bash
# Гиперпараметры переопределяются так же, как в dt.py
torchrun --nproc_per_node=1 src/dt_cross_fitting.py \
    task=physio training_mode=lp pretrained_path=hf:brain-bzh/reve-base +data_root=/path/to/data \
    task.linear_probing.n_epochs=30 task.linear_probing.optimizer.lr=5e-4 task.data_loader.batch_size=64
```

```bash
# Только soft labels, без весов учителей
... cross_fitting.save_teachers=false

# Только учителя, без soft labels
... cross_fitting.save_soft_labels=false

# Дополнительно сделать полную копию LMDB с метками внутри каждой записи
... cross_fitting.save_dataset=true

# Перезаписать предыдущий прогон с тем же именем
... cross_fitting.run_name=physio_teachers_lpft_k10 cross_fitting.overwrite=true
```

На арендованной машине лучше запускать в `tmux`/`screen` или через `nohup`:

```bash
nohup torchrun --nproc_per_node=1 src/dt_cross_fitting.py task=physio training_mode=lp \
    pretrained_path=hf:brain-bzh/reve-base +data_root=/path/to/data > cf.out 2>&1 &
```

Лог без прогресс-баров пишется и в саму папку прогона (`train.log`).

Перед долгим запуском стоит проверить, что всё работает, урезанным прогоном:

```bash
torchrun --nproc_per_node=1 src/dt_cross_fitting.py task=physio training_mode=lp \
    pretrained_path=hf:brain-bzh/reve-base +data_root=/path/to/data \
    task.linear_probing.n_epochs=1 cross_fitting.n_folds=2 cross_fitting.run_name=smoke
```

## Параметры `cross_fitting.*`

| параметр | по умолчанию | описание |
|---|---|---|
| `n_folds` | `5` | число фолдов, строятся только из train |
| `group_by` | `subject` | `subject`: субъект целиком в одном фолде (без утечки); `sample`: обычный KFold по семплам |
| `group_regex` | `null` | regex с одной группой захвата: как извлечь id субъекта из id семпла (ключ LMDB / имя файла). `null` = автоопределение |
| `stratify` | `true` | `StratifiedGroupKFold` / `StratifiedKFold` (баланс классов по фолдам) вместо `GroupKFold` / `KFold` |
| `fold_seed` | `${seed}` | seed разбиения на фолды |
| `selection_metric` | `balanced_acc` | метрика на val для early stopping и выбора лучшего чекпойнта |
| `teacher_checkpoint` | `best` | `best`: held-out предсказывают лучшие по val веса; `last`: финальные веса |
| `checkpoint_scope` | `last_stage` | `last_stage`: лучший чекпойнт ищется только в последней стадии, как в `dt.py` (при lp+ft это лучший в ft); `all_stages`: лучший за lp и ft |
| `auto_temperature` | `true` | подбирать T минимизацией NLL на OOF-логитах по истинным train-меткам (val/test не используются). Статус печатается при старте, подобранная T пишется в лог, README и `manifest.json` |
| `temperature` | `1.0` | фиксированная T, используется только при `auto_temperature=false`. `soft_label = softmax(logits / T)`; сырые логиты сохраняются всегда |
| `save_teachers` | `true` | сохранять веса учителей |
| `save_soft_labels` | `true` | сохранять soft labels в `data/soft_labels/*.npz` (основной результат) |
| `save_dataset` | `false` | дополнительно сохранять полную копию LMDB с soft labels в каждой записи (только для `LMDBDataset`) |
| `soft_label_val_test` | `true` | писать ли val/test soft labels (ансамбль) в копию LMDB; в `.npz` они есть всегда |
| `save_plots` | `true` | графики диагностики в `plots/`: по каждому фолду кривые обучения и калибровка, плюс калибровка итоговых soft labels |
| `plots_train_samples` | `1024` | на скольких семплах train-фолдов каждую эпоху считать метрики в eval-режиме (для кривых train против val); `0` = не считать |
| `output_root` | `runs/cross_fitting` | корневая папка прогонов (относительно места запуска) |
| `run_name` | `null` | имя прогона; `null` = `<task>_<training_mode>_<K>fold_seed<seed>`, например `physio_lp_5fold_seed42` |
| `dataset_name` | `null` | имя папки датасета; `null` = `<task>_oof_soft_k<K>` |
| `overwrite` | `false` | `false`: если папка уже есть, создаётся `<run_name>_v2`, `_v3`, …; `true`: старая папка удаляется (только если в ней есть `manifest.json`, чужие папки скрипт не трогает) |

### Как определяются субъекты

Сначала проверяются известные шаблоны: PhysioNet-MI `S001R04-12` → `S001`, Mumtaz `H S1 EC_3` → `H S1`.
Если ни один не подошёл, у id отрезается расширение и хвостовые индексы `-12`/`_3`. Для ISRUC субъект
берётся из имени папки.

**После старта проверьте в логе строку**:

```
Grouping train samples by subject (ids from lmdb_key): 70 groups, ... Examples: 'S001R04-0'->'S001', ...
```

Число групп должно совпадать с числом субъектов в train (для PhysioNet-MI это 70). Если в логе стоит
`WARNING: every sample is its own group` или групп явно не столько, задайте regex вручную:

```bash
"cross_fitting.group_regex='^(S\d{3})'"
```

Внешние двойные кавычки нужны для shell, внутренние одинарные для Hydra. Без них Hydra не разберёт
скобки (`LexerNoViableAltException`).

У TUAB в данных нет информации о субъектах, там используйте `cross_fitting.group_by=sample`.

## Что сохраняется

```
runs/cross_fitting/physio_lp_5fold_seed42/
├── README.md                    описание прогона: команда, git commit, таблица фолдов
│                                (какие субъекты в held-out), метрики, качество soft labels
├── manifest.json                всё то же в машиночитаемом виде (обновляется после каждого фолда)
├── config.yaml                  полностью разрешённый конфиг
├── train.log                    лог
├── plots/                       при save_plots=true
│   ├── fold_<i>/
│   │   ├── learning_curves.png  loss / NLL, balanced acc, уверенность и переуверенность train и val, LR по эпохам
│   │   ├── calibration.png      held-out / val / test: reliability diagram и уверенность верных и ошибок
│   │   └── history.csv          все метрики по эпохам
│   └── soft_labels_calibration.png  итоговые метки: OOF и ансамбли val/test при T=1 и подобранной T
├── models/
│   └── fold_<i>/
│       ├── teacher.pth          state_dict ReveClassifier (тот же формат, что model_best.pth в dt.py)
│       └── teacher_info.json    субъекты train/held-out, метрики, история эпох
└── data/
    ├── soft_labels/
    │   ├── train_oof.npz        ids, groups, labels, logits, probs, fold, temperature
    │   ├── val_ensemble.npz     ids, labels, logits (среднее), probs, teacher_logits [K, N, C], temperature
    │   └── test_ensemble.npz    то же для test
    └── physio_oof_soft_k5/      только при save_dataset=true: копия LMDB с soft labels
```

### Soft labels (`data/soft_labels/*.npz`)

| поле | форма | описание |
|---|---|---|
| `ids` | `[N]` | id семпла, для `LMDBDataset` это ключ LMDB; порядок строк = `__keys__[split]` исходного датасета |
| `labels` | `[N]` | жёсткая метка (совпадает с датасетом, скрипт это проверяет) |
| `logits` | `[N, C]` | train: логиты OOF-учителя; val/test: средние логиты K учителей |
| `probs` | `[N, C]` | train: `softmax(logits / T)`; val/test: среднее `softmax(logits_k / T)` по учителям |
| `fold` | `[N]` | только train: номер учителя, который предсказал семпл |
| `groups` | `[N]` | только train: id субъекта |
| `teacher_logits` | `[K, N, C]` | только val/test: логиты каждого учителя отдельно |
| `temperature` | скаляр | T, с которой посчитаны `probs` |

Сопоставлять метки с данными надёжнее по ключу, а не по порядку строк:

```python
import numpy as np

z = np.load("runs/cross_fitting/physio_lp_5fold_seed42/data/soft_labels/train_oof.npz")
soft = dict(zip(z["ids"].tolist(), z["probs"]))      # ключ LMDB -> soft label [C]

# внутри своего Dataset поверх исходного LMDBDataset:
# key = self.keys[index]; soft_label = soft[key]
```

Другая температура без переобучения:

```python
T = 2.0
logits = z["logits"] / T
probs = np.exp(logits - logits.max(1, keepdims=True)); probs /= probs.sum(1, keepdims=True)
```

### Копия LMDB (опционально, `save_dataset=true`)

Нужна, только если удобнее одна папка, где всё лежит вместе. Занимает столько же места, сколько исходный
датасет. `__keys__` совпадает с исходным датасетом, а `sample` (сырой, без деления на `scale_factor`) и `label`
скопированы без изменений. Поэтому датасет подключается вместо исходного существующим `LMDBDataset`
(`task.data_loader.dataset.path=.../data/physio_oof_soft_k5`). Добавленные поля:

| поле | тип | описание |
|---|---|---|
| `soft_label` | `float32 [C]` | `softmax(teacher_logits / T)` |
| `teacher_logits` | `float32 [C]` | логиты OOF-учителя (для train) или средние логиты K учителей (для val/test) |
| `teacher_fold` | `int` | номер учителя, который предсказал семпл; `-1` = ансамбль |
| `soft_label_source` | `str` | `oof` (train) или `ensemble` (val/test) |
| `group` | `str` | id субъекта |

Метаданные (температура, число фолдов, источник) лежат под ключом `__meta__`.

```python
import lmdb, pickle

env = lmdb.open("runs/cross_fitting/physio_lp_5fold_seed42/data/physio_oof_soft_k5", readonly=True, lock=False)
with env.begin() as txn:
    keys = pickle.loads(txn.get(b"__keys__"))           # {"train": [...], "val": [...], "test": [...]}
    meta = pickle.loads(txn.get(b"__meta__"))
    rec = pickle.loads(txn.get(keys["train"][0].encode()))
    print(rec["label"], rec["soft_label"], rec["teacher_fold"], rec["group"])
```

### Загрузка учителя

Модель собирается так же, как в `dt.py` (тот же `task`, `encoder`, `pretrained_path`), после чего
загружаются веса:

```python
model.load_state_dict(torch.load("runs/cross_fitting/physio_lp_5fold_seed42/models/fold_0/teacher.pth",
                                 map_location="cpu"))
```

## Как читать результаты

В `README.md` прогона есть таблица «Soft-label quality»:

- **`train_oof`**: точность OOF-предсказаний должна быть близка к val/test (~0.6), а не к 0.99. Это и есть
  нормальные soft targets.
- **`mean max prob`**: средняя уверенность. Значение около 1.0 означает почти one-hot, около `1/C` —
  что учитель почти ничего не знает. С `auto_temperature` она должна быть близка к accuracy.
- **Подобранная T** (README, `manifest.json` → `temperature`): для baseline-чекпойнта REVE на val получилось
  T ≈ 13, то есть сеть сильно переуверена. Если T упёрлась в границу поиска (0.05 или 150), скрипт пишет
  WARNING: значит, OOF-предсказания почти не несут информации.
- **`norm. entropy`**: энтропия, нормированная на `log(C)`, от 0 (one-hot) до 1 (равномерное распределение).
- **held-out по фолдам**: сильный разброс между фолдами говорит о том, что фолды неоднородны по субъектам.

### Графики

Модуль `src/training_plots.py` отдельный: `dt_cross_fitting.py` вызывает его при `save_plots=true`. Ошибка
построения графика печатается как WARNING и не прерывает обучение. Переобучение выглядит так: train-кривые
balanced acc и уверенности уходят к 1, val остаётся на месте, а переуверенность val (mean max prob − accuracy)
растёт. Тот же модуль работает и как CLI для обычных прогонов `dt.py`, без правок `dt.py`:

```bash
uv run python src/training_plots.py outputs/<run>/seed0 --log logs/<run>_seed0.log
```

Для `dt.py` кривые строятся только по тому, что он печатает: train loss, val balanced acc, test при лучшем
val, LR. Уверенность и калибровка считаются один раз, по итоговому `model_best.pth` на train/val/test.

## Отличия от `dt.py` и ограничения

- **Обучение учителей совпадает с `dt.py`**: тот же `train_one_epoch`, GradScaler при fp16, dropout головы
  по стадиям, выбор лучшего чекпойнта в последней стадии (`checkpoint_scope=last_stage`).
- **Лучшие веса хранятся в памяти**, а не пишутся в `model_best.pth` в CWD. Hydra не меняет рабочую
  директорию (`hydra.job.chdir=false`), поэтому относительные пути (`.cache`, `output_root`) считаются от
  места запуска.
- **Каждый учитель стартует с одинаковых предобученных весов**; seed зависит от номера фолда.
- **Несколько GPU не ускоряют обучение.** DDP работает так же, как в `dt.py`, то есть без
  `DistributedSampler`. Запускайте `--nproc_per_node=1`.
- **Resume не поддерживается.** Если прогон упал, уже обученные учители останутся в
  `models/fold_<i>/`, а в `manifest.json` будет `status: running`. Перезапуск создаст новую папку
  (`_v2`), либо можно запустить с `overwrite=true`.
- **Копия LMDB (`save_dataset=true`) возможна только для задач на `LMDBDataset`** (physio, bciciv2a,
  faced, mumtaz, speech, stress). Soft labels в `.npz` сохраняются для любых датасетов: для не-LMDB в
  `ids` лежат имена файлов или индексы.
- **Место на диске:** soft labels занимают единицы МБ. Основной объём — по одному `teacher.pth` на фолд
  (для reve-base это сотни МБ на учителя) и, если включена, копия датасета (столько же, сколько исходный
  LMDB).
