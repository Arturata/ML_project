# Как воспроизвести эксперимент

[Обзор](../README.md) · [Результаты](analysis.md)

Все команды выполняются из корня репозитория. В Windows можно заменить `python` на `py -3.12` до активации окружения.

## Проверка результатов

Графики и примеры сохранены в [Pairwise_final.ipynb](../Pairwise_final.ipynb) и [ML_final.ipynb](../ML_final.ipynb). Их можно посмотреть прямо на GitHub.

Для проверки сохранённых прогнозов достаточно **Python 3.11 или новее**. Скачивать UltraFeedback, устанавливать библиотеки и подключать GPU не нужно.

```bash
git clone https://github.com/Arturata/ML_project.git
cd ML_project
python verify_snapshot.py
```

Скрипт сверяет контрольные суммы файлов, проверяет веса ансамбля и пересчитывает точность по сохранённым прогнозам. При успешной проверке вы увидите такое сообщение.

```text
Snapshot verified: 47,935 test pairs, model SHA-256, blend weights and test accuracy.
```

### Дополнительные сравнения

После установки зависимостей из `requirements.txt` запустите из корня проекта `python -m experiments.diagnostics`. Скрипт читает опубликованные прогнозы, проверяет разбиение и метки пар, считает сбалансированную точность и интервалы из [разбора результатов](analysis.md). Скачивать исходные тексты для этого не нужно.

## Повторное обучение

> Запускайте проверку **до обучения**. Ноутбуки и скрипты перезаписывают файлы в `results/`, и их контрольные суммы могут измениться. Для сравнения с опубликованными результатами сохраните копию этой папки.

Создайте виртуальное окружение в корне репозитория. Для экспериментов подойдёт Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
```

В Windows PowerShell для активации используйте `.\.venv\Scripts\Activate.ps1`.

### Прогноз балла на CPU

```bash
python -m pip install -r requirements.txt
jupyter lab ML_final.ipynb
```

Выполните ячейки сверху вниз. При первом запуске ноутбук скачает недостающие файлы UltraFeedback, ресурсы NLTK и данные токенизатора `cl100k_base`. В [ML_stage2.ipynb](../exploration/ML_stage2.ipynb) можно посмотреть анализ данных и проверку выбросов, в [ML_stage3.ipynb](../exploration/ML_stage3.ipynb) — подбор модели и параметров. Для итогового эксперимента запускать их отдельно не нужно.

### Сравнение пар на GPU

Для CatBoost и MLP в парном эксперименте нужна видеокарта NVIDIA с CUDA. LightGBM обучается на CPU. Установите [зависимости для сравнения моделей](../requirements-benchmark.txt) и отдельно [версию PyTorch с поддержкой CUDA](https://pytorch.org/get-started/locally/).

```bash
python -m pip install -r requirements-benchmark.txt
```

Парный ноутбук использует готовое разбиение из [responses.csv.gz](../results/responses.csv.gz) и два исходных файла `tmp/ultrafeedback/0.parquet` и `tmp/ultrafeedback/1.parquet`. Они нужны даже при наличии кэша признаков.

<details>
<summary>Как скачать оба файла UltraFeedback и проверить SHA-256</summary>

Выполните код в Python из корня проекта. Порядок частей важен, поскольку `answer_id` соответствует номеру ответа до удаления пустых строк.

```python
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile

from huggingface_hub import hf_hub_download

folder = Path("tmp/ultrafeedback")
folder.mkdir(parents=True, exist_ok=True)
checksums = [
    "1d3061d5ea00f64c4bec9e53ac899752e01a89ebffa271c461516f5bf95e81ff",
    "e3ee9e436b4c9bd5a8811d02ae3b5a6dff69605cb66719ac47fad61c65e562fe",
]
for i, expected in enumerate(checksums):
    source = hf_hub_download(
        "openbmb/UltraFeedback",
        f"default/train/{i:04d}.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
    )
    with open(source, "rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 не совпадает для части {i}")
    copyfile(source, folder / f"{i}.parquet")
```

</details>

После загрузки данных откройте ноутбук и выполните ячейки по порядку. Параметры моделей и результаты подбора уже есть в репозитории.

```bash
jupyter lab Pairwise_final.ipynb
```

<details>
<summary>Как повторить подбор моделей и дополнительные эксперименты</summary>

Выполните команды по порядку. Первый скрипт обучает базовые модели, второй сравнивает наборы признаков, третий подбирает состав и веса ансамбля.

```bash
python -m experiments.run_pairwise
python -m experiments.run_pairwise_ablation
python -m experiments.run_pairwise_benchmark
```

Если в [baseline_v1](../results/pairwise/baseline_v1/) уже есть `manifest.json`, скрипт сравнения использует сохранённый CatBoost. Результаты подбора записываются в [benchmark_v1](../results/pairwise/benchmark_v1/).

После основного сравнения можно независимо выполнить два дополнительных эксперимента.

```bash
python -m experiments.run_pairwise_stage2
python -m experiments.run_wizard_transfer
```

- [run_pairwise_stage2.py](../experiments/run_pairwise_stage2.py) проверяет другие наборы признаков и [влияние повторяющихся текстов](../results/pairwise/benchmark_v2/novel_text_metrics.csv).
- [run_wizard_transfer.py](../experiments/run_wizard_transfer.py) подбирает нейросеть, по очереди исключая из обучения три генератора, и [проверяет перенос на WizardLM-70B](../results/pairwise/wizard_transfer_v1/metrics.csv).

</details>
