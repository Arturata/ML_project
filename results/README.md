# Где искать результаты

[К обзору](../README.md) · [Методика и выводы](../docs/analysis.md)

## Прогноз балла

| Файл | Что в нём |
|---|---|
| [responses.csv.gz](responses.csv.gz) | Одна строка на ответ. Связывает обе задачи через `answer_id`, `prompt_id` и разбиение `split` |
| [validation.csv](validation.csv) | Сравнение моделей на валидации |
| [test_metrics.csv](test_metrics.csv) и [test_intervals.csv](test_intervals.csv) | Ошибки на тесте и интервалы |
| [errors_by_model.csv](errors_by_model.csv) и [errors_by_source.csv](errors_by_source.csv) | Ошибки по генераторам и источникам |
| [ranking_test.csv](ranking_test.csv) | Рейтинг по тестовым ответам |

## Сравнение ответов

Основные цифры README берутся из [benchmark_v1/test_metrics.csv](pairwise/benchmark_v1/test_metrics.csv). Для воспроизведения пары соедините `answer_id_a` и `answer_id_b` из [прогнозов](pairwise/benchmark_v1/test_predictions.csv.gz) с `answer_id` из таблицы ответов. В прогнозах `overall_score` равен разности баллов A и B. Вероятность выше 0,5 означает выбор A.

| Каталог или файл | Что проверяет |
|---|---|
| [metrics.csv](pairwise/metrics.csv) | Базовые модели и сравнение с регрессией |
| [ablation](pairwise/ablation/) | Как меняется точность при замене групп признаков |
| [baseline_v1](pairwise/baseline_v1/) | Сохранённый CatBoost с 848 деревьями для сравнения |
| [benchmark_v1](pairwise/benchmark_v1/) | Основной подбор, веса ансамбля и тестовые прогнозы |
| [reranking](pairwise/reranking/) | Графики итогового ноутбука, упрощённый CatBoost, рейтинги и правки текстов |
| [benchmark_v2](pairwise/benchmark_v2/) | Дополнительные модели и проверка повторов |
| [wizard_transfer_v1](pairwise/wizard_transfer_v1/) | Дополнительная проверка переноса между генераторами |

Кэш 84 признаков и средней оценки по аспектам хранится в [data](../data/). Имя файла зависит от кода признаков и содержимого двух частей UltraFeedback. При изменении входов скрипт строит новый кэш в `tmp/pairwise/`.
