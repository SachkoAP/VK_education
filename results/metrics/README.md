# Результаты оценки модели VLM-RU

В этой директории сохраняются результаты оценки обученной модели на бенчмарках:

- `GQA-ru_results.json` — полные результаты на GQA-ru testdev
- `GQA-ru_summary.json` — краткая сводка метрик GQA-ru
- `MMBench-ru_results.json` — полные результаты на MMBench-ru dev
- `MMBench-ru_summary.json` — краткая сводка метрик MMBench-ru

## Формат результатов

### GQA-ru
```json
{
  "dataset": "GQA-ru",
  "total": 500,
  "correct": 275,
  "accuracy": 0.55,
  "predictions": [...]
}
```

### MMBench-ru
```json
{
  "dataset": "MMBench-ru",
  "total": 500,
  "correct": 240,
  "accuracy": 0.48,
  "category_metrics": {
    "function_reasoning": {"accuracy": 0.52, "correct": 26, "total": 50},
    ...
  },
  "predictions": [...]
}
```
