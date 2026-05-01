 VLM-RU: Vision-Language Model Fine-tuning on VK Open Datasets

 Описание проекта

Проект посвящён обучению визуально-языковой модели (Vision-Language Model, VLM) на основе открытых данных от VK. 
Модель обучается отвечать на вопросы по изображениям на русском языке, используя датасеты GQA-ru и MMBench-ru 
из коллекции [deepvk/vision-language-modeling](https://huggingface.co/collections/deepvk/vision-language-modeling-664dd7e4c257cc78e740f6bc).

 Цель проекта

Разработать и обучить визуально-языковую модель, способную отвечать на вопросы о содержимом изображений на русском языке, 
и достичь высокой метрики качества на бенчмарках GQA-ru и MMBench-ru.

 Задачи

1. Изучение открытых датасетов VK — анализ структуры GQA-ru и MMBench-ru, форматов данных и аннотаций.
2. Выбор базовой модели — использование предобученной VLM (LLaVA-based) в качестве основы для дообучения.
3. Подготовка данных — объединение инструкций GQA-ru с изображениями, предобработка для формата VLM.
4. Дообучение модели (Fine-tuning) — применение LoRA (Low-Rank Adaptation) для эффективного обучения на MPS (Apple Silicon).
5. Оценка качества — тестирование модели на валидационных выборках GQA-ru и MMBench-ru.
6. Анализ результатов — сравнение метрик с baseline, формулировка выводов.

 Ожидаемые результаты

- Обученная VLM-модель, способная отвечать на вопросы по изображениям на русском языке.
- Метрики accuracy на GQA-ru и MMBench-ru, демонстрирующие эффективность дообучения.
- Воспроизводимый пайплайн обучения с использованием открытых данных VK.
- Подробное описание решения, кода и экспериментов.

 Используемые данные VK

 GQA-ru (датасет вопросов-ответов по изображениям)
- Ссылка: https://huggingface.co/datasets/deepvk/GQA-ru
- Описание: Русскоязычная версия датасета GQA, содержащая вопросы и ответы по изображениям из Scene Graph.
- Структура:
  - `train_balanced_instructions` — ~72K пар "вопрос-ответ" на русском языке
  - `train_balanced_images` — соответствующие изображения
  - `testdev_balanced_instructions` — тестовые вопросы
  - `testdev_balanced_images` — тестовые изображения
- Формат: Вопросы на русском языке, ответы — короткие фразы или слова.

 MMBench-ru (бенчмарк для оценки VLM)
- Ссылка: https://huggingface.co/datasets/deepvk/MMBench-ru
- Описание: Русскоязычная версия MMBench — бенчмарка для оценки мультимодальных моделей.
- Структура: Вопросы с вариантами ответов (multiple-choice) по изображениям.
- Разделы: dev-выборка для валидации.

 Архитектура решения

```
vlm-vk-project/
├── README.md                  Описание проекта
├── PROJECT_DESCRIPTION.md     Детальное описание проекта
├── SOLUTION_DESCRIPTION.md    Описание решения
├── requirements.txt           Зависимости
├── src/
│   ├── prepare_data.py        Подготовка и объединение данных
│   ├── train_vlm.py           Скрипт дообучения модели
│   ├── evaluate.py            Скрипт оценки модели
│   └── inference.py           Инференс обученной модели
├── notebooks/
│   └── exploratory_analysis.ipynb   Анализ данных
├── config/
│   └── training_config.yaml   Конфигурация обучения
└── results/
    └── metrics/               Результаты метрик
```

 Технологический стек

- PyTorch — фреймворк глубокого обучения
- Transformers (Hugging Face) — работа с предобученными моделями
- PEFT (LoRA) — эффективное дообучение
- Datasets (Hugging Face) — работа с датасетами
- Apple MPS — ускорение на Apple Silicon
- Python 3.9+

 Быстрый старт

```bash
 Установка зависимостей
pip install -r requirements.txt

 Подготовка данных
python src/prepare_data.py

 Дообучение модели
python src/train_vlm.py

 Оценка модели
python src/evaluate.py

 Инференс
python src/inference.py --image path/to/image.jpg --question "Что изображено на фото?"
```
