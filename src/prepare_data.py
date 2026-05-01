"""
Скрипт подготовки данных для обучения VLM.
Объединяет инструкции GQA-ru с изображениями и подготавливает данные в формате,
подходящем для дообучения визуально-языковой модели.

Используются открытые датасеты VK:
- deepvk/GQA-ru (инструкции и изображения)
- deepvk/MMBench-ru (для оценки)
"""

import os
import json
import logging
from typing import Dict, List, Optional, Iterator
from dataclasses import dataclass, field

from datasets import load_dataset, Dataset, concatenate_datasets
from PIL import Image
import torch
from transformers import AutoProcessor, AutoTokenizer
from tqdm import tqdm
import yaml

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class DataConfig:
    """Конфигурация данных."""
    max_train_samples: Optional[int] = 5000
    max_eval_samples: Optional[int] = 500
    image_size: int = 336
    max_seq_length: int = 512
    gqa_instructions: str = "deepvk/GQA-ru"
    gqa_images: str = "deepvk/GQA-ru"
    mmbench: str = "deepvk/MMBench-ru"
    cache_dir: str = "./data/cache"


def load_config(config_path: str = "config/training_config.yaml") -> DataConfig:
    """Загрузка конфигурации из YAML файла."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    data_cfg = DataConfig()
    data_cfg.max_train_samples = config['data']['max_train_samples']
    data_cfg.max_eval_samples = config['data']['max_eval_samples']
    data_cfg.image_size = config['data']['image_size']
    data_cfg.max_seq_length = config['data']['max_seq_length']
    data_cfg.gqa_instructions = config['paths']['gqa_instructions']
    data_cfg.gqa_images = config['paths']['gqa_images']
    data_cfg.mmbench = config['paths']['mmbench']
    data_cfg.cache_dir = config['paths']['cache_dir']
    
    return data_cfg


def prepare_gqa_dataset(
    config: DataConfig,
    split: str = "train"
) -> Dataset:
    """
    Подготовка GQA-ru датасета: объединение инструкций с изображениями.
    
    Датасет состоит из двух частей:
    - train_balanced_instructions: вопросы и ответы на русском языке
    - train_balanced_images: соответствующие изображения
    
    Args:
        config: Конфигурация данных
        split: "train" или "testdev"
    
    Returns:
        Dataset с полями: image, question, answer, image_id
    """
    logger.info(f"Загрузка GQA-ru датасета (split={split})...")
    
    # Определяем конфигурации в зависимости от split
    if split == "train":
        instr_config = "train_balanced_instructions"
        img_config = "train_balanced_images"
    else:
        instr_config = "testdev_balanced_instructions"
        img_config = "testdev_balanced_images"
    
    # Загружаем инструкции (вопросы и ответы)
    logger.info(f"Загрузка инструкций: {instr_config}")
    instructions = load_dataset(
        config.gqa_instructions,
        instr_config,
        split="train",
        streaming=True,
        cache_dir=config.cache_dir
    )
    
    # Загружаем изображения
    logger.info(f"Загрузка изображений: {img_config}")
    images = load_dataset(
        config.gqa_images,
        img_config,
        split="train",
        streaming=True,
        cache_dir=config.cache_dir
    )
    
    # Создаём словарь изображений для быстрого доступа по imageId
    logger.info("Построение индекса изображений...")
    image_index = {}
    for i, img_example in enumerate(images):
        if config.max_train_samples and i >= config.max_train_samples:
            break
        image_index[img_example['id']] = img_example['image']
    
    logger.info(f"Загружено {len(image_index)} изображений")
    
    # Объединяем инструкции с изображениями
    logger.info("Объединение инструкций с изображениями...")
    combined_data = []
    count = 0
    for instr in instructions:
        if config.max_train_samples and count >= config.max_train_samples:
            break
        
        img_id = instr['imageId']
        if img_id in image_index:
            combined_data.append({
                'image': image_index[img_id],
                'question': instr['question'],
                'answer': instr['answer'],
                'full_answer': instr['fullAnswer'],
                'image_id': img_id,
                'id': instr['id']
            })
            count += 1
    
    logger.info(f"Подготовлено {len(combined_data)} примеров для {split}")
    
    # Создаём Dataset из списка
    dataset = Dataset.from_list(combined_data)
    return dataset


def prepare_mmbench_dataset(config: DataConfig) -> Dataset:
    """
    Подготовка MMBench-ru датасета для оценки.
    
    Args:
        config: Конфигурация данных
    
    Returns:
        Dataset с полями: image, question, options, answer, category
    """
    logger.info("Загрузка MMBench-ru датасета...")
    
    ds = load_dataset(
        config.mmbench,
        split="dev",
        streaming=True,
        cache_dir=config.cache_dir
    )
    
    processed = []
    count = 0
    for example in ds:
        if config.max_eval_samples and count >= config.max_eval_samples:
            break
        
        # MMBench содержит вопросы с вариантами ответов
        processed.append({
            'image': example.get('image'),
            'question': example.get('question', ''),
            'options': example.get('options', []),
            'answer': example.get('answer', ''),
            'category': example.get('category', ''),
            'index': example.get('index', count)
        })
        count += 1
    
    logger.info(f"Подготовлено {len(processed)} примеров MMBench-ru")
    return Dataset.from_list(processed)


def format_vlm_prompt(question: str) -> str:
    """
    Форматирование промпта для VLM модели в стиле LLaVA.
    
    Args:
        question: Вопрос на русском языке
    
    Returns:
        Отформатированный промпт
    """
    # Формат LLaVA: "USER: <image>\n{question}\nASSISTANT:"
    return f"USER: <image>\n{question}\nASSISTANT:"


def preprocess_dataset(
    dataset: Dataset,
    processor: AutoProcessor,
    config: DataConfig
) -> Dataset:
    """
    Предобработка датасета для обучения: токенизация и обработка изображений.
    
    Args:
        dataset: Исходный датасет
        processor: Процессор модели (токенизатор + image processor)
        config: Конфигурация
    
    Returns:
        Предобработанный датасет
    """
    def preprocess_function(examples):
        """Функция предобработки для map."""
        batch_prompts = []
        batch_images = []
        batch_labels = []
        
        for i in range(len(examples['question'])):
            # Форматируем промпт
            prompt = format_vlm_prompt(examples['question'][i])
            answer = examples['answer'][i]
            
            # Полный текст для обучения (промпт + ответ)
            full_text = prompt + answer
            
            batch_prompts.append(prompt)
            batch_images.append(examples['image'][i])
            batch_labels.append(full_text)
        
        # Токенизация и обработка изображений
        # Примечание: процессор LLaVA обрабатывает и текст, и изображения
        inputs = processor(
            text=batch_prompts,
            images=batch_images,
            padding="max_length",
            max_length=config.max_seq_length,
            truncation=True,
            return_tensors="pt"
        )
        
        # Создаём labels для обучения (предсказание ответа)
        labels = inputs['input_ids'].clone()
        
        return {
            'input_ids': inputs['input_ids'],
            'attention_mask': inputs['attention_mask'],
            'pixel_values': inputs.get('pixel_values'),
            'labels': labels
        }
    
    # Применяем предобработку
    processed_dataset = dataset.map(
        preprocess_function,
        batched=True,
        batch_size=8,
        remove_columns=dataset.column_names
    )
    
    return processed_dataset


def save_dataset_info(dataset: Dataset, name: str, output_dir: str = "./data"):
    """Сохранение информации о датасете."""
    os.makedirs(output_dir, exist_ok=True)
    
    info = {
        'name': name,
        'size': len(dataset),
        'columns': dataset.column_names,
        'features': str(dataset.features)
    }
    
    info_path = os.path.join(output_dir, f"{name}_info.json")
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Информация о датасете сохранена в {info_path}")


def main():
    """Основная функция подготовки данных."""
    logger.info("=" * 60)
    logger.info("ПОДГОТОВКА ДАННЫХ ДЛЯ ОБУЧЕНИЯ VLM")
    logger.info("=" * 60)
    
    # Загружаем конфигурацию
    config = load_config()
    os.makedirs(config.cache_dir, exist_ok=True)
    
    # 1. Подготовка GQA-ru train
    logger.info("\n[1/3] Подготовка GQA-ru (train)...")
    train_dataset = prepare_gqa_dataset(config, split="train")
    save_dataset_info(train_dataset, "gqa_train", config.cache_dir)
    
    # 2. Подготовка GQA-ru testdev
    logger.info("\n[2/3] Подготовка GQA-ru (testdev)...")
    test_dataset = prepare_gqa_dataset(config, split="testdev")
    save_dataset_info(test_dataset, "gqa_test", config.cache_dir)
    
    # 3. Подготовка MMBench-ru
    logger.info("\n[3/3] Подготовка MMBench-ru...")
    mmbench_dataset = prepare_mmbench_dataset(config)
    save_dataset_info(mmbench_dataset, "mmbench_dev", config.cache_dir)
    
    # Сохраняем датасеты
    logger.info("\nСохранение датасетов...")
    train_dataset.save_to_disk(os.path.join(config.cache_dir, "gqa_train"))
    test_dataset.save_to_disk(os.path.join(config.cache_dir, "gqa_test"))
    mmbench_dataset.save_to_disk(os.path.join(config.cache_dir, "mmbench_dev"))
    
    logger.info("\n" + "=" * 60)
    logger.info("ПОДГОТОВКА ДАННЫХ ЗАВЕРШЕНА")
    logger.info(f"Train: {len(train_dataset)} примеров")
    logger.info(f"Test: {len(test_dataset)} примеров")
    logger.info(f"MMBench: {len(mmbench_dataset)} примеров")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
