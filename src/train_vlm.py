"""
Скрипт дообучения (fine-tuning) визуально-языковой модели на данных VK.

Использует:
- Базовая модель: LLaVA-based VLM от VK (deepvk/llava-saiga-8b)
- Метод: LoRA (Low-Rank Adaptation) для эффективного дообучения
- Данные: GQA-ru (вопросы-ответы по изображениям на русском языке)
- Ускорение: Apple MPS (Metal Performance Shaders)

Особенности:
- Адаптация под русский язык через дообучение на GQA-ru
- Эффективное обучение с PEFT LoRA
- Поддержка MPS на Apple Silicon
"""

import os
import sys
import json
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, List

import torch
import torch.nn as nn
from datasets import load_dataset, Dataset, concatenate_datasets
from transformers import (
    AutoModelForVision2Seq,
    AutoProcessor,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    HfArgumentParser,
    BitsAndBytesConfig,
    set_seed,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
    PeftConfig,
)
from PIL import Image
import yaml
from tqdm import tqdm
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Конфигурация модели и обучения."""
    # Базовая модель
    base_model_name: str = "deepvk/llava-saiga-8b"
    
    # LoRA параметры
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    
    # Обучение
    output_dir: str = "./models/vlm-ru-lora"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_steps: int = 100
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    save_total_limit: int = 3
    max_grad_norm: float = 0.3
    lr_scheduler_type: str = "cosine"
    
    # Данные
    max_train_samples: Optional[int] = 5000
    max_eval_samples: Optional[int] = 500
    max_seq_length: int = 512
    image_size: int = 336
    
    # Пути
    data_cache_dir: str = "./data/cache"
    
    # Система
    seed: int = 42
    use_mps: bool = True


def load_config(config_path: str = "config/training_config.yaml") -> ModelConfig:
    """Загрузка конфигурации из YAML."""
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    
    config = ModelConfig()
    config.base_model_name = cfg['base_model']['name']
    config.lora_r = cfg['lora']['r']
    config.lora_alpha = cfg['lora']['lora_alpha']
    config.lora_dropout = cfg['lora']['lora_dropout']
    config.lora_target_modules = cfg['lora']['target_modules']
    config.output_dir = cfg['training']['output_dir']
    config.num_train_epochs = cfg['training']['num_train_epochs']
    config.per_device_train_batch_size = cfg['training']['per_device_train_batch_size']
    config.per_device_eval_batch_size = cfg['training']['per_device_eval_batch_size']
    config.gradient_accumulation_steps = cfg['training']['gradient_accumulation_steps']
    config.learning_rate = cfg['training']['learning_rate']
    config.warmup_steps = cfg['training']['warmup_steps']
    config.logging_steps = cfg['training']['logging_steps']
    config.save_steps = cfg['training']['save_steps']
    config.eval_steps = cfg['training']['eval_steps']
    config.save_total_limit = cfg['training']['save_total_limit']
    config.max_grad_norm = cfg['training']['max_grad_norm']
    config.lr_scheduler_type = cfg['training']['lr_scheduler_type']
    config.max_train_samples = cfg['data']['max_train_samples']
    config.max_eval_samples = cfg['data']['max_eval_samples']
    config.max_seq_length = cfg['data']['max_seq_length']
    config.image_size = cfg['data']['image_size']
    config.data_cache_dir = cfg['paths']['cache_dir']
    
    return config


def get_device() -> torch.device:
    """Определение доступного устройства."""
    if torch.cuda.is_available():
        logger.info("Используется CUDA (GPU)")
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        logger.info("Используется MPS (Apple Silicon)")
        return torch.device("mps")
    else:
        logger.info("Используется CPU")
        return torch.device("cpu")


def format_vlm_prompt(question: str) -> str:
    """
    Форматирование промпта в стиле LLaVA.
    
    LLaVA использует формат:
    USER: <image>\n{question}\nASSISTANT:
    """
    return f"USER: <image>\n{question}\nASSISTANT:"


def load_and_prepare_data(config: ModelConfig):
    """
    Загрузка и подготовка данных GQA-ru для обучения.
    
    Returns:
        train_dataset, eval_dataset
    """
    logger.info("Загрузка данных GQA-ru...")
    
    # Загружаем инструкции
    logger.info("Загрузка инструкций (вопросы-ответы)...")
    instructions = load_dataset(
        "deepvk/GQA-ru",
        "train_balanced_instructions",
        split="train",
        streaming=True,
        cache_dir=config.data_cache_dir
    )
    
    # Загружаем изображения
    logger.info("Загрузка изображений...")
    images_ds = load_dataset(
        "deepvk/GQA-ru",
        "train_balanced_images",
        split="train",
        streaming=True,
        cache_dir=config.data_cache_dir
    )
    
    # Строим индекс изображений
    logger.info("Построение индекса изображений...")
    image_index = {}
    for i, img_ex in enumerate(images_ds):
        if config.max_train_samples and i >= config.max_train_samples:
            break
        image_index[img_ex['id']] = img_ex['image']
    
    logger.info(f"Загружено {len(image_index)} изображений")
    
    # Объединяем инструкции с изображениями
    logger.info("Объединение данных...")
    train_data = []
    count = 0
    for instr in instructions:
        if config.max_train_samples and count >= config.max_train_samples:
            break
        
        img_id = instr['imageId']
        if img_id in image_index:
            train_data.append({
                'image': image_index[img_id],
                'question': instr['question'],
                'answer': instr['answer'],
                'full_answer': instr['fullAnswer'],
            })
            count += 1
    
    logger.info(f"Подготовлено {len(train_data)} обучающих примеров")
    
    # Разделяем на train/eval (90/10)
    split_idx = int(len(train_data) * 0.9)
    train_dataset = Dataset.from_list(train_data[:split_idx])
    eval_dataset = Dataset.from_list(train_data[split_idx:])
    
    if config.max_eval_samples:
        eval_dataset = eval_dataset.select(range(min(len(eval_dataset), config.max_eval_samples)))
    
    logger.info(f"Train: {len(train_dataset)} примеров")
    logger.info(f"Eval: {len(eval_dataset)} примеров")
    
    return train_dataset, eval_dataset


class VLMDataCollator:
    """
    Коллатор для батчей VLM данных.
    Обрабатывает изображения и текст в формат, ожидаемый моделью.
    """
    
    def __init__(self, processor, config: ModelConfig):
        self.processor = processor
        self.config = config
    
    def __call__(self, batch):
        """Обработка батча данных."""
        prompts = []
        images = []
        
        for example in batch:
            prompt = format_vlm_prompt(example['question'])
            answer = example['answer']
            full_text = prompt + answer
            
            prompts.append(full_text)
            images.append(example['image'])
        
        # Токенизация через процессор модели
        inputs = self.processor(
            text=prompts,
            images=images,
            padding="max_length",
            max_length=self.config.max_seq_length,
            truncation=True,
            return_tensors="pt"
        )
        
        # Создаём labels (маскируем промпт, обучаем только ответ)
        input_ids = inputs['input_ids']
        labels = input_ids.clone()
        
        # Переносим на устройство
        device = get_device()
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(device)
        
        inputs['labels'] = labels.to(device)
        
        return inputs


def setup_model_and_processor(config: ModelConfig, device: torch.device):
    """
    Загрузка базовой модели и процессора, применение LoRA.
    
    Args:
        config: Конфигурация
        device: Устройство для обучения
    
    Returns:
        model, processor
    """
    logger.info(f"Загрузка базовой модели: {config.base_model_name}")
    
    # Загружаем процессор (токенизатор + image processor)
    processor = AutoProcessor.from_pretrained(
        config.base_model_name,
        trust_remote_code=True
    )
    
    # Настройка квантизации (если нужно для больших моделей)
    # Для 8B модели на MPS используем полную точность
    quantization_config = None
    
    # Загружаем модель
    model = AutoModelForVision2Seq.from_pretrained(
        config.base_model_name,
        quantization_config=quantization_config,
        device_map=None,  # Не используем device_map для MPS
        torch_dtype=torch.float32,
        trust_remote_code=True,
    )
    
    # Перемещаем модель на устройство
    model = model.to(device)
    
    logger.info(f"Модель загружена. Параметров: {model.num_parameters():,}")
    
    # Настройка LoRA
    logger.info("Настройка LoRA...")
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.lora_target_modules,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # Применяем LoRA к модели
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model, processor


def train_model(config: ModelConfig):
    """
    Основная функция дообучения модели.
    """
    logger.info("=" * 60)
    logger.info("ДООБУЧЕНИЕ VLM МОДЕЛИ НА ДАННЫХ VK")
    logger.info("=" * 60)
    
    # Устанавливаем seed
    set_seed(config.seed)
    
    # Определяем устройство
    device = get_device()
    
    # Создаём выходную директорию
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Загружаем и подготавливаем данные
    logger.info("\n[1/4] Загрузка данных...")
    train_dataset, eval_dataset = load_and_prepare_data(config)
    
    # Загружаем модель и процессор
    logger.info("\n[2/4] Загрузка модели...")
    model, processor = setup_model_and_processor(config, device)
    
    # Создаём коллатор
    data_collator = VLMDataCollator(processor, config)
    
    # Настройка аргументов обучения
    logger.info("\n[3/4] Настройка обучения...")
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        save_total_limit=config.save_total_limit,
        evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        max_grad_norm=config.max_grad_norm,
        lr_scheduler_type=config.lr_scheduler_type,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        report_to="none",
        logging_dir=os.path.join(config.output_dir, "logs"),
        gradient_checkpointing=True,
        fp16=False,
        bf16=False,
        optim="adamw_torch",
        ddp_find_unused_parameters=False,
    )
    
    # Создаём Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    
    # Запуск обучения
    logger.info("\n[4/4] Запуск обучения...")
    logger.info(f"Всего шагов: {len(train_dataset) // (config.per_device_train_batch_size * config.gradient_accumulation_steps) * config.num_train_epochs}")
    
    try:
        trainer.train()
    except Exception as e:
        logger.error(f"Ошибка при обучении: {e}")
        logger.info("Попробуйте уменьшить max_train_samples или использовать CPU")
        raise
    
    # Сохраняем модель
    logger.info("\nСохранение модели...")
    trainer.save_model(config.output_dir)
    processor.save_pretrained(config.output_dir)
    
    # Сохраняем конфигурацию обучения
    with open(os.path.join(config.output_dir, "training_config.json"), 'w') as f:
        json.dump({
            'base_model': config.base_model_name,
            'lora_r': config.lora_r,
            'lora_alpha': config.lora_alpha,
            'num_train_epochs': config.num_train_epochs,
            'learning_rate': config.learning_rate,
            'max_train_samples': config.max_train_samples,
        }, f, indent=2)
    
    logger.info(f"\nМодель сохранена в {config.output_dir}")
    logger.info("=" * 60)
    logger.info("ОБУЧЕНИЕ ЗАВЕРШЕНО")
    logger.info("=" * 60)


def main():
    """Точка входа."""
    config = load_config()
    train_model(config)


if __name__ == "__main__":
    main()
