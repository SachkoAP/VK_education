"""
Скрипт оценки обученной VLM модели на бенчмарках GQA-ru и MMBench-ru.

Оценивает:
1. GQA-ru testdev — точность ответов на вопросы по изображениям
2. MMBench-ru dev — точность multiple-choice вопросов

Метрики:
- Accuracy (точность)
- Per-category accuracy (для MMBench)
- Примеры успешных и неуспешных предсказаний
"""

import os
import json
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict

import torch
from datasets import load_dataset, Dataset
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel
from PIL import Image
import numpy as np
from tqdm import tqdm
import yaml

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class EvalConfig:
    """Конфигурация оценки."""
    model_path: str = "./models/vlm-ru-lora"
    base_model_name: str = "deepvk/llava-saiga-8b"
    max_eval_samples: int = 500
    max_seq_length: int = 512
    batch_size: int = 1
    data_cache_dir: str = "./data/cache"
    output_dir: str = "./results/metrics"
    seed: int = 42


def get_device() -> torch.device:
    """Определение устройства."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def format_vlm_prompt(question: str) -> str:
    """Форматирование промпта LLaVA."""
    return f"USER: <image>\n{question}\nASSISTANT:"


def load_model_for_eval(config: EvalConfig, device: torch.device):
    """
    Загрузка обученной модели для оценки.
    
    Args:
        config: Конфигурация
        device: Устройство
    
    Returns:
        model, processor
    """
    logger.info(f"Загрузка модели из {config.model_path}")
    
    # Загружаем процессор
    processor = AutoProcessor.from_pretrained(
        config.base_model_name,
        trust_remote_code=True
    )
    
    # Загружаем базовую модель
    base_model = AutoModelForVision2Seq.from_pretrained(
        config.base_model_name,
        torch_dtype=torch.float32,
        device_map=None,
        trust_remote_code=True,
    )
    
    # Загружаем LoRA веса
    if os.path.exists(config.model_path):
        model = PeftModel.from_pretrained(
            base_model,
            config.model_path,
        )
        logger.info("LoRA веса загружены")
    else:
        model = base_model
        logger.warning("LoRA веса не найдены, используется базовая модель")
    
    model = model.to(device)
    model.eval()
    
    return model, processor


def evaluate_on_gqa(
    model,
    processor,
    device: torch.device,
    config: EvalConfig
) -> Dict:
    """
    Оценка модели на GQA-ru testdev.
    
    Args:
        model: Модель
        processor: Процессор
        device: Устройство
        config: Конфигурация
    
    Returns:
        Словарь с метриками
    """
    logger.info("=" * 50)
    logger.info("ОЦЕНКА НА GQA-ru")
    logger.info("=" * 50)
    
    # Загружаем тестовые данные
    logger.info("Загрузка GQA-ru testdev...")
    instructions = load_dataset(
        "deepvk/GQA-ru",
        "testdev_balanced_instructions",
        split="train",
        streaming=True,
        cache_dir=config.data_cache_dir
    )
    
    images_ds = load_dataset(
        "deepvk/GQA-ru",
        "testdev_balanced_images",
        split="train",
        streaming=True,
        cache_dir=config.data_cache_dir
    )
    
    # Строим индекс изображений
    image_index = {}
    for i, img_ex in enumerate(images_ds):
        if config.max_eval_samples and i >= config.max_eval_samples:
            break
        image_index[img_ex['id']] = img_ex['image']
    
    # Оцениваем
    correct = 0
    total = 0
    predictions = []
    
    for i, instr in enumerate(tqdm(instructions, desc="GQA Evaluation")):
        if config.max_eval_samples and i >= config.max_eval_samples:
            break
        
        img_id = instr['imageId']
        if img_id not in image_index:
            continue
        
        image = image_index[img_id]
        question = instr['question']
        true_answer = instr['answer']
        
        # Форматируем промпт
        prompt = format_vlm_prompt(question)
        
        # Инференс
        try:
            inputs = processor(
                text=prompt,
                images=image,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config.max_seq_length,
            )
            
            # Переносим на устройство
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    inputs[k] = v.to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=50,
                    do_sample=False,
                    temperature=0.1,
                    num_beams=1,
                )
            
            # Декодируем ответ
            generated_text = processor.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip().lower()
            
            true_answer_lower = true_answer.strip().lower()
            
            # Проверяем точное совпадение или вхождение
            is_correct = (
                generated_text == true_answer_lower or
                true_answer_lower in generated_text or
                generated_text in true_answer_lower
            )
            
            if is_correct:
                correct += 1
            
            predictions.append({
                'question': question,
                'true_answer': true_answer,
                'predicted': generated_text,
                'correct': is_correct
            })
            
        except Exception as e:
            logger.warning(f"Ошибка при обработке примера {i}: {e}")
            continue
        
        total += 1
    
    accuracy = correct / total if total > 0 else 0
    
    results = {
        'dataset': 'GQA-ru',
        'total': total,
        'correct': correct,
        'accuracy': accuracy,
        'predictions': predictions[:20]  # Сохраняем первые 20 примеров
    }
    
    logger.info(f"GQA-ru Results: Accuracy = {accuracy:.4f} ({correct}/{total})")
    
    return results


def evaluate_on_mmbench(
    model,
    processor,
    device: torch.device,
    config: EvalConfig
) -> Dict:
    """
    Оценка модели на MMBench-ru dev.
    
    MMBench содержит вопросы с вариантами ответов (A, B, C, D).
    Модель должна выбрать правильный вариант.
    
    Args:
        model: Модель
        processor: Процессор
        device: Устройство
        config: Конфигурация
    
    Returns:
        Словарь с метриками
    """
    logger.info("=" * 50)
    logger.info("ОЦЕНКА НА MMBench-ru")
    logger.info("=" * 50)
    
    # Загружаем данные
    logger.info("Загрузка MMBench-ru...")
    ds = load_dataset(
        "deepvk/MMBench-ru",
        split="dev",
        streaming=True,
        cache_dir=config.data_cache_dir
    )
    
    # Оцениваем
    correct = 0
    total = 0
    category_correct = defaultdict(int)
    category_total = defaultdict(int)
    predictions = []
    
    for i, example in enumerate(tqdm(ds, desc="MMBench Evaluation")):
        if config.max_eval_samples and i >= config.max_eval_samples:
            break
        
        image = example['image']
        question = example['question']
        hint = example.get('hint', '')
        options = {
            'A': example.get('A', ''),
            'B': example.get('B', ''),
            'C': example.get('C', ''),
            'D': example.get('D', ''),
        }
        true_answer = example['answer']
        category = example.get('category', 'unknown')
        
        # Формируем вопрос с вариантами ответов
        options_text = "\n".join([f"{k}: {v}" for k, v in options.items() if v and v != 'nan'])
        if hint and hint != 'nan':
            full_question = f"{question}\n\nПодсказка: {hint}\n\nВарианты ответов:\n{options_text}\n\nВыбери правильный вариант (A, B, C или D)."
        else:
            full_question = f"{question}\n\nВарианты ответов:\n{options_text}\n\nВыбери правильный вариант (A, B, C или D)."
        
        prompt = format_vlm_prompt(full_question)
        
        # Инференс
        try:
            inputs = processor(
                text=prompt,
                images=image,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config.max_seq_length,
            )
            
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    inputs[k] = v.to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=10,
                    do_sample=False,
                    temperature=0.1,
                    num_beams=1,
                )
            
            generated_text = processor.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip().upper()
            
            # Извлекаем букву ответа
            predicted_answer = None
            for letter in ['A', 'B', 'C', 'D']:
                if letter in generated_text:
                    predicted_answer = letter
                    break
            
            is_correct = predicted_answer == true_answer
            
            if is_correct:
                correct += 1
                category_correct[category] += 1
            
            category_total[category] += 1
            
            predictions.append({
                'question': question,
                'options': options,
                'true_answer': true_answer,
                'predicted': predicted_answer,
                'generated_text': generated_text,
                'correct': is_correct,
                'category': category
            })
            
        except Exception as e:
            logger.warning(f"Ошибка при обработке примера {i}: {e}")
            continue
        
        total += 1
    
    accuracy = correct / total if total > 0 else 0
    
    # Метрики по категориям
    category_metrics = {}
    for cat in category_total:
        cat_acc = category_correct[cat] / category_total[cat]
        category_metrics[cat] = {
            'accuracy': cat_acc,
            'correct': category_correct[cat],
            'total': category_total[cat]
        }
    
    results = {
        'dataset': 'MMBench-ru',
        'total': total,
        'correct': correct,
        'accuracy': accuracy,
        'category_metrics': category_metrics,
        'predictions': predictions[:20]
    }
    
    logger.info(f"MMBench-ru Results: Accuracy = {accuracy:.4f} ({correct}/{total})")
    
    # Выводим метрики по категориям
    logger.info("\nPer-category accuracy:")
    for cat, metrics in sorted(category_metrics.items()):
        logger.info(f"  {cat}: {metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['total']})")
    
    return results


def save_results(results: Dict, output_dir: str):
    """
    Сохранение результатов оценки.
    
    Args:
        results: Словарь с результатами
        output_dir: Директория для сохранения
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Сохраняем полные результаты
    results_path = os.path.join(output_dir, f"{results['dataset']}_results.json")
    
    # Конвертируем для JSON сериализации
    serializable_results = {}
    for k, v in results.items():
        if k == 'predictions':
            # Сохраняем только статистику предсказаний
            serializable_results[k] = [
                {pk: str(pv) if not isinstance(pv, (bool, int, float)) else pv
                 for pk, pv in pred.items()}
                for pred in v
            ]
        elif k == 'category_metrics':
            serializable_results[k] = {
                cat: {mk: float(mv) if isinstance(mv, (np.floating,)) else mv
                      for mk, mv in metrics.items()}
                for cat, metrics in v.items()
            }
        elif isinstance(v, (np.floating,)):
            serializable_results[k] = float(v)
        elif isinstance(v, (np.integer,)):
            serializable_results[k] = int(v)
        else:
            serializable_results[k] = v
    
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Результаты сохранены в {results_path}")
    
    # Сохраняем краткую сводку
    summary = {
        'dataset': results['dataset'],
        'accuracy': float(results['accuracy']),
        'correct': int(results['correct']),
        'total': int(results['total']),
    }
    
    if 'category_metrics' in results:
        summary['category_metrics'] = {
            cat: float(metrics['accuracy'])
            for cat, metrics in results['category_metrics'].items()
        }
    
    summary_path = os.path.join(output_dir, f"{results['dataset']}_summary.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Сводка сохранена в {summary_path}")


def print_examples(predictions: List[Dict], num_examples: int = 5):
    """Вывод примеров предсказаний."""
    logger.info(f"\nПримеры предсказаний (первые {num_examples}):")
    logger.info("-" * 60)
    
    for i, pred in enumerate(predictions[:num_examples]):
        status = "✓" if pred['correct'] else "✗"
        logger.info(f"\n{status} Пример {i + 1}:")
        logger.info(f"  Вопрос: {pred['question'][:100]}...")
        logger.info(f"  Правильный ответ: {pred['true_answer']}")
        logger.info(f"  Предсказание: {pred.get('predicted', pred.get('generated_text', 'N/A'))}")
        if 'category' in pred:
            logger.info(f"  Категория: {pred['category']}")


def main():
    """Основная функция оценки."""
    logger.info("=" * 60)
    logger.info("ОЦЕНКА VLM МОДЕЛИ НА БЕНЧМАРКАХ VK")
    logger.info("=" * 60)
    
    # Конфигурация
    config = EvalConfig()
    device = get_device()
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Загружаем модель
    logger.info("\n[1/3] Загрузка модели...")
    model, processor = load_model_for_eval(config, device)
    
    # Оценка на GQA-ru
    logger.info("\n[2/3] Оценка на GQA-ru...")
    gqa_results = evaluate_on_gqa(model, processor, device, config)
    save_results(gqa_results, config.output_dir)
    print_examples(gqa_results['predictions'])
    
    # Оценка на MMBench-ru
    logger.info("\n[3/3] Оценка на MMBench-ru...")
    mmbench_results = evaluate_on_mmbench(model, processor, device, config)
    save_results(mmbench_results, config.output_dir)
    print_examples(mmbench_results['predictions'])
    
    # Итоговая сводка
    logger.info("\n" + "=" * 60)
    logger.info("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
    logger.info("=" * 60)
    logger.info(f"GQA-ru Accuracy:    {gqa_results['accuracy']:.4f}")
    logger.info(f"MMBench-ru Accuracy: {mmbench_results['accuracy']:.4f}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
