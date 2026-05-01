"""
Скрипт инференса обученной VLM модели.

Позволяет задавать вопросы по изображениям в интерактивном режиме
или через командную строку.

Примеры использования:
    python src/inference.py --image path/to/image.jpg --question "Что изображено на фото?"
    python src/inference.py --interactive
"""

import os
import sys
import argparse
import logging
from typing import Optional

import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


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


def load_model(
    model_path: str = "./models/vlm-ru-lora",
    base_model_name: str = "deepvk/llava-saiga-8b",
    device: Optional[torch.device] = None
):
    """
    Загрузка модели и процессора.
    
    Args:
        model_path: Путь к LoRA весам
        base_model_name: Имя базовой модели
        device: Устройство
    
    Returns:
        model, processor
    """
    if device is None:
        device = get_device()
    
    logger.info(f"Загрузка базовой модели: {base_model_name}")
    
    # Загружаем процессор
    processor = AutoProcessor.from_pretrained(
        base_model_name,
        trust_remote_code=True
    )
    
    # Загружаем базовую модель
    base_model = AutoModelForVision2Seq.from_pretrained(
        base_model_name,
        torch_dtype=torch.float32,
        device_map=None,
        trust_remote_code=True,
    )
    
    # Загружаем LoRA веса, если есть
    if os.path.exists(model_path):
        logger.info(f"Загрузка LoRA весов из {model_path}")
        model = PeftModel.from_pretrained(base_model, model_path)
    else:
        logger.warning(f"LoRA веса не найдены в {model_path}, используется базовая модель")
        model = base_model
    
    model = model.to(device)
    model.eval()
    
    logger.info(f"Модель загружена на {device}")
    return model, processor


def answer_question(
    model,
    processor,
    image_path: str,
    question: str,
    device: torch.device,
    max_new_tokens: int = 100,
    temperature: float = 0.1
) -> str:
    """
    Ответ на вопрос по изображению.
    
    Args:
        model: Модель
        processor: Процессор
        image_path: Путь к изображению
        question: Вопрос
        device: Устройство
        max_new_tokens: Максимальное количество новых токенов
        temperature: Температура семплирования
    
    Returns:
        Ответ модели
    """
    # Загружаем изображение
    if image_path.startswith(('http://', 'https://')):
        # Загрузка по URL
        import requests
        from io import BytesIO
        response = requests.get(image_path)
        image = Image.open(BytesIO(response.content))
    else:
        # Загрузка с локального диска
        image = Image.open(image_path)
    
    # Конвертируем в RGB если нужно
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Форматируем промпт
    prompt = format_vlm_prompt(question)
    logger.info(f"Промпт: {prompt}")
    
    # Токенизация
    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )
    
    # Переносим на устройство
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            inputs[k] = v.to(device)
    
    # Генерация ответа
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            num_beams=1,
            top_p=0.9 if temperature > 0 else None,
        )
    
    # Декодируем ответ
    answer = processor.decode(
        outputs[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    ).strip()
    
    return answer


def interactive_mode(model, processor, device: torch.device):
    """Интерактивный режим вопросов по изображению."""
    print("\n" + "=" * 60)
    print("ИНТЕРАКТИВНЫЙ РЕЖИМ VLM-RU")
    print("=" * 60)
    print("Введите путь к изображению и вопрос.")
    print("Для выхода введите 'exit' или 'quit'.")
    print("=" * 60)
    
    image_path = input("\nПуть к изображению: ").strip()
    if not image_path or image_path.lower() in ('exit', 'quit'):
        return
    
    if not os.path.exists(image_path) and not image_path.startswith(('http://', 'https://')):
        print(f"Ошибка: файл {image_path} не найден")
        return
    
    print(f"Изображение загружено: {image_path}")
    
    while True:
        question = input("\nВопрос (или 'exit' для выхода): ").strip()
        
        if question.lower() in ('exit', 'quit', ''):
            break
        
        print("\nГенерация ответа...")
        answer = answer_question(model, processor, image_path, question, device)
        
        print(f"\n{'=' * 50}")
        print(f"Вопрос: {question}")
        print(f"Ответ: {answer}")
        print(f"{'=' * 50}")


def main():
    """Точка входа."""
    parser = argparse.ArgumentParser(description="VLM-RU: Инференс визуально-языковой модели")
    
    parser.add_argument("--image", type=str, help="Путь к изображению")
    parser.add_argument("--question", type=str, help="Вопрос по изображению")
    parser.add_argument("--interactive", action="store_true", help="Интерактивный режим")
    parser.add_argument("--model-path", type=str, default="./models/vlm-ru-lora",
                       help="Путь к LoRA весам")
    parser.add_argument("--base-model", type=str, default="deepvk/llava-saiga-8b",
                       help="Имя базовой модели")
    parser.add_argument("--max-tokens", type=int, default=100,
                       help="Максимальное количество токенов в ответе")
    parser.add_argument("--temperature", type=float, default=0.1,
                       help="Температура семплирования (0 = жадный поиск)")
    
    args = parser.parse_args()
    
    # Определяем устройство
    device = get_device()
    logger.info(f"Используется устройство: {device}")
    
    # Загружаем модель
    model, processor = load_model(args.model_path, args.base_model, device)
    
    if args.interactive:
        # Интерактивный режим
        interactive_mode(model, processor, device)
    elif args.image and args.question:
        # Режим с одним вопросом
        logger.info(f"Изображение: {args.image}")
        logger.info(f"Вопрос: {args.question}")
        
        answer = answer_question(
            model, processor,
            args.image, args.question,
            device,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature
        )
        
        print(f"\nОтвет: {answer}")
    else:
        parser.print_help()
        print("\nУкажите --image и --question, или используйте --interactive")


if __name__ == "__main__":
    main()
