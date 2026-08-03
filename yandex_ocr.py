# yandex_ocr.py
"""Модуль для работы с Yandex Vision OCR API.

Единственный движок OCR для приложения.
Предобрабатывает изображение (увеличение, контраст) перед отправкой в API.

Требуется:
1. API-ключ Yandex Cloud (сервисный аккаунт) с ролью ai.vision.user
2. ID каталога (folder_id) в Yandex Cloud
3. Включён сервис Vision API

Настройки в yandex_config.json:
{
    "ocr": {
        "api_key": "...",
        "folder_id": "...",
        "base_url": "https://vision.api.cloud.yandex.net/vision/v1/batchAnalyze"
    }
}
"""

import os
import json
import base64
import logging
import math
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from io import BytesIO

import requests
from PIL import Image

# OpenCV и NumPy опциональны (для предобработки изображений)
try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    cv2 = None
    np = None

logger = logging.getLogger(__name__)

# Путь к файлу конфигурации
CONFIG_PATH = str(Path(__file__).parent / "yandex_config.json")


def load_config() -> dict:
    """Загружает настройки Yandex из JSON-файла или переменных окружения."""
    # Приоритет: переменные окружения > JSON-файл
    env_api_key = os.environ.get("YANDEX_API_KEY", "")
    env_folder_id = os.environ.get("YANDEX_FOLDER_ID", "")
    env_base_url = os.environ.get("YANDEX_BASE_URL", "")

    if env_api_key and env_folder_id:
        return {
            "ocr": {
                "api_key": env_api_key,
                "folder_id": env_folder_id,
                "base_url": env_base_url or "https://vision.api.cloud.yandex.net/vision/v1/batchAnalyze",
            }
        }

    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Ошибка загрузки yandex_config.json: {e}")
    return {"ocr": {"api_key": "", "folder_id": ""}}


def is_configured() -> bool:
    """Проверяет, настроен ли Yandex OCR."""
    cfg = load_config()
    ocr = cfg.get("ocr", {})
    api_key = ocr.get("api_key", "")
    folder_id = ocr.get("folder_id", "")
    return bool(api_key and folder_id)


def _preprocess_image(image_path: str, aggressive: bool = False) -> Optional[bytes]:
    """
    Предобработка изображения перед отправкой в Yandex OCR:
    - Увеличение маленьких изображений (до 2000px по меньшей стороне)
    - Повышение контраста (CLAHE)
    - Удаление шума
    - Повышение резкости
    - Адаптивная бинаризация (только в aggressive-режиме для искажённых фото)
    
    В обычном режиме — без бинаризации, сохраняем структуру таблицы (линии, границы).
    Yandex Vision API лучше работает с цветными/серыми изображениями,
    т.к. его нейросеть обучена на реальных фото.
    
    В aggressive-режиме применяется адаптивный порог для превращения в ч/б,
    что помогает OCR различать мелкие детали на искажённых/размытых фото.
    
    Args:
        image_path: путь к исходному изображению
        aggressive: если True — применяет более агрессивную обработку
                    (бинаризация, более сильный контраст, утолщение текста)
                    для искажённых фото с плохим качеством
    
    Returns:
        Байты обработанного изображения в JPEG или None при ошибке
    """
    if not HAS_CV2:
        # opencv-python не установлен — читаем через Pillow
        try:
            from PIL import Image
            import io
            pil_img = Image.open(image_path)
            # Конвертируем в RGB, если нужно
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            # Увеличиваем маленькие изображения для лучшего OCR
            target_size = 1600
            w, h = pil_img.size
            min_side = min(w, h)
            if min_side < target_size:
                scale = target_size / min_side
                scale = min(scale, 4.0)
                new_w = int(w * scale)
                new_h = int(h * scale)
                pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
                logger.info(f"  Pillow: увеличение в {scale:.1f}x -> {new_w}x{new_h}")
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=97, subsampling=0)
            logger.info(f"Предобработка: opencv не доступен, используем Pillow ({buf.tell()} байт)")
            return buf.getvalue()
        except Exception as e:
            logger.error(f"Ошибка чтения изображения через Pillow: {e}")
            return None

    try:
        img = cv2.imread(image_path)
        if img is None:
            logger.error(f"Не удалось загрузить изображение: {image_path}")
            return None
        
        h, w = img.shape[:2]
        logger.info(f"Предобработка{' (aggressive)' if aggressive else ''}: исходный размер {w}x{h}")
        
        # 1. Увеличение маленьких изображений (больше пикселей — лучше для OCR)
        min_side = min(w, h)
        target_size = 2000 if aggressive else 1600
        max_scale = 5.0 if aggressive else 4.0
        scale = 1.0
        if min_side < target_size:
            scale = target_size / min_side
            scale = min(scale, max_scale)
            new_w = int(w * scale)
            new_h = int(h * scale)
            # INTER_CUBIC для увеличения, INTER_AREA для уменьшения
            interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
            img = cv2.resize(img, (new_w, new_h), interpolation=interpolation)
            logger.info(f"  Увеличение в {scale:.1f}x -> {new_w}x{new_h}")
        
        # 2. Конвертация в серый
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 3. Удаление шума
        # В aggressive-режиме слабее шумодав, чтобы не смазывать мелкие детали
        h_param = 7 if aggressive else 10
        denoised = cv2.fastNlMeansDenoising(gray, None, h_param, 7, 21)
        
        # 4. CLAHE для контраста
        clip_limit = 4.0 if aggressive else 3.0
        tile_size = (6, 6) if aggressive else (8, 8)  # мельче тайлы = более локальный контраст
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        enhanced = clahe.apply(denoised)
        
        # 5. Адаптивная бинаризация для искажённых фото
        if aggressive:
            # Gaussian adaptive threshold — хорошо работает для неравномерного освещения
            binary = cv2.adaptiveThreshold(
                enhanced, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                blockSize=31,  # размер блока для адаптации
                C=5            # константа вычитания
            )
            # Морфологическое расширение — утолщаем тонкие линии текста
            kernel = np.ones((2, 2), np.uint8)
            dilated = cv2.dilate(binary, kernel, iterations=1)
            enhanced = dilated
            logger.info("  Применена адаптивная бинаризация + морф. расширение")
        else:
            # 5. Повышение резкости (только если было увеличение)
            if scale > 1.0:
                sharpen_kernel = np.array([
                    [0, -1, 0],
                    [-1, 5, -1],
                    [0, -1, 0]
                ])
                enhanced = cv2.filter2D(enhanced, -1, sharpen_kernel)
        
        # Конвертируем в 3-канальный JPEG
        result_img = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        
        # В aggressive-режиме чуть выше качество JPEG
        jpeg_quality = 97 if aggressive else 95
        success, buffer = cv2.imencode('.jpg', result_img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not success:
            logger.error("Ошибка сжатия изображения в JPEG")
            return None
        
        logger.info(f"  Предобработка завершена: {len(buffer)} байт JPEG")
        return buffer.tobytes()
        
    except Exception as e:
        logger.error(f"Ошибка предобработки изображения: {e}", exc_info=True)
        return None


def _do_yandex_ocr_request(api_key: str, folder_id: str, base_url: str,
                           image_bytes: bytes) -> Optional[str]:
    """
    Выполняет один запрос к Yandex Vision OCR API.
    
    Args:
        api_key: API-ключ Yandex
        folder_id: ID каталога Yandex
        base_url: URL API
        image_bytes: байты изображения (уже предобработанного)
    
    Returns:
        Распознанный текст или None при ошибке
    """
    image_data = base64.b64encode(image_bytes).decode("utf-8")

    payload = {
        "folderId": folder_id,
        "analyzeSpecs": [
            {
                "content": image_data,
                "features": [
                    {
                        "type": "TEXT_DETECTION",
                        "textDetectionConfig": {
                            "languageCodes": ["ru", "en"],
                            "model": "page",
                        },
                    }
                ],
            }
        ],
    }

    headers = {
        "Authorization": f"Api-Key {api_key}",
        "Content-Type": "application/json",
    }

    logger.info(f"Yandex OCR: отправка запроса ({len(image_data)} байт base64)...")

    try:
        response = requests.post(
            base_url,
            headers=headers,
            json=payload,
            timeout=(60, 120),  # (connect_timeout, read_timeout) — больше времени на чтение ответа
        )

        if response.status_code != 200:
            logger.error(f"Yandex OCR ошибка {response.status_code}: {response.text[:300]}")
            return None

        result = response.json()
        logger.info("Yandex OCR: запрос успешен")

        text = _extract_text_from_response(result)
        return text

    except requests.exceptions.Timeout:
        logger.error("Yandex OCR: таймаут запроса")
        return None
    except requests.exceptions.ConnectionError as e:
        logger.error(f"Yandex OCR: ошибка соединения: {e}")
        return None
    except Exception as e:
        logger.error(f"Yandex OCR: ошибка: {e}", exc_info=True)
        return None


def _get_image_bytes(image_path: str, aggressive: bool = False) -> Optional[bytes]:
    """
    Предобрабатывает изображение и возвращает байты.
    Если предобработка не удалась — возвращает оригинал.
    
    Args:
        image_path: путь к изображению
        aggressive: режим агрессивной предобработки
    
    Returns:
        Байты изображения или None
    """
    processed_bytes = _preprocess_image(image_path, aggressive=aggressive)
    if processed_bytes is None:
        logger.warning("Предобработка не удалась, отправляем оригинал")
        try:
            with open(image_path, "rb") as f:
                processed_bytes = f.read()
        except Exception as e:
            logger.error(f"Ошибка чтения изображения: {e}")
            return None
    return processed_bytes


def recognize_text_yandex(image_path: str) -> Optional[str]:
    """
    Распознаёт текст на изображении через Yandex Vision OCR API.
    Использует двухпроходную стратегию:
    1. Обычная предобработка
    2. Если текст слишком короткий — агрессивная предобработка (бинаризация)
    
    Args:
        image_path: путь к файлу изображения
    
    Returns:
        Распознанный текст или None в случае ошибки
    """
    cfg = load_config()
    ocr_cfg = cfg.get("ocr", {})
    api_key = ocr_cfg.get("api_key", "")
    folder_id = ocr_cfg.get("folder_id", "")
    base_url = ocr_cfg.get(
        "base_url",
        "https://vision.api.cloud.yandex.net/vision/v1/batchAnalyze"
    )

    if not api_key or not folder_id:
        logger.warning("Yandex OCR не настроен: нет API-ключа или folder_id")
        return None

    # Проход 1: обычная предобработка
    image_bytes = _get_image_bytes(image_path, aggressive=False)
    if image_bytes is None:
        return None

    text = _do_yandex_ocr_request(api_key, folder_id, base_url, image_bytes)
    
    # Если текст пустой или слишком короткий — пробуем aggressive
    if text is None or len(text.strip()) < 50:
        logger.info(f"Yandex OCR: текст короткий ({len(text or '')} символов), "
                     f"пробуем агрессивную предобработку")
        image_bytes_2 = _get_image_bytes(image_path, aggressive=True)
        if image_bytes_2 is not None:
            text2 = _do_yandex_ocr_request(api_key, folder_id, base_url, image_bytes_2)
            if text2 is not None and len(text2.strip()) > len((text or '').strip()):
                logger.info(f"Yandex OCR: aggressive дал больше текста "
                             f"({len(text2)} vs {len(text or '')} символов)")
                text = text2
    
    return text


def _do_yandex_ocr_request_with_blocks(api_key: str, folder_id: str, base_url: str,
                                        image_bytes: bytes) -> Optional[Dict]:
    """
    Выполняет один запрос к Yandex Vision OCR API и возвращает
    структурированный результат с блоками и координатами.
    
    Args:
        api_key: API-ключ Yandex
        folder_id: ID каталога Yandex
        base_url: URL API
        image_bytes: байты изображения
    
    Returns:
        Dict с текстом и структурой блоков или None при ошибке
    """
    image_data = base64.b64encode(image_bytes).decode("utf-8")

    payload = {
        "folderId": folder_id,
        "analyzeSpecs": [
            {
                "content": image_data,
                "features": [
                    {
                        "type": "TEXT_DETECTION",
                        "textDetectionConfig": {
                            "languageCodes": ["ru", "en"],
                            "model": "page",
                        },
                    }
                ],
            }
        ],
    }

    headers = {
        "Authorization": f"Api-Key {api_key}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(base_url, headers=headers, json=payload, timeout=30)
        if response.status_code != 200:
            logger.error(f"Yandex OCR ошибка {response.status_code}")
            return None

        result = response.json()
        
        # Извлекаем текст и структуру блоков
        text_parts = []
        blocks_info = []
        page_width = 0
        page_height = 0
        
        for r in result.get("results", []):
            for ir in r.get("results", []):
                td = ir.get("textDetection", {})
                if not td:
                    continue
                for page in td.get("pages", []):
                    page_width = int(page.get("width", 0))
                    page_height = int(page.get("height", 0))
                    
                    for block in page.get("blocks", []):
                        block_lines = []
                        for line in block.get("lines", []):
                            # Получаем текст строки
                            line_text = line.get("text", "")
                            if not line_text or not line_text.strip():
                                words = line.get("words", [])
                                if words:
                                    line_text = " ".join(w.get("text", "") for w in words)
                            
                            if line_text and line_text.strip():
                                # Получаем Y-координату (средняя по вертикали)
                                vertices = line.get("boundingBox", {}).get("vertices", [])
                                y_coord = 0
                                if vertices:
                                    y_coord = sum(int(v.get("y", 0)) for v in vertices) / len(vertices)
                                
                                block_lines.append({
                                    "text": line_text.strip(),
                                    "y": y_coord,
                                })
                                text_parts.append(line_text.strip())
                        
                        if block_lines:
                            blocks_info.append(block_lines)
        
        return {
            "text": "\n".join(text_parts),
            "blocks": blocks_info,
            "page_size": {"width": page_width, "height": page_height},
        }

    except Exception as e:
        logger.error(f"Yandex OCR ошибка: {e}", exc_info=True)
        return None


def recognize_text_yandex_with_blocks(image_path: str) -> Optional[Dict]:
    """
    Распознаёт текст на изображении через Yandex Vision OCR API
    и возвращает структурированный результат с блоками и координатами.
    Использует двухпроходную стратегию:
    1. Обычная предобработка
    2. Если текст слишком короткий — агрессивная предобработка (бинаризация)
    
    Args:
        image_path: путь к файлу изображения
    
    Returns:
        Dict с текстом и структурой блоков или None при ошибке
    """
    cfg = load_config()
    ocr_cfg = cfg.get("ocr", {})
    api_key = ocr_cfg.get("api_key", "")
    folder_id = ocr_cfg.get("folder_id", "")
    base_url = ocr_cfg.get(
        "base_url",
        "https://vision.api.cloud.yandex.net/vision/v1/batchAnalyze"
    )

    if not api_key or not folder_id:
        logger.warning("Yandex OCR не настроен: нет API-ключа или folder_id")
        return None

    # Проход 1: обычная предобработка
    image_bytes = _get_image_bytes(image_path, aggressive=False)
    if image_bytes is None:
        return None

    result = _do_yandex_ocr_request_with_blocks(api_key, folder_id, base_url, image_bytes)
    
    # Если текст пустой или слишком короткий — пробуем aggressive
    if result is None or len(result.get("text", "").strip()) < 50:
        text_len = len(result.get("text", "")) if result else 0
        logger.info(f"Yandex OCR with_blocks: текст короткий ({text_len} символов), "
                     f"пробуем агрессивную предобработку")
        image_bytes_2 = _get_image_bytes(image_path, aggressive=True)
        if image_bytes_2 is not None:
            result2 = _do_yandex_ocr_request_with_blocks(api_key, folder_id, base_url, image_bytes_2)
            if result2 is not None:
                text2_len = len(result2.get("text", "").strip())
                if text2_len > text_len:
                    logger.info(f"Yandex OCR with_blocks: aggressive дал больше текста "
                                 f"({text2_len} vs {text_len} символов)")
                    result = result2
    
    return result


def _group_lines_into_paragraphs(lines: List[Dict], page_height: int) -> List[List[str]]:
    """
    Группирует строки текста в абзацы на основе их Y-координат.
    
    Алгоритм:
    1. Сортирует строки по Y-координате (сверху вниз)
    2. Вычисляет медианную высоту строки (line_height) по разницам Y между соседними строками
    3. Если вертикальный разрыв между строками > line_height * 1.5 — это граница абзаца
    
    Args:
        lines: список словарей с ключами "text" и "y"
        page_height: высота страницы в пикселях (для масштабирования порога)
    
    Returns:
        Список абзацев, где каждый абзац — список строк текста
    """
    if not lines:
        return []
    
    # Сортируем по Y
    sorted_lines = sorted(lines, key=lambda x: x["y"])
    
    # Вычисляем медианную высоту строки
    gaps = []
    for i in range(1, len(sorted_lines)):
        gap = sorted_lines[i]["y"] - sorted_lines[i - 1]["y"]
        if gap > 0:
            gaps.append(gap)
    
    if not gaps:
        return [[l["text"] for l in sorted_lines]]
    
    # Медианный разрыв между строками
    gaps.sort()
    median_gap = gaps[len(gaps) // 2]
    
    # Порог для нового абзаца: 1.5 * медианный разрыв, но не меньше 1% высоты страницы
    threshold = max(median_gap * 1.5, page_height * 0.008)
    
    # Группируем в абзацы
    paragraphs = []
    current_para = [sorted_lines[0]["text"]]
    
    for i in range(1, len(sorted_lines)):
        gap = sorted_lines[i]["y"] - sorted_lines[i - 1]["y"]
        
        if gap > threshold:
            # Граница абзаца
            paragraphs.append(current_para)
            current_para = [sorted_lines[i]["text"]]
        else:
            current_para.append(sorted_lines[i]["text"])
    
    if current_para:
        paragraphs.append(current_para)
    
    return paragraphs


def recognize_text_yandex_structured(image_path: str) -> Optional[str]:
    """
    Распознаёт текст через Yandex Vision OCR API и возвращает
    структурированный текст с разделением на абзацы.
    
    Отличается от recognize_text_yandex() тем, что группирует строки
    в абзацы по их вертикальным координатам, а не склеивает всё подряд.
    
    Args:
        image_path: путь к файлу изображения
    
    Returns:
        Текст с абзацами (разделёнными двойным переносом строки) или None
    """
    result = recognize_text_yandex_with_blocks(image_path)
    if not result:
        return None
    
    blocks = result.get("blocks", [])
    page_size = result.get("page_size", {"width": 0, "height": 1000})
    page_height = page_size.get("height", 1000)
    
    # Собираем все строки из всех блоков Yandex
    all_lines = []
    for block_lines in blocks:
        all_lines.extend(block_lines)
    
    if not all_lines:
        return None
    
    # Группируем в абзацы
    paragraphs = _group_lines_into_paragraphs(all_lines, page_height)
    
    # Формируем текст: абзацы разделены двойным переносом строки
    structured_text = "\n\n".join(
        "\n".join(para_lines) for para_lines in paragraphs
    )
    
    logger.info(
        f"Yandex OCR структурирован: {len(structured_text)} символов, "
        f"{len(paragraphs)} абзацев"
    )
    
    return structured_text


def _extract_text_from_response(response: dict) -> str:
    """
    Извлекает текст из ответа Yandex Vision API.
    Текст собирается из words[].text, т.к. поле "text" у lines может отсутствовать.
    """
    text_parts = []

    try:
        results = response.get("results", [])
        for result in results:
            inner_results = result.get("results", [])
            for inner in inner_results:
                text_detection = inner.get("textDetection", {})
                if not text_detection:
                    continue
                pages = text_detection.get("pages", [])
                for page in pages:
                    blocks = page.get("blocks", [])
                    for block in blocks:
                        lines = block.get("lines", [])
                        for line in lines:
                            line_text = line.get("text", "")
                            if line_text and line_text.strip():
                                text_parts.append(line_text.strip())
                            else:
                                words = line.get("words", [])
                                if words:
                                    word_text = " ".join(
                                        w.get("text", "") for w in words
                                    )
                                    if word_text.strip():
                                        text_parts.append(word_text.strip())
    except Exception as e:
        logger.error(f"Ошибка извлечения текста из ответа Yandex OCR: {e}")

    return "\n".join(text_parts)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    if not is_configured():
        print("Yandex OCR не настроен. Укажите api_key и folder_id в yandex_config.json")
    else:
        print("Yandex OCR настроен. Готов к работе.")
        test_path = os.path.join(os.path.dirname(__file__), "1.jpg")
        if os.path.exists(test_path):
            print(f"\nТест распознавания: {test_path}")
            text = recognize_text_yandex(test_path)
            if text:
                print(f"\n=== РЕЗУЛЬТАТ ({len(text)} символов) ===")
                print(text[:2000])
            else:
                print("Не удалось распознать текст")