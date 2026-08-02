# google_ocr.py
"""Модуль для работы с Google Cloud Document AI OCR API.

Поддерживает:
- Распознавание текста (OCR) на русском и английском
- Детекцию таблиц (встроенная в Document AI)
- Предобработку изображений (увеличение, контраст) перед отправкой

Требуется:
1. Проект в Google Cloud Console
2. Включён Document AI API
3. Создан процессор типа "OCR_PROCESSOR"
4. Сервисный аккаунт с ролью "Document AI User" и JSON-ключом

Настройки в google_config.json:
{
    "google": {
        "project_id": "my-project-id",
        "location": "us",
        "processor_id": "abcdef1234567890",
        "credentials_path": "C:/path/to/service-account-key.json"
    }
}
"""

import os
import json
import base64
import logging
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Путь к файлу конфигурации
CONFIG_PATH = str(Path(__file__).parent / "google_config.json")


def load_config() -> dict:
    """Загружает настройки Google из JSON-файла."""
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Ошибка загрузки google_config.json: {e}")
    return {"google": {"project_id": "", "location": "us", "processor_id": "", "credentials_path": ""}}


def is_configured() -> bool:
    """Проверяет, настроен ли Google Document AI."""
    cfg = load_config()
    g = cfg.get("google", {})
    project_id = g.get("project_id", "")
    processor_id = g.get("processor_id", "")
    credentials_path = g.get("credentials_path", "")
    return bool(project_id and processor_id and credentials_path and os.path.exists(credentials_path))


def _preprocess_image(image_path: str) -> Optional[bytes]:
    """
    Предобработка изображения перед отправкой в Google Document AI:
    - Увеличение маленьких изображений (до 1600px по меньшей стороне)
    - Повышение контраста (CLAHE)
    - Удаление шума
    - Повышение резкости

    Google Document AI лучше работает с качественными изображениями,
    поэтому предобработка такая же, как для Yandex OCR.

    Args:
        image_path: путь к исходному изображению

    Returns:
        Байты обработанного изображения в JPEG или None при ошибке
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            logger.error(f"Не удалось загрузить изображение: {image_path}")
            return None

        h, w = img.shape[:2]
        logger.info(f"Google: предобработка, исходный размер {w}x{h}")

        # 1. Увеличение маленьких изображений
        min_side = min(w, h)
        target_size = 1600
        scale = 1.0
        if min_side < target_size:
            scale = target_size / min_side
            scale = min(scale, 4.0)
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            logger.info(f"  Увеличение в {scale:.1f}x -> {new_w}x{new_h}")

        # 2. Конвертация в серый
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 3. Удаление шума (лёгкое)
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)

        # 4. CLAHE для контраста
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)

        # 5. Повышение резкости
        if scale > 1.0:
            sharpen_kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ])
            enhanced = cv2.filter2D(enhanced, -1, sharpen_kernel)

        # Конвертируем в 3-канальный JPEG
        result_img = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

        success, buffer = cv2.imencode('.jpg', result_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not success:
            logger.error("Google: ошибка сжатия изображения в JPEG")
            return None

        logger.info(f"  Google: предобработка завершена, {len(buffer)} байт JPEG")
        return buffer.tobytes()

    except Exception as e:
        logger.error(f"Google: ошибка предобработки изображения: {e}", exc_info=True)
        return None


def recognize_text_google(image_path: str) -> Optional[str]:
    """
    Распознаёт текст на изображении через Google Cloud Document AI.
    Автоматически предобрабатывает изображение для лучшего качества.

    Использует REST API напрямую (без SDK), чтобы не требовать
    установку google-cloud-documentai.

    Args:
        image_path: путь к файлу изображения

    Returns:
        Распознанный текст или None в случае ошибки
    """
    cfg = load_config()
    g = cfg.get("google", {})
    project_id = g.get("project_id", "")
    location = g.get("location", "us")
    processor_id = g.get("processor_id", "")
    credentials_path = g.get("credentials_path", "")

    if not project_id or not processor_id or not credentials_path:
        logger.warning("Google Document AI не настроен: проверьте google_config.json")
        return None

    if not os.path.exists(credentials_path):
        logger.warning(f"Google: файл ключа сервисного аккаунта не найден: {credentials_path}")
        return None

    # Предобработка изображения
    processed_bytes = _preprocess_image(image_path)
    if processed_bytes is None:
        logger.warning("Google: предобработка не удалась, отправляем оригинал")
        try:
            with open(image_path, "rb") as f:
                processed_bytes = f.read()
        except Exception as e:
            logger.error(f"Google: ошибка чтения изображения: {e}")
            return None

    image_b64 = base64.b64encode(processed_bytes).decode("utf-8")
    mime_type = "image/jpeg"

    # Формируем запрос к Document AI REST API
    # Документация: https://cloud.google.com/document-ai/docs/reference/rest/v1/projects.locations.processors/process
    api_url = (
        f"https://documentai.googleapis.com/v1/"
        f"projects/{project_id}/locations/{location}/processors/{processor_id}:process"
    )

    payload = {
        "rawDocument": {
            "content": image_b64,
            "mimeType": mime_type,
        }
    }

    # Загружаем credentials для получения access_token
    try:
        with open(credentials_path, "r", encoding="utf-8") as f:
            creds_data = json.load(f)
    except Exception as e:
        logger.error(f"Google: ошибка чтения credentials: {e}")
        return None

    # Получаем access_token через OAuth 2.0
    token = _get_access_token(creds_data)
    if not token:
        return None

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    logger.info(f"Google Document AI: отправка запроса ({len(image_b64)} байт base64)...")

    try:
        import requests
        response = requests.post(api_url, headers=headers, json=payload, timeout=60)

        if response.status_code != 200:
            logger.error(f"Google Document AI ошибка {response.status_code}: {response.text[:500]}")
            return None

        result = response.json()
        logger.info("Google Document AI: запрос успешен")

        text = _extract_text_from_response(result)
        return text

    except ImportError:
        logger.error("Google: requests не установлен")
        return None
    except requests.exceptions.Timeout:
        logger.error("Google Document AI: таймаут запроса")
        return None
    except requests.exceptions.ConnectionError as e:
        logger.error(f"Google Document AI: ошибка соединения: {e}")
        return None
    except Exception as e:
        logger.error(f"Google Document AI: ошибка: {e}", exc_info=True)
        return None


def recognize_text_google_with_tables(image_path: str) -> Optional[Dict]:
    """
    Распознаёт текст и таблицы на изображении через Google Cloud Document AI.

    Google Document AI имеет встроенную детекцию таблиц, которая
    возвращает структурированные таблицы с ячейками, строками и колонками.

    Args:
        image_path: путь к файлу изображения

    Returns:
        Dict с текстом и таблицами или None при ошибке
    """
    cfg = load_config()
    g = cfg.get("google", {})
    project_id = g.get("project_id", "")
    location = g.get("location", "us")
    processor_id = g.get("processor_id", "")
    credentials_path = g.get("credentials_path", "")

    if not project_id or not processor_id or not credentials_path:
        logger.warning("Google Document AI не настроен: проверьте google_config.json")
        return None

    if not os.path.exists(credentials_path):
        logger.warning(f"Google: файл ключа сервисного аккаунта не найден: {credentials_path}")
        return None

    # Предобработка изображения
    processed_bytes = _preprocess_image(image_path)
    if processed_bytes is None:
        logger.warning("Google: предобработка не удалась, отправляем оригинал")
        try:
            with open(image_path, "rb") as f:
                processed_bytes = f.read()
        except Exception as e:
            logger.error(f"Google: ошибка чтения изображения: {e}")
            return None

    image_b64 = base64.b64encode(processed_bytes).decode("utf-8")
    mime_type = "image/jpeg"

    api_url = (
        f"https://documentai.googleapis.com/v1/"
        f"projects/{project_id}/locations/{location}/processors/{processor_id}:process"
    )

    payload = {
        "rawDocument": {
            "content": image_b64,
            "mimeType": mime_type,
        }
    }

    try:
        with open(credentials_path, "r", encoding="utf-8") as f:
            creds_data = json.load(f)
    except Exception as e:
        logger.error(f"Google: ошибка чтения credentials: {e}")
        return None

    token = _get_access_token(creds_data)
    if not token:
        return None

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    logger.info("Google Document AI: отправка запроса с детекцией таблиц...")

    try:
        import requests
        response = requests.post(api_url, headers=headers, json=payload, timeout=60)

        if response.status_code != 200:
            logger.error(f"Google Document AI ошибка {response.status_code}: {response.text[:500]}")
            return None

        result = response.json()
        logger.info("Google Document AI: запрос успешен")

        # Извлекаем текст и таблицы
        text = _extract_text_from_response(result)
        tables = _extract_tables_from_response(result)

        return {
            "text": text,
            "tables": tables,
        }

    except ImportError:
        logger.error("Google: requests не установлен")
        return None
    except requests.exceptions.Timeout:
        logger.error("Google Document AI: таймаут запроса")
        return None
    except requests.exceptions.ConnectionError as e:
        logger.error(f"Google Document AI: ошибка соединения: {e}")
        return None
    except Exception as e:
        logger.error(f"Google Document AI: ошибка: {e}", exc_info=True)
        return None


def _get_access_token(creds_data: dict) -> Optional[str]:
    """
    Получает access_token для Google API через OAuth 2.0
    с использованием сервисного аккаунта (JWT).

    Args:
        creds_data: данные из JSON-файла сервисного аккаунта

    Returns:
        access_token или None при ошибке
    """
    try:
        import time
        import jwt  # PyJWT

        client_email = creds_data.get("client_email")
        private_key = creds_data.get("private_key")
        token_uri = creds_data.get("token_uri", "https://oauth2.googleapis.com/token")

        if not client_email or not private_key:
            logger.error("Google: в credentials нет client_email или private_key")
            return None

        # Формируем JWT
        now = int(time.time())
        payload = {
            "iss": client_email,
            "sub": client_email,
            "aud": token_uri,
            "iat": now,
            "exp": now + 3600,
            "scope": "https://www.googleapis.com/auth/cloud-platform",
        }

        # Подписываем JWT
        signed_jwt = jwt.encode(payload, private_key, algorithm="RS256")

        # Обмениваем JWT на access_token
        import requests
        token_response = requests.post(
            token_uri,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "assertion": signed_jwt,
            },
            timeout=30,
        )

        if token_response.status_code != 200:
            logger.error(f"Google: ошибка получения токена {token_response.status_code}: {token_response.text[:300]}")
            return None

        token_data = token_response.json()
        access_token = token_data.get("access_token")
        if not access_token:
            logger.error("Google: access_token не получен")
            return None

        logger.info("Google: access_token получен успешно")
        return access_token

    except ImportError:
        logger.error("Google: PyJWT не установлен. Установите: pip install pyjwt")
        return None
    except Exception as e:
        logger.error(f"Google: ошибка получения токена: {e}", exc_info=True)
        return None


def _extract_text_from_response(response: dict) -> str:
    """
    Извлекает текст из ответа Google Document AI.

    Document AI возвращает текст в поле document.text,
    а также структурированные сущности (entities) и страницы (pages).
    """
    try:
        document = response.get("document", {})
        text = document.get("text", "")

        if text:
            logger.info(f"Google: извлечено {len(text)} символов текста")
            return text

        # Fallback: собираем текст из страниц
        pages_text = []
        for page in document.get("pages", []):
            for block in page.get("blocks", []):
                for paragraph in block.get("paragraphs", []):
                    for word in paragraph.get("words", []):
                        word_text = "".join(
                            symbol.get("text", "")
                            for symbol in word.get("symbols", [])
                        )
                        if word_text:
                            pages_text.append(word_text)
                    if paragraph.get("words"):
                        pages_text.append("\n")

        result = " ".join(pages_text)
        if result.strip():
            logger.info(f"Google: извлечено {len(result)} символов (из страниц)")
            return result

        return text or ""

    except Exception as e:
        logger.error(f"Google: ошибка извлечения текста: {e}")
        return ""


def _extract_tables_from_response(response: dict) -> List[Dict]:
    """
    Извлекает таблицы из ответа Google Document AI.

    Document AI возвращает таблицы в виде объектов Table
    внутри страниц (pages[].tables[]).

    Returns:
        Список таблиц: [{"headers": [...], "rows": [[...], ...]}, ...]
    """
    tables = []

    try:
        document = response.get("document", {})
        full_text = document.get("text", "")

        for page in document.get("pages", []):
            for table in page.get("tables", []):
                # Собираем строки таблицы
                # Таблица в Document AI: bodyRows[].cells[].layout.textAnchor
                headers = []
                rows = []

                # Header rows
                header_rows = table.get("headerRows", [])
                for header_row in header_rows:
                    row_cells = []
                    for cell in header_row.get("cells", []):
                        cell_text = _get_text_from_anchor(cell.get("layout", {}), full_text)
                        row_cells.append(cell_text.strip())
                    if row_cells:
                        headers = row_cells

                # Body rows
                body_rows = table.get("bodyRows", [])
                for body_row in body_rows:
                    row_cells = []
                    for cell in body_row.get("cells", []):
                        cell_text = _get_text_from_anchor(cell.get("layout", {}), full_text)
                        row_cells.append(cell_text.strip())
                    if row_cells:
                        rows.append(row_cells)

                if headers or rows:
                    tables.append({
                        "headers": headers,
                        "rows": rows,
                    })
                    logger.info(f"Google: обнаружена таблица: {len(headers)} колонок, {len(rows)} строк")

    except Exception as e:
        logger.error(f"Google: ошибка извлечения таблиц: {e}")

    return tables


def _get_text_from_anchor(layout: dict, full_text: str) -> str:
    """
    Извлекает текст из layout по textAnchor.

    Document AI использует textAnchor с textSegments,
    которые ссылаются на индексы в полном тексте документа.
    """
    try:
        text_anchor = layout.get("textAnchor", {})
        segments = text_anchor.get("textSegments", [])

        result_parts = []
        for segment in segments:
            start_index = int(segment.get("startIndex", 0))
            end_index = int(segment.get("endIndex", len(full_text)))
            result_parts.append(full_text[start_index:end_index])

        return "".join(result_parts)

    except Exception:
        return ""


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    if not is_configured():
        print("Google Document AI не настроен.")
        print("Укажите project_id, processor_id и credentials_path в google_config.json")
    else:
        print("Google Document AI настроен. Готов к работе.")
        test_path = os.path.join(os.path.dirname(__file__), "1.jpg")
        if os.path.exists(test_path):
            print(f"\nТест распознавания: {test_path}")
            result = recognize_text_google_with_tables(test_path)
            if result:
                text = result.get("text", "")
                tables = result.get("tables", [])
                print(f"\n=== ТЕКСТ ({len(text)} символов) ===")
                print(text[:2000])
                print(f"\n=== ТАБЛИЦЫ ({len(tables)}) ===")
                for i, t in enumerate(tables):
                    print(f"  Таблица {i+1}: {len(t['headers'])} колонок, {len(t['rows'])} строк")
            else:
                print("Не удалось распознать текст")