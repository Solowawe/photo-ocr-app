# photo-ocr-app/server.py
# Веб-приложение для OCR-распознавания текста и таблиц из фото (JPG/PNG)
# Поддерживает: Yandex Vision OCR API, Google Cloud Document AI, Yandex GPT

import io
import os
import re
import base64
import logging
from datetime import datetime
from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import pandas as pd

from flask import Flask, request, jsonify, render_template, send_from_directory

# Импорт Yandex OCR
from yandex_ocr import (
    recognize_text_yandex,
    recognize_text_yandex_structured,
    is_configured as yandex_configured,
)

# Импорт Google Document AI
from google_ocr import (
    recognize_text_google,
    recognize_text_google_with_tables,
    is_configured as google_configured,
)

# Импорт Yandex GPT для анализа таблиц
from yandex_gpt_tables import analyze_tables_with_gpt, is_configured as gpt_configured

# ============================================================
# Настройка логирования
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("ocr_app.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ============================================================
# Конфигурация Flask
# ============================================================
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["RESULT_FOLDER"] = "results"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["RESULT_FOLDER"], exist_ok=True)


# ============================================================
# Детекция таблиц в тексте (для Yandex OCR)
# ============================================================

def detect_tables_from_text(text: str) -> List[Dict]:
    """
    Детекция табличных структур в распознанном тексте.
    
    Подходы:
    1. Поиск строк с разделителями (|, табуляция)
    2. Поиск колонок, разделённых 2+ пробелами
    3. Поиск повторяющихся паттернов (ключ-значение)
    
    Returns:
        Список таблиц: [{"headers": [...], "rows": [[...], ...]}, ...]
    """
    tables = []
    if not text or not text.strip():
        return tables

    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) < 2:
        return tables

    # --- Метод 1: Поиск строк с разделителями (|, табуляция) ---
    table_lines = []
    for line in lines:
        if line.count("|") >= 2:
            table_lines.append(line)
        elif "\t" in line:
            table_lines.append(line)

    if len(table_lines) >= 2:
        parsed = _parse_delimited_table(table_lines)
        if parsed:
            tables.append(parsed)

    # --- Метод 2: Поиск строк с колонками через 2+ пробела ---
    if not tables:
        columnar_table = _detect_columnar_table(lines)
        if columnar_table:
            tables.append(columnar_table)

    # --- Метод 3: Поиск таблиц вида "ключ: значение" ---
    if not tables:
        kv_table = _detect_key_value_table(lines)
        if kv_table:
            tables.append(kv_table)

    logger.info(f"Обнаружено таблиц (текстовый анализ): {len(tables)}")
    return tables


def _parse_delimited_table(lines: List[str]) -> Optional[Dict]:
    """Парсинг таблицы с разделителями (| или табуляция)."""
    rows = []
    for line in lines:
        if "|" in line:
            cells = [c.strip() for c in line.split("|") if c.strip()]
        elif "\t" in line:
            cells = [c.strip() for c in line.split("\t") if c.strip()]
        else:
            continue
        if len(cells) >= 2:
            rows.append(cells)

    if len(rows) < 2:
        return None

    headers = rows[0]
    data_rows = rows[1:]

    max_cols = max(len(r) for r in rows)
    headers = headers[:max_cols]
    data_rows = [
        (r + [""] * (max_cols - len(r)))[:max_cols]
        for r in data_rows
    ]

    return {"headers": headers, "rows": data_rows}


def _detect_columnar_table(lines: List[str]) -> Optional[Dict]:
    """Детекция таблицы по колонкам, разделённым пробелами."""
    potential_rows = []
    for line in lines:
        parts = re.split(r"\s{2,}", line.strip())
        if len(parts) >= 2:
            potential_rows.append(parts)

    if len(potential_rows) < 3:
        return None

    max_cols = max(len(r) for r in potential_rows)
    aligned = [
        (r + [""] * (max_cols - len(r)))[:max_cols]
        for r in potential_rows
    ]

    return {"headers": aligned[0], "rows": aligned[1:]}


def _detect_key_value_table(lines: List[str]) -> Optional[Dict]:
    """Детекция таблицы вида 'ключ: значение'."""
    kv_pairs = []
    for line in lines:
        match = re.match(r"^(.+?):\s*(.+)$", line)
        if match:
            kv_pairs.append((match.group(1).strip(), match.group(2).strip()))

    if len(kv_pairs) < 2:
        return None

    headers = ["Параметр", "Значение"]
    rows = [[k, v] for k, v in kv_pairs]
    return {"headers": headers, "rows": rows}


# ============================================================
# Экспорт в Excel и Word
# ============================================================

def export_to_excel(text: str, tables: List[Dict], output_path: str) -> str:
    """
    Экспорт распознанного текста и таблиц в Excel.
    
    Args:
        text: распознанный текст
        tables: список таблиц
        output_path: путь для сохранения .xlsx файла
    
    Returns:
        Путь к сохранённому файлу
    """
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        sheet_written = False

        # Экспорт таблиц
        if tables:
            for i, table in enumerate(tables):
                headers = table.get("headers", [])
                rows = table.get("rows", [])

                if not headers or not rows:
                    continue

                max_cols = len(headers)
                aligned_rows = []
                for row in rows:
                    aligned = (row + [""] * max_cols)[:max_cols]
                    aligned_rows.append(aligned)

                df = pd.DataFrame(aligned_rows, columns=headers)
                sheet_name = f"Таблица_{i + 1}"[:31]
                df.to_excel(writer, sheet_name=sheet_name, index=False)
                sheet_written = True

        # Лист с полным текстом (всегда)
        text_lines = [line.strip() for line in text.split("\n") if line.strip()]
        if text_lines:
            df_text = pd.DataFrame(text_lines, columns=["Распознанный текст"])
            df_text.to_excel(writer, sheet_name="Полный текст", index=False)
            sheet_written = True
        else:
            df_empty = pd.DataFrame({"Текст": ["(текст не распознан)"]})
            df_empty.to_excel(writer, sheet_name="Результат", index=False)
            sheet_written = True

    logger.info(f"Экспорт в Excel завершён: {output_path}")
    return output_path


def export_to_word(text: str, tables: List[Dict], output_path: str, structure: List[Dict] = None) -> str:
    """
    Экспорт распознанного текста и таблиц в Word (.docx).
    
    Если передана structure (список блоков в порядке документа),
    то рендерит блоки в правильном порядке: текст → таблица → текст → ...
    Иначе использует старый порядок: сначала таблицы, потом текст.
    
    Args:
        text: распознанный текст (вне таблиц)
        tables: список таблиц
        output_path: путь для сохранения .docx файла
        structure: опциональный список блоков структуры документа
    
    Returns:
        Путь к сохранённому файлу
    """
    from docx import Document
    from docx.shared import Inches, Pt, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn

    document = Document()

    # Настройка ориентации и отступов страницы
    for section in document.sections:
        if tables:
            # Альбомная ориентация, если есть таблицы
            section.orientation = 1  # WD_ORIENT.LANDSCAPE
            # Меняем ширину и высоту местами
            section.page_width = Cm(29.7)
            section.page_height = Cm(21.0)
        section.left_margin = Cm(2.0)
        section.right_margin = Cm(2.0)

    # Заголовок документа
    title = document.add_heading("Распознанный текст и таблицы", level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Счётчик для заголовков таблиц
    table_counter = 0

    if structure:
        # --- Рендерим блоки в порядке структуры документа ---
        for block in structure:
            block_type = block.get("type", "")
            
            if block_type == "text":
                content = block.get("content", "").strip()
                if not content:
                    continue
                for line in content.split("\n"):
                    stripped = line.strip()
                    if stripped:
                        p = document.add_paragraph(stripped)
                        pf = p.paragraph_format
                        pf.left_indent = Cm(0.5)
                        pf.right_indent = Cm(0.5)
                        pf.space_after = Pt(6)
                        pf.space_before = Pt(2)
                        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            
            elif block_type == "table":
                table_idx = block.get("table_index", table_counter)
                if table_idx < len(tables):
                    table_counter += 1
                    _add_table_to_document(document, tables[table_idx], table_counter)
    else:
        # --- Старый порядок (без структуры): сначала таблицы, потом текст ---
        if tables:
            for i, table in enumerate(tables):
                _add_table_to_document(document, table, i + 1)

        if text and text.strip():
            heading = document.add_heading("Распознанный текст", level=2)
            for line in text.split("\n"):
                stripped = line.strip()
                if stripped:
                    p = document.add_paragraph(stripped)
                    pf = p.paragraph_format
                    pf.left_indent = Cm(0.5)
                    pf.right_indent = Cm(0.5)
                    pf.space_after = Pt(6)
                    pf.space_before = Pt(2)
                    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    document.save(output_path)
    logger.info(f"Экспорт в Word завершён: {output_path}")
    return output_path


def _add_table_to_document(document, table_data: Dict, table_number: int):
    """Добавляет таблицу в Word-документ."""
    from docx.shared import Pt, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    headers = table_data.get("headers", [])
    rows = table_data.get("rows", [])

    if not headers or not rows:
        return

    # Заголовок таблицы
    heading = document.add_heading(f"Таблица {table_number}", level=2)

    # Создаём Word-таблицу
    num_cols = len(headers)
    num_rows = 1 + len(rows)
    word_table = document.add_table(rows=num_rows, cols=num_cols)
    word_table.style = "Table Grid"
    word_table.autofit = True

    # Заголовки (жирным)
    header_row = word_table.rows[0]
    for j, header in enumerate(headers):
        cell = header_row.cells[j]
        cell.text = header
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True

    # Данные
    for r_idx, row in enumerate(rows):
        word_row = word_table.rows[r_idx + 1]
        aligned = (row + [""] * num_cols)[:num_cols]
        for c_idx, cell_text in enumerate(aligned):
            word_row.cells[c_idx].text = cell_text

    document.add_paragraph()  # отступ после таблицы


# ============================================================
# Flask Routes
# ============================================================

@app.route("/")
def index():
    """Главная страница."""
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    """Статус сервера."""
    yandex_ok = yandex_configured()
    gpt_ok = gpt_configured()
    ready = yandex_ok and gpt_ok

    return jsonify({
        "status": "ok",
        "ready": ready,
        "engine": "yandex_gpt",
        "engine_name": "Yandex OCR + GPT",
    })


@app.route("/api/ocr", methods=["POST"])
def ocr_image():
    """
    API endpoint для OCR-распознавания одного загруженного изображения.
    
    Принимает: multipart/form-data с файлом изображения (поле "image")
    Возвращает: JSON с распознанным текстом и таблицами
    """
    if "image" not in request.files:
        return jsonify({"error": "Файл изображения не найден"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Файл не выбран"}), 400

    # Проверка расширения
    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_extensions:
        return jsonify({
            "error": f"Неподдерживаемый формат: {ext}. "
                     f"Разрешены: {', '.join(allowed_extensions)}"
        }), 400

    # Сохраняем файл
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_filename = f"{timestamp}_{file.filename}"
    upload_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_filename)
    file.save(upload_path)
    logger.info(f"Файл сохранён: {upload_path}")

    try:
        result = _process_single_image(upload_path, file.filename, timestamp)

        # Экспорт в Excel и Word
        text = result.get("text", "")
        tables = result.get("tables", [])
        result_filename = f"{timestamp}_result.xlsx"
        result_path = os.path.join(app.config["RESULT_FOLDER"], result_filename)
        export_to_excel(text, tables, result_path)

        word_filename = f"{timestamp}_result.docx"
        word_path = os.path.join(app.config["RESULT_FOLDER"], word_filename)
        structure = result.get("structure")
        export_to_word(text, tables, word_path, structure=structure)

        result["excel_url"] = f"/api/download/{result_filename}"
        result["word_url"] = f"/api/download_word/{word_filename}"

        return jsonify(result)

    except Exception as e:
        logger.error(f"Ошибка OCR: {e}", exc_info=True)
        return jsonify({"error": f"Ошибка обработки: {str(e)}"}), 500


@app.route("/api/ocr/batch", methods=["POST"])
def ocr_images_batch():
    """
    API endpoint для пакетного OCR-распознавания нескольких изображений.
    
    Принимает: multipart/form-data с несколькими файлами (поле "images")
    Возвращает: JSON с массивом результатов по каждому файлу + объединённые данные
    """
    if "images" not in request.files:
        return jsonify({"error": "Файлы изображений не найдены"}), 400

    files = request.files.getlist("images")
    if not files or len(files) == 0:
        return jsonify({"error": "Файлы не выбраны"}), 400

    # Фильтруем пустые имена
    files = [f for f in files if f.filename]

    if len(files) == 0:
        return jsonify({"error": "Нет файлов с корректными именами"}), 400

    # Проверка расширений
    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    for f in files:
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in allowed_extensions:
            return jsonify({
                "error": f"Неподдерживаемый формат: {ext} у файла '{f.filename}'. "
                         f"Разрешены: {', '.join(allowed_extensions)}"
            }), 400

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = []
    all_text_parts = []
    all_tables = []
    errors = []

    logger.info(f"Пакетная обработка: {len(files)} файлов")

    for idx, file in enumerate(files):
        safe_filename = f"{timestamp}_{idx:02d}_{file.filename}"
        upload_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_filename)
        file.save(upload_path)
        logger.info(f"[{idx+1}/{len(files)}] Файл сохранён: {upload_path}")

        try:
            file_result = _process_single_image(upload_path, file.filename, timestamp)
            results.append(file_result)
            all_text_parts.append(f"=== {file.filename} ===\n{file_result.get('text', '')}")
            all_tables.extend(file_result.get("tables", []))
        except Exception as e:
            logger.error(f"[{idx+1}/{len(files)}] Ошибка обработки {file.filename}: {e}", exc_info=True)
            errors.append({"filename": file.filename, "error": str(e)})
            results.append({
                "success": False,
                "filename": file.filename,
                "error": str(e),
                "text": "",
                "tables": [],
                "stats": {"text_length": 0, "lines_count": 0, "tables_count": 0},
            })

    # Объединённый текст
    combined_text = "\n\n".join(all_text_parts)

    # Экспорт объединённых результатов
    result_filename = f"{timestamp}_batch_result.xlsx"
    result_path = os.path.join(app.config["RESULT_FOLDER"], result_filename)
    export_to_excel(combined_text, all_tables, result_path)

    word_filename = f"{timestamp}_batch_result.docx"
    word_path = os.path.join(app.config["RESULT_FOLDER"], word_filename)
    export_to_word(combined_text, all_tables, word_path)

    response = {
        "success": True,
        "engine": "yandex_gpt",
        "batch": True,
        "total_files": len(files),
        "processed": len(results) - len(errors),
        "errors": len(errors),
        "results": results,
        "combined_text": combined_text,
        "combined_tables": all_tables,
        "stats": {
            "text_length": len(combined_text),
            "lines_count": len([l for l in combined_text.split("\n") if l.strip()]),
            "tables_count": len(all_tables),
            "files_count": len(files),
        },
        "excel_url": f"/api/download/{result_filename}",
        "word_url": f"/api/download_word/{word_filename}",
    }

    logger.info(f"Пакетная обработка завершена: {len(results)} файлов, {len(errors)} ошибок")
    return jsonify(response)


def _remove_table_text_from_full(full_text: str, tables: List[Dict]) -> str:
    """
    Удаляет из полного текста строки, которые уже вошли в таблицы.
    
    Проходит по всем ячейкам всех таблиц, собирает уникальные строки
    и удаляет их из полного текста. Остаётся только текст, который
    не попал ни в одну таблицу.
    
    Args:
        full_text: полный распознанный текст
        tables: список таблиц
    
    Returns:
        Текст без строк, которые уже есть в таблицах
    """
    if not tables or not full_text:
        return full_text

    # Собираем все строки из таблиц в один набор
    table_lines = set()
    for table in tables:
        headers = table.get("headers", [])
        rows = table.get("rows", [])
        for h in headers:
            if h and h.strip():
                table_lines.add(h.strip().lower())
        for row in rows:
            for cell in row:
                if cell and cell.strip():
                    table_lines.add(cell.strip().lower())

    # Фильтруем строки полного текста
    result_lines = []
    for line in full_text.split("\n"):
        stripped = line.strip()
        if stripped and stripped.lower() in table_lines:
            continue  # эта строка уже в таблице — пропускаем
        result_lines.append(line)

    return "\n".join(result_lines).strip()


def _process_single_image(upload_path: str, original_filename: str, timestamp: str) -> dict:
    """
    Обработка одного изображения через Yandex OCR + Yandex GPT.
    
    Yandex GPT теперь возвращает структуру документа с порядком блоков
    (текст → таблица → текст → ...), что позволяет восстановить исходную
    структуру документа.
    
    Args:
        upload_path: путь к сохранённому файлу
        original_filename: оригинальное имя файла
        timestamp: временная метка для экспорта
    
    Returns:
        dict с результатами распознавания
    """
    if not yandex_configured():
        raise RuntimeError("Yandex OCR не настроен. Проверьте yandex_config.json")
    if not gpt_configured():
        raise RuntimeError("Yandex GPT не настроен. Проверьте yandex_gpt_config.json")

    logger.info("Запуск Yandex OCR + GPT для таблиц...")

    # Шаг 1: Yandex OCR распознаёт текст
    text = recognize_text_yandex(upload_path)
    if text:
        logger.info(f"Yandex OCR успешен: {len(text)} символов")
    else:
        logger.warning("Yandex OCR не дал результата")
        text = ""

    # Шаг 2: Yandex GPT анализирует текст и восстанавливает структуру документа
    structure = []
    tables = []
    text_without_tables = text.strip() if text else ""
    
    if text:
        logger.info("Запуск Yandex GPT для анализа структуры документа...")
        gpt_result = analyze_tables_with_gpt(text)
        
        # GPT может вернуть dict со структурой или список таблиц (старый формат)
        if isinstance(gpt_result, dict):
            structure = gpt_result.get("structure", [])
            tables = gpt_result.get("tables", [])
            text_without_tables = gpt_result.get("text", "")
            logger.info(f"Yandex GPT: обнаружено {len(tables)} таблиц, "
                       f"{len(structure)} блоков структуры")
        elif isinstance(gpt_result, list):
            # Старый формат — только таблицы
            tables = gpt_result
            text_without_tables = _remove_table_text_from_full(text, tables)
            # Строим структуру: текст, потом все таблицы
            structure = []
            if text_without_tables.strip():
                structure.append({"type": "text", "content": text_without_tables.strip()})
            for i in range(len(tables)):
                structure.append({"type": "table", "table_index": i})
            logger.info(f"Yandex GPT (старый формат): {len(tables)} таблиц")

    return {
        "success": True,
        "filename": original_filename,
        "text": text_without_tables,
        "tables": tables,
        "structure": structure,
        "stats": {
            "text_length": len(text_without_tables),
            "lines_count": len([l for l in text_without_tables.split("\n") if l.strip()]),
            "tables_count": len(tables),
        },
    }


@app.route("/api/download/<filename>")
def download_result(filename):
    """Скачивание результата Excel."""
    return send_from_directory(
        app.config["RESULT_FOLDER"],
        filename,
        as_attachment=True,
        download_name=filename,
    )


@app.route("/api/download_word/<filename>")
def download_word(filename):
    """Скачивание результата в Word."""
    return send_from_directory(
        app.config["RESULT_FOLDER"],
        filename,
        as_attachment=True,
        download_name=filename,
    )


@app.route("/api/preview/<filename>")
def preview_image(filename):
    """Просмотр загруженного изображения."""
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


# ============================================================
# Запуск
# ============================================================
if __name__ == "__main__":
    port = 5050

    # Информация о доступных движках
    yandex_ok = yandex_configured()
    google_ok = google_configured()
    gpt_ok = gpt_configured()

    print(f"\n{'='*60}")
    print(f"  Photo OCR App")
    print(f"  http://localhost:{port}")
    print(f"{'='*60}")
    print(f"  Available OCR engines:")
    print(f"    Yandex OCR:      [{'OK' if yandex_ok else 'NO'}] configured")
    print(f"    Yandex GPT:      [{'OK' if gpt_ok else 'NO'}] configured (tables)")
    print(f"    Google Doc AI:   [{'OK' if google_ok else 'NO'}] configured")
    print(f"{'='*60}\n")

    app.run(host="0.0.0.0", port=port, debug=True)