# yandex_gpt_tables.py
"""Модуль для анализа таблиц из распознанного текста через Yandex GPT.

После того как Yandex Vision OCR распознал текст, этот модуль отправляет
текст в Yandex GPT, который определяет табличные структуры и возвращает
их в структурированном JSON-виде.

Требуется:
1. API-ключ Yandex Cloud с доступом к YandexGPT
2. Model URI (например, gpt://folder-id/yandexgpt/latest)

Настройки в yandex_gpt_config.json:
{
    "base_url": "https://llm.api.cloud.yandex.net/foundationModels/v1",
    "model": "gpt://.../yandexgpt/latest",
    "api_key": "..."
}
"""

import os
import json
import logging
import re
from pathlib import Path
from typing import List, Dict, Optional, Union

import requests

logger = logging.getLogger(__name__)

# Путь к файлу конфигурации
CONFIG_PATH = str(Path(__file__).parent / "yandex_gpt_config.json")


def load_config() -> dict:
    """Загружает настройки Yandex GPT из JSON-файла или переменных окружения."""
    # Приоритет: переменные окружения > JSON-файл
    env_api_key = os.environ.get("YANDEX_GPT_API_KEY", "")
    env_model = os.environ.get("YANDEX_GPT_MODEL_URI", "")
    env_base_url = os.environ.get("YANDEX_GPT_BASE_URL", "")

    if env_api_key and env_model:
        return {
            "api_key": env_api_key,
            "model": env_model,
            "base_url": env_base_url or "https://llm.api.cloud.yandex.net/foundationModels/v1",
        }

    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Ошибка загрузки yandex_gpt_config.json: {e}")
    return {"base_url": "", "model": "", "api_key": ""}


def is_configured() -> bool:
    """Проверяет, настроен ли Yandex GPT."""
    cfg = load_config()
    return bool(cfg.get("api_key") and cfg.get("model"))


def analyze_tables_with_gpt(text: str) -> Dict:
    """
    Анализирует распознанный текст через Yandex GPT и извлекает структуру документа.

    GPT получает промпт с задачей найти табличные данные в тексте,
    восстановить структуру документа (порядок текстовых блоков и таблиц)
    и вернуть всё в структурированном JSON-формате.

    Если первый промпт не дал результатов (0 таблиц), используется
    запасной промпт с другим подходом.

    Args:
        text: распознанный текст из Yandex OCR

    Returns:
        Dict с полями:
            "structure": список блоков в порядке документа:
                [{"type": "text", "content": "..."}, {"type": "table", "table_index": 0}, ...]
            "tables": список таблиц [{"headers": [...], "rows": [[...], ...]}, ...]
            "text": текст вне таблиц (для обратной совместимости)
    """
    result = {
        "structure": [],
        "tables": [],
        "text": text.strip() if text else "",
    }

    if not text or not text.strip():
        return result

    cfg = load_config()
    api_key = cfg.get("api_key", "")
    model_uri = cfg.get("model", "")
    base_url = cfg.get("base_url", "https://llm.api.cloud.yandex.net/foundationModels/v1")

    if not api_key or not model_uri:
        logger.warning("Yandex GPT не настроен: нет API-ключа или model URI")
        return result

    # --- Первый проход: основной промпт ---
    prompt = _build_table_prompt(text)

    logger.info(f"Yandex GPT: отправка запроса ({len(text)} символов текста)...")

    try:
        result_json = _call_yandex_gpt(api_key, model_uri, base_url, prompt)
        if result_json:
            parsed = _parse_gpt_response(result_json)
            if parsed and isinstance(parsed, dict):
                result["structure"] = parsed.get("structure", [])
                result["tables"] = parsed.get("tables", [])
                result["text"] = parsed.get("text", result["text"])
                logger.info(f"Yandex GPT: обнаружено {len(result['tables'])} таблиц, "
                           f"{len(result['structure'])} блоков структуры")
                if len(result['tables']) == 0:
                    # Не возвращаем результат — пробуем fallback
                    pass
                else:
                    return result
            elif parsed and isinstance(parsed, list) and len(parsed) > 0:
                # Старый формат (только таблицы) — создаём структуру
                result["tables"] = parsed
                result["structure"] = _build_structure_from_tables(text, parsed)
                result["text"] = _remove_table_text_from_full(text, parsed)
                logger.info(f"Yandex GPT (старый формат): {len(parsed)} таблиц")
                return result
            else:
                logger.warning(f"Yandex GPT: парсинг не дал результата. parsed={parsed}")
        else:
            logger.warning("Yandex GPT: не удалось получить ответ")
    except Exception as e:
        logger.error(f"Yandex GPT: ошибка первого прохода: {e}", exc_info=True)

    # --- Второй проход: запасной промпт (если первый не нашёл таблицы) ---
    logger.info("Yandex GPT: первый проход не дал таблиц, пробуем запасной промпт...")
    fallback_prompt = _build_fallback_prompt(text)

    try:
        result_json = _call_yandex_gpt(api_key, model_uri, base_url, fallback_prompt)
        if not result_json:
            logger.warning("Yandex GPT: запасной промпт тоже не дал ответа")
            return result

        parsed = _parse_gpt_response(result_json)
        if parsed and isinstance(parsed, dict):
            result["structure"] = parsed.get("structure", [])
            result["tables"] = parsed.get("tables", [])
            result["text"] = parsed.get("text", result["text"])
            logger.info(f"Yandex GPT (запасной): {len(result['tables'])} таблиц, {len(result['structure'])} блоков")
        elif parsed and isinstance(parsed, list):
            result["tables"] = parsed
            result["structure"] = _build_structure_from_tables(text, parsed)
            result["text"] = _remove_table_text_from_full(text, parsed)
            logger.info(f"Yandex GPT (запасной): {len(parsed)} таблиц")
        else:
            logger.warning(f"Yandex GPT (запасной): парсинг не дал результата. parsed={parsed}")

        if len(result['tables']) > 0:
            return result
        # Если таблиц всё ещё нет — пробуем агрессивный промпт
        logger.info("Yandex GPT: запасной промпт не дал таблиц, пробуем агрессивный промпт...")

    except Exception as e:
        logger.error(f"Yandex GPT: ошибка запасного прохода: {e}", exc_info=True)

    # --- Третий проход: агрессивный промпт (если первые два не нашли таблицы) ---
    aggressive_prompt = _build_aggressive_prompt(text)
    try:
        result_json = _call_yandex_gpt(api_key, model_uri, base_url, aggressive_prompt)
        if not result_json:
            logger.warning("Yandex GPT: агрессивный промпт не дал ответа")
            return result

        parsed = _parse_gpt_response(result_json)
        if parsed and isinstance(parsed, dict):
            result["structure"] = parsed.get("structure", [])
            result["tables"] = parsed.get("tables", [])
            result["text"] = parsed.get("text", result["text"])
            logger.info(f"Yandex GPT (агрессивный): {len(result['tables'])} таблиц, {len(result['structure'])} блоков")
        elif parsed and isinstance(parsed, list):
            result["tables"] = parsed
            result["structure"] = _build_structure_from_tables(text, parsed)
            result["text"] = _remove_table_text_from_full(text, parsed)
            logger.info(f"Yandex GPT (агрессивный): {len(parsed)} таблиц")
        else:
            logger.warning(f"Yandex GPT (агрессивный): парсинг не дал результата. parsed={parsed}")

        return result

    except Exception as e:
        logger.error(f"Yandex GPT: ошибка агрессивного прохода: {e}", exc_info=True)
        return result


def _build_structure_from_tables(full_text: str, tables: List[Dict]) -> List[Dict]:
    """
    Создаёт структуру документа из плоского текста и списка таблиц
    (для обратной совместимости со старым форматом ответа GPT).
    
    Текст до первой таблицы → text, потом table, потом текст между таблицами, и т.д.
    """
    structure = []
    if not tables:
        if full_text.strip():
            structure.append({"type": "text", "content": full_text.strip()})
        return structure

    # Удаляем строки таблиц из текста
    text_without_tables = _remove_table_text_from_full(full_text, tables)
    
    # Разбиваем текст на блоки по позициям таблиц
    # (упрощённо: текст целиком, потом все таблицы)
    if text_without_tables.strip():
        structure.append({"type": "text", "content": text_without_tables.strip()})
    for i in range(len(tables)):
        structure.append({"type": "table", "table_index": i})
    
    return structure


def _remove_table_text_from_full(full_text: str, tables: List[Dict]) -> str:
    """
    Удаляет из полного текста строки, которые уже вошли в таблицы.
    """
    if not tables or not full_text:
        return full_text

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

    result_lines = []
    for line in full_text.split("\n"):
        stripped = line.strip()
        if stripped and stripped.lower() in table_lines:
            continue
        result_lines.append(line)

    return "\n".join(result_lines).strip()


def _build_table_prompt(text: str) -> str:
    """
    Формирует универсальный промпт для Yandex GPT с few-shot примерами.

    Промпт просит GPT проанализировать текст, восстановить структуру документа
    (порядок текстовых блоков и таблиц) и вернуть всё в строгом JSON-формате.
    GPT сам определяет структуру таблицы и названия колонок на основе содержимого текста.

    ВАЖНО: Весь текст, который находится внутри таблицы (в ячейках),
    должен оставаться ТОЛЬКО в таблице. Не нужно дублировать его
    в отдельном текстовом поле.
    """
    # Ограничиваем текст до 12000 символов (контекст Yandex GPT)
    max_chars = 12000
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n...(текст обрезан)"

    prompt = f"""Ты — универсальный анализатор структуры документов. Проанализируй следующий текст,
который был получен после OCR-распознавания фотографии документа.

Твоя задача — восстановить ПОЛНУЮ СТРУКТУРУ документа в том порядке,
в котором элементы идут в исходном документе.

Алгоритм работы:
1. Прочитай весь текст от начала до конца
2. Определи, где заканчивается текст и начинается таблица
3. Определи, где заканчивается таблица и снова идёт текст
4. Сохрани ИСХОДНЫЙ ПОРЯДОК: текст → таблица → текст → таблица → ...

Для таблиц:
- Найди строки, которые можно сгруппировать в таблицу с колонками
- Восстанови структуру таблицы даже если OCR исказил данные
- Названия колонок определи САМ из текста
- Если для колонки нет данных — ставь пустую строку ""
- ВАЖНО: Весь текст из таблицы остаётся ТОЛЬКО в таблице, не дублируй его

Формат ответа (строго JSON, без пояснений):
{{
  "structure": [
    {{"type": "text", "content": "Текст до таблицы..."}},
    {{"type": "table", "table_index": 0}},
    {{"type": "text", "content": "Текст между таблицами..."}},
    {{"type": "table", "table_index": 1}},
    {{"type": "text", "content": "Текст после таблиц..."}}
  ],
  "tables": [
    {{
      "headers": ["Колонка 1", "Колонка 2"],
      "rows": [
        ["значение1", "значение2"],
        ["значение1", "значение2"]
      ]
    }}
  ]
}}

=== ПРИМЕРЫ ===

Пример 1: Текст, потом таблица, потом текст
Входной текст:
"Акт приёма-передачи №45 от 15.03.2024
Передано следующее оборудование:
Наименование Зав.номер Состояние
Станок фрезерный Ф-127 Исправен
Компрессор К-045 Требует ремонта
Дрель электрическая Д-312 Исправен
Оборудование передано в удовлетворительном состоянии."

Ожидаемый JSON:
{{
  "structure": [
    {{"type": "text", "content": "Акт приёма-передачи №45 от 15.03.2024\\nПередано следующее оборудование:"}},
    {{"type": "table", "table_index": 0}},
    {{"type": "text", "content": "Оборудование передано в удовлетворительном состоянии."}}
  ],
  "tables": [
    {{
      "headers": ["Наименование", "Зав.номер", "Состояние"],
      "rows": [
        ["Станок фрезерный", "Ф-127", "Исправен"],
        ["Компрессор", "К-045", "Требует ремонта"],
        ["Дрель электрическая", "Д-312", "Исправен"]
      ]
    }}
  ]
}}

Пример 2: Только таблица (без текста вокруг)
Входной текст:
"Наименование Кол-во Цена Сумма
Кирпич красный 500 12.50 6250.00
Песок строительный 2 м3 850.00 1700.00
Цемент М500 10 меш 450.00 4500.00"

Ожидаемый JSON:
{{
  "structure": [
    {{"type": "table", "table_index": 0}}
  ],
  "tables": [
    {{
      "headers": ["Наименование", "Кол-во", "Цена", "Сумма"],
      "rows": [
        ["Кирпич красный", "500", "12.50", "6250.00"],
        ["Песок строительный", "2 м3", "850.00", "1700.00"],
        ["Цемент М500", "10 меш", "450.00", "4500.00"]
      ]
    }}
  ]
}}

Пример 3: Искажённый OCR (разорванные строки таблицы)
Входной текст:
"Список сотрудников
ФИО
Должность
Оклад
Иванов Иван
Инженер
45000
Петрова Анна
Бухгалтер
52000
Сидоров Пётр
Менеджер
48000
Всего сотрудников: 3"

Ожидаемый JSON:
{{
  "structure": [
    {{"type": "text", "content": "Список сотрудников"}},
    {{"type": "table", "table_index": 0}},
    {{"type": "text", "content": "Всего сотрудников: 3"}}
  ],
  "tables": [
    {{
      "headers": ["ФИО", "Должность", "Оклад"],
      "rows": [
        ["Иванов Иван", "Инженер", "45000"],
        ["Петрова Анна", "Бухгалтер", "52000"],
        ["Сидоров Пётр", "Менеджер", "48000"]
      ]
    }}
  ]
}}

=== КОНЕЦ ПРИМЕРОВ ===

Правила:
- structure — это ПОСЛЕДОВАТЕЛЬНОСТЬ блоков в том порядке, как в документе
- Для type="text" в content запиши текст этого блока (без строк таблицы)
- Для type="table" укажи table_index — индекс таблицы из массива tables
- Если таблиц несколько, все они должны быть в массиве tables
- Если таблиц нет, верни structure с одним текстовым блоком и пустой tables: []
- Не добавляй никакого текста кроме JSON
- Сохраняй числа как строки (в кавычках)
- Пустые ячейки оставляй как пустые строки ""
- Старайся восстановить структуру таблицы даже если данные перемешаны
- Если видишь, что одна строка таблицы разорвана по тексту — соедини её
- НЕ извлекай текст из таблицы наружу — весь табличный текст остаётся в таблице
- Названия колонок бери ИЗ ТЕКСТА, не придумывай их
- Строки таблицы должны идти В ТОМ ЖЕ ПОРЯДКЕ, что и в исходном тексте
- Если в тексте есть заголовки, даты, подписи, примечания — они НЕ входят в таблицу,
  если только не являются частью табличной структуры

Текст для анализа:
---
{text}
---
JSON:"""

    return prompt


def _build_fallback_prompt(text: str) -> str:
    """
    Запасной промпт для Yandex GPT, если основной не нашёл таблиц.
    Использует другой подход — просит найти повторяющиеся паттерны
    и структуры в тексте, даже если они неочевидны.
    """
    max_chars = 12000
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n...(текст обрезан)"

    prompt = f"""Ты — детектив по поиску таблиц в испорченном OCR-тексте.

Дан текст, полученный после OCR-распознавания документа. OCR мог разорвать
строки таблицы на отдельные фрагменты, потерять разделители колонок,
перепутать порядок. Твоя задача — восстановить таблицу из этого "пазла".

АЛГОРИТМ ПОИСКА ТАБЛИЦЫ:
1. Найди в тексте ПОВТОРЯЮЩИЕСЯ ПАТТЕРНЫ — группы строк, где:
   - Каждая группа содержит однотипные данные (название + число + единица измерения и т.п.)
   - Есть строка-заголовок, описывающая колонки
   - Данные идут блоками по N строк (например, 3 строки на одну запись)
2. Если строки таблицы разорваны — СОБЕРИ ИХ: каждая группа последовательных
   строк, относящихся к одной записи, должна стать одной строкой таблицы
3. Определи названия колонок ИЗ ТЕКСТА (заголовки могут быть в начале таблицы)

ПРИЗНАКИ ТАБЛИЦЫ (даже в испорченном OCR):
- Повторяющиеся паттерны: число-слово-число, дата-текст-число
- Строки, где каждый фрагмент отделён пробелом или табуляцией
- Группы строк одинаковой структуры (например: "что-то: число единица")
- Вертикальные списки с парами "параметр: значение"
- Текст, где после заголовка идут несколько однотипных записей
- Если видишь "0, 1 кг", "2%" и т.п. — это могут быть ячейки таблицы

ВАЖНО:
- Если видишь, что одна строка таблицы разорвана на несколько строк OCR —
  СОЕДИНИ ИХ в одну строку таблицы
- Названия колонок определи САМ на основе содержимого
- Весь текст из таблицы остаётся ТОЛЬКО в таблице
- Если совсем нет таблицы — верни пустой массив []

ПРИМЕР: Разорванная OCR таблица
Вход:
"Наименование
Количество
Цена
Кирпич красный
500 шт
12.50
Песок строительный
2 м3
850.00"

Ожидаемый JSON:
[
  {{
    "headers": ["Наименование", "Количество", "Цена"],
    "rows": [
      ["Кирпич красный", "500 шт", "12.50"],
      ["Песок строительный", "2 м3", "850.00"]
    ]
  }}
]

Верни JSON-массив таблиц. Если таблиц нет, верни [].

Текст:
---
{text}
---
JSON:"""

    return prompt


def _build_aggressive_prompt(text: str) -> str:
    """
    Третий, самый агрессивный промпт для Yandex GPT, когда первые два не нашли таблиц.
    
    Этот промпт использует кардинально другой подход: он просит GPT найти
    повторяющиеся паттерны в разорванном OCR-тексте и "склеить" строки таблицы.
    Содержит универсальный пример, не привязанный к конкретному числу колонок.
    """
    max_chars = 12000
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n...(текст обрезан)"

    prompt = f"""Ты — ИИ, который восстанавливает таблицы из сильно испорченного OCR-текста.

Дан текст, где OCR разорвал строки таблицы на отдельные фрагменты.
Твоя задача — найти таблицу и восстановить её структуру.

ВАЖНЕЙШЕЕ ПРАВИЛО: Каждая строка таблицы может быть разорвана на НЕСКОЛЬКО
последовательных строк текста. Ты должен "склеить" их обратно в одну строку таблицы.

АЛГОРИТМ:
1. Найди в тексте ПОВТОРЯЮЩИЕСЯ ГРУППЫ строк — каждая группа это одна строка таблицы
2. Определи, сколько строк в одной группе (обычно 2-5 строк на одну запись)
3. "Склей" строки внутри каждой группы в одну строку таблицы
4. Определи заголовки колонок из текста — их количество может быть любым (3, 4, 5, 6, 7, 8 и т.д.)
5. Раздели склеенную строку на ОТДЕЛЬНЫЕ ЯЧЕЙКИ — каждую в свою колонку

ВАЖНО:
- Количество колонок определи САМ по структуре текста
- Каждая колонка должна содержать ТОЛЬКО СВОИ данные
- Если видишь "0, 1 кг" и "2%" и "30 лет" — это РАЗНЫЕ колонки, не склеивай их
- Названия работ, места, объёмы, мощности, нормативы, платы, классы — ВСЁ разные колонки
- НЕ СКЛЕИВАЙ разные колонки в одну ячейку!

ПРИЗНАКИ ТАБЛИЦЫ:
- Повторяющиеся паттерны: "текст, число, единица измерения, число, единица измерения"
- Группы строк, где первая строка содержит название, а следующие — числовые значения
- Повторяющиеся заголовки или структура через каждые N строк

ПРИМЕР (разорванный OCR, 4 колонки):
Вход:
"Наименование
Единица измерения
Количество
Цена
Товар А
шт
10
500
Товар Б
кг
5
200
Товар В
м
20
150"

Выход:
[
  {{
    "headers": ["Наименование", "Единица измерения", "Количество", "Цена"],
    "rows": [
      ["Товар А", "шт", "10", "500"],
      ["Товар Б", "кг", "5", "200"],
      ["Товар В", "м", "20", "150"]
    ]
  }}
]

ПРАВИЛА:
- Если строки таблицы разорваны — СОЕДИНИ ИХ
- Названия колонок и ИХ КОЛИЧЕСТВО определи САМ из текста
- Количество колонок может быть любым (3, 4, 5, 6, 7, 8 и т.д.)
- Если таблицы нет — верни []
- Верни ТОЛЬКО JSON, без пояснений

Текст:
---
{text}
---
JSON:"""

    return prompt


def _call_yandex_gpt(api_key: str, model_uri: str, base_url: str, prompt: str) -> Optional[str]:
    """
    Отправляет запрос к Yandex GPT и возвращает ответ.

    Args:
        api_key: API-ключ Yandex Cloud
        model_uri: URI модели (gpt://folder-id/yandexgpt/latest)
        base_url: базовый URL API
        prompt: текст промпта

    Returns:
        Текст ответа от GPT или None при ошибке
    """
    url = f"{base_url}/completion"

    payload = {
        "modelUri": model_uri,
        "completionOptions": {
            "stream": False,
            "temperature": 0.1,  # Низкая температура для детерминированного ответа
            "maxTokens": 4000,
        },
        "messages": [
            {
                "role": "system",
                "text": "Ты — полезный ассистент, который анализирует текст и возвращает только JSON.",
            },
            {
                "role": "user",
                "text": prompt,
            },
        ],
    }

    headers = {
        "Authorization": f"Api-Key {api_key}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)

        if response.status_code != 200:
            logger.error(f"Yandex GPT ошибка {response.status_code}: {response.text[:300]}")
            return None

        result = response.json()

        # Извлекаем текст ответа
        alternatives = result.get("result", {}).get("alternatives", [])
        if not alternatives:
            logger.warning("Yandex GPT: пустой ответ")
            return None

        message = alternatives[0].get("message", {})
        text_response = message.get("text", "")

        if not text_response:
            logger.warning("Yandex GPT: пустой текст ответа")
            return None

        logger.info(f"Yandex GPT: получен ответ ({len(text_response)} символов)")
        return text_response

    except requests.exceptions.Timeout:
        logger.error("Yandex GPT: таймаут запроса")
        return None
    except requests.exceptions.ConnectionError as e:
        logger.error(f"Yandex GPT: ошибка соединения: {e}")
        return None
    except Exception as e:
        logger.error(f"Yandex GPT: ошибка: {e}", exc_info=True)
        return None


def _parse_gpt_response(response_text: str) -> Optional[Union[Dict, List[Dict]]]:
    """
    Парсит JSON-ответ от Yandex GPT.

    Поддерживает два формата:
    1. Новый: {"structure": [...], "tables": [...]} — со структурой документа
    2. Старый: [{"headers": [...], "rows": [...]}, ...] — только таблицы

    GPT может вернуть JSON как в чистом виде, так и внутри markdown-блоков ```json ... ```.
    """
    if not response_text:
        logger.warning("_parse_gpt_response: пустой response_text")
        return None

    # Пробуем извлечь JSON из markdown-блока
    json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", response_text)
    if json_match:
        json_str = json_match.group(1).strip()
    else:
        json_str = response_text.strip()

    # Пробуем распарсить JSON
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        # Если не получилось, пробуем найти { или [ в тексте
        try:
            start = json_str.index("{") if "{" in json_str else json_str.index("[")
            end = json_str.rindex("}") + 1 if "}" in json_str else json_str.rindex("]") + 1
            json_str = json_str[start:end]
            data = json.loads(json_str)
        except (ValueError, json.JSONDecodeError) as e:
            logger.warning(f"Yandex GPT: не удалось распарсить JSON: {e}")
            logger.debug(f"Ответ GPT: {response_text[:500]}")
            return None

    # Определяем формат ответа
    if isinstance(data, dict) and "structure" in data:
        # Новый формат: {"structure": [...], "tables": [...]}
        tables = data.get("tables", [])
        valid_tables = _normalize_tables(tables)
        return {
            "structure": data.get("structure", []),
            "tables": valid_tables,
            "text": data.get("text", ""),
        }
    elif isinstance(data, list):
        # Старый формат: [{"headers": [...], "rows": [...]}, ...]
        valid_tables = _normalize_tables(data)
        return valid_tables
    elif isinstance(data, dict) and "tables" in data:
        # Вариант: {"tables": [...], "text": "..."} (без structure)
        tables = data.get("tables", [])
        valid_tables = _normalize_tables(tables)
        return {
            "structure": [],
            "tables": valid_tables,
            "text": data.get("text", ""),
        }
    else:
        # Неизвестный формат — пытаемся извлечь таблицы
        if isinstance(data, dict):
            # Может быть одна таблица
            if "headers" in data and "rows" in data:
                valid_tables = _normalize_tables([data])
                return valid_tables
        logger.warning(f"_parse_gpt_response: неизвестный формат данных: {type(data).__name__}, ключи={list(data.keys()) if isinstance(data, dict) else 'N/A'}")
        return None


def _normalize_tables(tables: List[Dict]) -> List[Dict]:
    """Валидация и нормализация списка таблиц."""
    if not isinstance(tables, list):
        logger.warning(f"_normalize_tables: передан не список, а {type(tables).__name__}")
        return []

    valid_tables = []
    for i, table in enumerate(tables):
        if not isinstance(table, dict):
            logger.warning(f"_normalize_tables: таблица[{i}] не dict, а {type(table).__name__}")
            continue

        headers = table.get("headers", [])
        rows = table.get("rows", [])

        if not headers:
            logger.warning(f"_normalize_tables: таблица[{i}] без headers, пропущена. keys={list(table.keys())}")
            continue
        if not rows:
            logger.warning(f"_normalize_tables: таблица[{i}] без rows, пропущена. headers={headers}")
            continue

        # Нормализуем строки
        max_cols = len(headers)
        normalized_rows = []
        for j, row in enumerate(rows):
            if isinstance(row, list):
                aligned = (row + [""] * max_cols)[:max_cols]
                # Заменяем None на пустую строку
                aligned = [cell if cell is not None else "" for cell in aligned]
                normalized_rows.append(aligned)
            else:
                logger.warning(f"_normalize_tables: таблица[{i}], строка[{j}] не list, а {type(row).__name__}")

        if normalized_rows:
            valid_tables.append({
                "headers": headers,
                "rows": normalized_rows,
            })
        else:
            logger.warning(f"_normalize_tables: таблица[{i}] не прошла нормализацию (0 строк)")

    return valid_tables


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    if not is_configured():
        print("Yandex GPT не настроен. Проверьте yandex_gpt_config.json")
    else:
        print("Yandex GPT настроен. Готов к работе.")

        # Тестовый текст с таблицей
        test_text = """Ведомость учета успеваемости студентов
ФИО            Математика Физика Информатика
Иванов И.И.    5        4      5
Петров П.П.    4        5      4
Сидоров С.С.   3        4      5"""

        print(f"\nТестовый текст:\n{test_text}")
        print("\nАнализ таблиц через Yandex GPT...")

        tables = analyze_tables_with_gpt(test_text)
        if tables:
            print(f"\nНайдено таблиц: {len(tables)}")
            for i, t in enumerate(tables):
                print(f"\nТаблица {i+1}:")
                print(f"  Заголовки: {t['headers']}")
                print(f"  Строк: {len(t['rows'])}")
                for row in t['rows'][:3]:
                    print(f"    {row}")
        else:
            print("Таблиц не найдено")