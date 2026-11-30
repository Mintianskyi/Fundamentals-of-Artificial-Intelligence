import json
import re
from llm_helper import ask_llm, save_report

TEXT_FOR_JSON = """
Локальні великі мовні моделі запускаються на власному обладнанні користувача,
забезпечують приватність даних і не залежать від зовнішніх лімітів API. Водночас
вони потребують достатнього обсягу оперативної та відеопам'яті й працюють повільніше
на слабких пристроях.
"""


def run() -> None:
    prompt = f"""
Проаналізуй текст і поверни відповідь ВИКЛЮЧНО у форматі валідного JSON (без markdown-блоків ```json і без зайвого тексту).
Структура JSON:
{{
  "topic": "...",
  "key_ideas": ["...", "..."],
  "keywords": ["...", "..."],
  "conclusion": "..."
}}

Текст:
{TEXT_FOR_JSON}
""".strip()

    raw_response = ask_llm(prompt, temperature=0.1)

    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_response.strip(), flags=re.MULTILINE)

    try:
        parsed_data = json.loads(cleaned)
        parsed_status = "JSON валідний, розбір успішний."
        formatted_json = json.dumps(parsed_data, ensure_ascii=False, indent=2)
    except json.JSONDecodeError as err:
        parsed_status = f"Помилка розбору JSON: {err}"
        formatted_json = raw_response

    lines = [
        "ЗАВДАННЯ 4: СТРУКТУРОВАНИЙ ВИВІД (JSON)",
        f"Статус перевірки: {parsed_status}",
        "\nРезультат:",
        formatted_json,
    ]
    print("\n".join(lines))
    save_report("result_zav4.txt", lines)


if __name__ == "__main__":
    run()