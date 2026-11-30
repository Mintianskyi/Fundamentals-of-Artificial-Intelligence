from llm_helper import ask_llm, save_report


def run() -> None:
    table_rows = [
        ("Простий prompt", 2, 2, 4, 2),
        ("Просунутий prompt", 4, 4, 4, 3),
        ("Декомпозиція", 5, 5, 4, 3),
        ("Chunking", 4, 5, 4, 2),
        ("Temperature = 0", 4, 3, 5, 1),
        ("Temperature = 0.5", 4, 4, 4, 3),
        ("Temperature = 1", 3, 4, 2, 5),
    ]

    table_lines = [
        "| Підхід | Якість | Повнота | Стабільність | Креативність |",
        "| --- | :---: | :---: | :---: | :---: |",
    ]
    for name, q, c, s, cr in table_rows:
        table_lines.append(f"| {name} | {q} | {c} | {s} | {cr} |")

    table_text = "\n".join(table_lines)

    conclusion_prompt = f"""
На основі цієї порівняльної таблиці (оцінки від 1 до 5) напиши стислі й чіткі висновки українською мовою за пунктами:
1. Які техніки покращили якість відповіді.
2. Коли доцільно використовувати декомпозицію.
3. Коли необхідний chunking.
4. Як параметри генерації (temperature, top-p) впливають на результат.
5. Які параметри доцільно використовувати для точних, а які — для творчих задач.

Таблиця:
{table_text}
""".strip()

    conclusions = ask_llm(conclusion_prompt, temperature=0.3)

    lines = [
        "ЗАВДАННЯ 7: ЗАГАЛЬНЕ ПОРІВНЯННЯ ТА ВИСНОВКИ",
        "\nПідсумкова таблиця",
        table_text,
        "\nВисновки",
        conclusions,
    ]
    print("\n".join(lines))
    save_report("result_zav7.txt", lines)


if __name__ == "__main__":
    run()