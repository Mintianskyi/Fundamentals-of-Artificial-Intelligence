from llm_helper import ask_llm, save_report

SOURCE_TEXT = """
Реляційні бази даних зберігають дані у вигляді таблиць із рядками та стовпцями.
Зв'язки між таблицями задаються через первинні та зовнішні ключі. Цілісність даних
підтримується за допомогою обмежень (constraints) і транзакцій за принципом ACID:
атомарність, узгодженість, ізольованість і довговічність. Для вибірки та зміни
даних використовується мова SQL.
"""


def run() -> None:
    single_prompt = (
        "Склади 2 тестові запитання з 4 варіантами відповіді та вкажи правильну "
        f"відповідь на основі тексту:\n{SOURCE_TEXT}"
    )
    single_result = ask_llm(single_prompt, temperature=0.4)

    concepts = ask_llm(
        f"Крок 1. Визнач основні поняття тексту (короткий список):\n{SOURCE_TEXT}",
        temperature=0.2,
    )
    facts = ask_llm(
        f"Крок 2. На основі понять виділи ключові факти з тексту:\nПоняття:\n{concepts}\n\nТекст:\n{SOURCE_TEXT}",
        temperature=0.2,
    )
    questions = ask_llm(
        f"Крок 3. Сформуй 2 чіткі тестові запитання за цими фактами:\n{facts}",
        temperature=0.3,
    )
    options = ask_llm(
        f"Крок 4. Для кожного запитання сформуй по 4 варіанти відповіді (A, B, C, D):\n{questions}",
        temperature=0.3,
    )
    answers = ask_llm(
        f"Крок 5. Визнач і коротко обґрунтуй правильну відповідь для кожного питання:\nПитання:\n{questions}\nВаріанти:\n{options}",
        temperature=0.2,
    )

    decomposed_result = (
        f"[1. Поняття]\n{concepts}\n\n"
        f"[2. Факти]\n{facts}\n\n"
        f"[3. Запитання]\n{questions}\n\n"
        f"[4. Варіанти]\n{options}\n\n"
        f"[5. Правильні відповіді]\n{answers}"
    )

    lines = [
        "ЗАВДАННЯ 2: ДЕКОМПОЗИЦІЯ ЗАДАЧІ",
        "\nВиконання одним запитом",
        single_result,
        "\nВиконання покроково (декомпозиція)",
        decomposed_result,
    ]
    print("\n".join(lines))
    save_report("result_zav2.txt", lines)


if __name__ == "__main__":
    run()