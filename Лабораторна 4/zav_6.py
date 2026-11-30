from llm_helper import ask_llm, save_report

CREATIVE_PROMPT = (
    "Придумай 3 короткі нестандартні ідеї для студентського навчального проєкту "
    "з використанням штучного інтелекту (по 1 реченню на кожну ідею)."
)


def run() -> None:
    temps = [0.0, 0.5, 1.0]
    top_ps = [0.5, 0.8, 1.0]

    lines = ["ЗАВДАННЯ 6: ДОСЛІДЖЕННЯ TEMPERATURE ТА TOP-P"]

    lines.append("\nЕксперимент з temperature (top_p за замовчуванням)")
    for t in temps:
        res = ask_llm(CREATIVE_PROMPT, temperature=t)
        lines.append(f"\n[temperature = {t}]\n{res}")

    lines.append("\nЕксперимент з top-p (temperature = 0.7)")
    for p in top_ps:
        res = ask_llm(CREATIVE_PROMPT, temperature=0.7, top_p=p)
        lines.append(f"\n[top_p = {p}]\n{res}")

    output = "\n".join(lines)
    print(output)
    save_report("result_zav6.txt", lines)


if __name__ == "__main__":
    run()