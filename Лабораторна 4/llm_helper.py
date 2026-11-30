import os
import time
from google import genai
from google.genai import types
from google.genai.errors import ServerError
import httpx

API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=API_KEY)

MODEL_ID = "gemini-3.5-flash-lite"


def ask_llm(
    prompt: str,
    system_instruction: str | None = None,
    temperature: float = 0.7,
    top_p: float | None = None,
) -> str:
    config_kwargs = {"temperature": temperature}
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    if top_p is not None:
        config_kwargs["top_p"] = top_p

    config = types.GenerateContentConfig(**config_kwargs)

    max_retries = 5
    delay = 2

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=config,
            )
            return (response.text or "").strip()
        except (ServerError, httpx.HTTPError) as e:
            is_503 = isinstance(e, ServerError) and getattr(e, "code", None) == 503
            is_network_error = isinstance(e, (httpx.HTTPError, ConnectionError))
            if (is_503 or is_network_error) and attempt < max_retries - 1:
                print(f"[Увага] Повторна спроба через {delay} сек ({attempt + 1}/{max_retries})...")
                time.sleep(delay)
                delay *= 2
            else:
                raise


def save_report(filename: str, lines: list[str]) -> None:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, filename)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[OK] Збережено: {file_path}")