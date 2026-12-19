
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "eval" / "quality_config.json"


def load_config():
    """Загружает конфигурацию проекта."""

    with open(CONFIG_PATH, encoding="utf-8-sig") as file:
        return json.load(file)


def validate_input(text):
    """Проверяет корректность входящего обращения."""

    config = load_config()["input_validation"]

    if not isinstance(text, str):
        return False, "Input must be a string"

    text = text.strip()

    if len(text) < config["min_length"]:
        return False, "Input is too short"

    if len(text) > config["max_length"]:
        return False, "Input is too long"

    if config["require_letters"]:
        if not any(char.isalpha() for char in text):
            return False, "Input must contain letters"

    return True, None
