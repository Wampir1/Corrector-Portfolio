"""Original editorial articles and deliberate, individually traceable errors."""
from pathlib import Path
import re

FIXTURES = Path(__file__).with_name("fixtures")


def word_count(text):
    return len(re.findall(r"[^\W_]+(?:[-'’][^\W_]+)*", text))


def article(name):
    return (FIXTURES / f"article_{name}.txt").read_text(encoding="utf-8")


AI_ERRORS = {
    "Новая инструкция": ("Новый инструкция", "agreement"),
    "Все участники получили": ("Все участники получила", "agreement"),
    "готовый документ": ("готовая документ", "agreement"),
    "Планирование": ("Планирвоание", "typo"),
    "Опечатки": ("Опечтаки", "typo"),
}

ENGLISH_AI_ERRORS = {
    "The coordinator has prepared": ("The coordinator have prepared", "agreement"),
    "These documents contain": ("These documents contains", "agreement"),
    "Every participant receives": ("Every participant receive", "agreement"),
    "Communication": ("Commmunication", "typo"),
    "necessary": ("neccessary", "typo"),
}


def ai_errors(name):
    return ENGLISH_AI_ERRORS if name == "english" else AI_ERRORS


def with_errors(text, name="formatted"):
    for original, (changed, _) in ai_errors(name).items():
        pattern = r"(?<!\w)" + re.escape(original) + r"(?!\w)"
        assert len(re.findall(pattern, text)) == 1
        text = re.sub(pattern, changed, text)
    return (text.replace("1,200.98", "1200,98")
            .replace("1,000", "1000")
            .replace("3,000", "3 000")
            .replace("20 USD", "$20")
            .replace("Результат –", "Результат —")
            .replace("The outcome –", "The outcome —"))
