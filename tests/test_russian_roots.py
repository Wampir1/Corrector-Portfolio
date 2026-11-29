"""Wide-coverage derivation regressions, using the real installed analyzers."""
from pathlib import Path
import json

import pytest
from fastapi.testclient import TestClient

from app.ai import AIResult
from app.auth import hash_password
from app.config import Settings
from app.main import create_app
from app.rules import _root_families, check_repetitions, check_text


def marked(text):
    return [text[h.start:h.end] for h in check_repetitions(text)]


@pytest.mark.parametrize("words", [
    "строители строили перестраивали стройку пристроить строению пристройки обустроить устройство перестройка строительный постройки",
    "мастер подмастерья смастерить мастерство мастерили",
    "ремесленничали ремеслом ремесленники",
    "лес лесничий лесную перелесок лесоводческий облесение лесопосадки лесники лесочка лесистый лесничества",
    "текла ток потока протекал истоком растекались утекали вытекали течение",
    "рыбаки рыбу рыболов рыболовные рыбачок рыбачить рыбным рыбке",
    "свет освещал светильник светлое световые просвечивали рассвечивая",
    "прогулку гуляли гулянья выгуливать разгуливать",
])
def test_inflected_and_derived_words_across_eight_dense_families(words):
    assert marked(words) == words.split()


@pytest.mark.parametrize("text, expected", [
    ("Подмастерья встретили мастера.", ["Подмастерья", "мастера"]),
    ("Ремесленники вчера ремесленничали.", ["Ремесленники", "ремесленничали"]),
    ("Лесники измерили площадь леса.", ["Лесники", "леса"]),
    ("Рыбак подарил ребёнку рыбку.", ["Рыбак", "рыбку"]),
    ("Освещая тропу, он поднял светильник.", ["Освещая", "светильник"]),
    ("Поток начал растекаться.", ["Поток", "растекаться"]),
    ("Лесовод наблюдал за облесением.", ["Лесовод", "облесением"]),
    ("Застройщик начал строительство новостройки.", ["Застройщик", "строительство", "новостройки"]),
    ("Рассвечивая стену, мастер включил свет.", ["Рассвечивая", "свет"]),
])
def test_rare_inflections_in_normal_sentences(text, expected):
    assert marked(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Гора и горняк", ["Гора", "горняк"]),
    ("Музыка и музыкальность", ["Музыка", "музыкальность"]),
    ("Сад и садовник", ["Сад", "садовник"]),
    ("Сахар и сахаристость", ["Сахар", "сахаристость"]),
    ("Снег и снежинки", ["Снег", "снежинки"]),
    ("Руки и ручной", ["Руки", "ручной"]),
    ("Написать письмо", ["Написать", "письмо"]),
    ("Растения продолжают расти", ["Растения", "расти"]),
    ("Земля и землетрясение", ["Земля", "землетрясение"]),
    ("Звучит звукозапись", ["Звучит", "звукозапись"]),
    ("Вода и водоснабжение", ["Вода", "водоснабжение"]),
    ("Тепло и теплоизоляция", ["Тепло", "теплоизоляция"]),
    ("Дружба и дружелюбие", ["Дружба", "дружелюбие"]),
    ("Ночь и ночлег", ["Ночь", "ночлег"]),
    ("Охлаждение и холодильник", ["Охлаждение", "холодильник"]),
])
def test_dictionary_coverage_beyond_the_reported_example(text, expected):
    assert marked(text) == expected


@pytest.mark.parametrize("text", [
    "Лес и лестница", "В лесу рыболов заменил порванную леску.", "Мастер и мастика", "Стройка и строка",
    "Течение и русло", "Ток и токарь", "Поток и точный", "Рыба и ребро",
    "Свет и святой", "Дом и доминирование", "Дом и минирование", "Мел и мелкий",
    "Белка и белый", "Нос и носочки", "Красный и красильщик",
    "Гора и горение", "Поле и половой", "Лист и лиса", "Писать и рука",
    "Ни свет, ни тьма. Не стоит и не нужно.",
])
def test_curated_false_bridges_and_lookalikes(text):
    assert marked(text) == []


def test_compound_can_share_two_roots_without_merging_them():
    assert marked("Рука и рукопись") == ["Рука", "рукопись"]
    assert marked("Писать и рукопись") == ["Писать", "рукопись"]
    assert marked("Писать и рука") == []


def test_derivational_twelve_word_boundary_with_all_languages_and_particles():
    middle = "alpha не beta ни gamma и delta в epsilon на zeta"
    source = f"Строитель {middle} стройка"
    assert marked(source) == ["Строитель", "стройка"]
    assert marked(f"Строитель {middle} eta стройка") == []


def test_dictionary_is_large_and_every_entry_has_source_attribution():
    import app.rules
    path = Path(app.rules.__file__).with_name("data") / "morphynet_ru.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["source"]["license"] == "CC-BY-SA-3.0"
    assert len(data["source"]["sha256"]) == 64
    assert data["statistics"]["lemmas"] > 100_000
    assert data["statistics"]["families"] > 25_000
    families = _root_families()
    assert len([key for key in families if key[0] == "ru"]) > 100_000


def test_thousand_word_formatted_article_finds_all_planted_families(tmp_path):
    # Authored regression text, not a saved customer submission.
    units = [
        "Строитель осмотрел стройку.", "Лесник охраняет лес.",
        "Рыбак изучает рыболовные снасти.", "Поток продолжает течь.",
        "Мастер решил смастерить модель.", "Ремесленник любит ремесло.",
        "Светильник освещает дорогу.", "Прогулка помогает гулять регулярно.",
    ]
    lines, spans = [], []
    for index in range(80):
        unit = units[index % len(units)]
        prefix = ["# ", "## ", "### ", "- ", "• ", "1. ", "«", "*"][index % 8]
        suffix = "»" if prefix == "«" else "*" if prefix == "*" else ""
        offset = len("\r\n".join(lines)) + (2 if lines else 0)
        source_line = prefix + unit + suffix + " и в на к с по при из"
        lines.append(source_line)
        # Explicit source offsets for two related words per sentence.
        root_words = [("Строитель", "стройку"), ("Лесник", "лес"), ("Рыбак", "рыболовные"),
                      ("Поток", "течь"), ("Мастер", "смастерить"), ("Ремесленник", "ремесло"),
                      ("Светильник", "освещает"), ("Прогулка", "гулять")][index % 8]
        for root_word in root_words:
            start = offset + source_line.index(root_word)
            spans.append((start, start + len(root_word)))
    source = "\r\n".join(lines)
    from app.rules import _WORD_RE
    remaining = 1000 - len(_WORD_RE.findall(source))
    assert remaining >= 0
    source += "\r\n" + " ".join(["и"] * remaining)
    assert len(_WORD_RE.findall(source)) == 1000
    actual = {(h.start, h.end) for h in check_repetitions(source)}
    assert set(spans) <= actual
    assert all(h.rule_id == "repetition" for h in check_text(source))

    settings = Settings(username="test-owner", password_hash=hash_password("public-test-password"),
                        database_path=str(tmp_path / "roots.sqlite"), base_path="/corrector")
    application = create_app(settings)

    async def no_language_errors(text, config):
        return AIResult([], "complete")

    application.state.ai_checker = no_language_errors
    with TestClient(application) as client:
        session = client.post("/corrector/api/login", json={"username": "test-owner", "password": "public-test-password"}).json()
        response = client.post("/corrector/api/check", headers={"X-CSRF-Token": session["csrf"]}, json={"text": source})
    assert response.status_code == 200
    result = response.json()
    assert result["text"] == source
    assert set(spans) <= {(h["start"], h["end"]) for h in result["highlights"]}
