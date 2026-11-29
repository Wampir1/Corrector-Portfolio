"""Behavior tests, including the actual installed Russian NLP pipeline."""

import pytest

from app.rules import (
    Highlight, RULES, check_currencies, check_numbers, check_repetitions,
    check_text, resolve_overlaps,
)


def fragments(text, highlights, rule_id=None):
    return [text[h.start:h.end] for h in highlights if rule_id is None or h.rule_id == rule_id]


def test_twelve_word_boundary_includes_english_and_function_words():
    between = "alpha и beta в gamma на delta к epsilon с zeta"
    accepted = f"Компания {between} компания"
    rejected = f"Компания {between} eta компания"
    assert fragments(accepted, check_repetitions(accepted)) == ["Компания", "компания"]
    assert check_repetitions(rejected) == []


def test_numbers_count_toward_repetition_distance():
    accepted = "компания " + " ".join(str(i) for i in range(11)) + " компания"
    rejected = "компания " + " ".join(str(i) for i in range(12)) + " компания"
    assert len(check_repetitions(accepted)) == 2
    assert check_repetitions(rejected) == []


def test_punctuation_does_not_count_and_paragraphs_do_not_reset_distance():
    text = "Компания,\n\n(рост) — компания!"
    assert fragments(text, check_repetitions(text)) == ["Компания", "компания"]


def test_function_word_repetitions_are_not_highlighted():
    assert check_repetitions("и и в в на на либо либо and and the the in in") == []


@pytest.mark.parametrize("text", [
    "Не торопитесь и не волнуйтесь. Ни сегодня, ни завтра.",
    "НЕ, не; НИ, ни.",
])
def test_negative_particles_are_excluded_from_repetition(text):
    assert check_repetitions(text) == []


def test_excluded_negative_particles_still_count_toward_distance():
    between = " ".join(["не", "ни"] * 5 + ["и"])
    accepted = f"Компания {between} компания"
    rejected = f"Компания {between} ни компания"
    assert fragments(accepted, check_repetitions(accepted)) == ["Компания", "компания"]
    assert check_repetitions(rejected) == []


def test_internal_hyphen_and_apostrophe_count_as_one_word():
    text = "Компания " + " ".join(["don't", "word-word"] * 5 + ["x"]) + " компания"
    assert fragments(text, check_repetitions(text)).count("Компания") == 1
    assert fragments(text, check_repetitions(text)).count("компания") == 1


def test_unicode_offsets_and_morphology_are_preserved():
    text = "🙂 Компания представила отчет компании.\n"
    highlights = check_repetitions(text)
    assert fragments(text, highlights) == ["Компания", "компании"]
    assert highlights[0].start == 2
    assert text[highlights[1].end:] == ".\n"


@pytest.mark.parametrize("text, expected", [
    ("Развитие продукта помогает развивать бизнес", ["Развитие", "развивать"]),
    ("Инвестиции помогают инвестировать", ["Инвестиции", "инвестировать"]),
    ("Работа требует работать", ["Работа", "работать"]),
    ("Оплата позволяет оплатить услуги", ["Оплата", "оплатить"]),
])
def test_reviewed_derivational_families(text, expected):
    assert fragments(text, check_repetitions(text)) == expected


@pytest.mark.parametrize("text", [
    "Они стали сильнее; сталь подешевела",
    "Гора закрывает город",
    "Вода попала на провод",
    "Рис подали с ирисом",
    "Дом и домен",
    "Компания и компаньон",
    "отчет и отчёт",
    "все и всё",
])
def test_no_prefix_substring_or_e_yo_false_matches(text):
    assert check_repetitions(text) == []


@pytest.mark.parametrize("number", [
    "0", "12", "999", "1,000", "1,200.98", "5.34", "0.123456", "12,000,000",
    "-1,000", "+5.34", "1,000%", "0.01", "0.1", "0.001", "1,001",
    "1,000.001",
])
def test_valid_us_numbers(number):
    assert check_numbers(number) == []


@pytest.mark.parametrize("number", [
    "1000", "1200.98", "1 000", "1\u00a0000", "1\u202f000", "5,34", "1200,98",
    "12,34.56", "1234,567", "1.000.000", "2026", "0,01", "0,1", "0,001",
    "0000,1", "0,000", "00,001", "000,001", "0,001.5",
])
def test_invalid_numbers_highlight_complete_number(number):
    assert fragments(number, check_numbers(number)) == [number]


def test_decimal_commas_preserve_offsets_with_signs_and_percentages():
    text = "Доля: -0,001%, значение: +0,001. Верно: 0.001."
    assert fragments(text, check_numbers(text)) == ["0,001", "0,001"]


@pytest.mark.parametrize("text", [
    "В 2026 году выпущен документ №1000",
    "2026 год; 2025–2026 гг.; с 2025 по 2026 год",
    "13.10.2026; 2026-10-13; 13/10/26; 13 октября 2026 года",
    "October 13, 2026; 13 October 2026; year 2026",
    "Артикул: 1200.98; арт. 1000; ID: 1000; ИНН 1234567890",
    "Номер документа: 2026; ГОСТ 1000; ISO 9001",
    "Телефон: +359 88 123 4567; тел. 1000-200-300; +7 (495) 123-45-67",
    "Версия 1.2000; v2.1000.1234; version: 2026.12; 1.2.3; 192.168.1.1",
    "https://example.com/1000/5,34?q=1200.98 www.example.com/2026 foo1000@example.com",
    "ID1000; AB1000; 1000AB",
])
def test_number_identifiers_and_dates_are_preserved(text):
    assert check_numbers(text) == []


def test_year_requires_context_and_monetary_quantity_is_not_a_year():
    text = "2026 год, 2026 рублей и 1000 товаров"
    assert fragments(text, check_numbers(text)) == ["2026", "1000"]


def test_currency_style_is_document_wide_and_does_not_assign_dollar_identity():
    text = "USD 10, EUR 20 и $30, €40, CHF 50"
    assert fragments(text, check_currencies(text)) == ["USD", "EUR", "$", "€", "CHF"]


@pytest.mark.parametrize("text", ["USD EUR RUB CHF", "$10 €20 ₽30", "USD и доллары", "рубли и $10"])
def test_consistent_currency_styles_and_currency_names(text):
    assert check_currencies(text) == []


def test_currency_boundaries_urls_and_symbol_prefixes():
    text = "RUB ₽, CAD C$; XUSD USDX USD_foo https://example.com/USD $variable"
    assert fragments(text, check_currencies(text)) == ["RUB", "₽", "CAD", "C$"]


def test_lowercase_currency_codes_need_amount_context():
    text = "pen costs $10; usd 20, 30 eur; please rub the surface"
    assert fragments(text, check_currencies(text)) == ["$", "usd", "eur"]


def test_only_em_dash_is_an_error():
    text = "a—b – c-d"
    assert fragments(text, check_text(text), "dash") == ["—"]


def test_overlap_priority_splits_and_restores_lower_priority():
    assert resolve_overlaps([
        Highlight(0, 10, "repetition"), Highlight(2, 8, "agreement"),
        Highlight(4, 6, "typo"), Highlight(4, 6, "dash"),
    ]) == [
        Highlight(0, 2, "repetition"), Highlight(2, 4, "agreement"),
        Highlight(4, 6, "typo"), Highlight(6, 8, "agreement"),
        Highlight(8, 10, "repetition"),
    ]
    assert [RULES[key].priority for key in ("typo", "agreement", "dash", "currency", "number", "repetition")] == [60, 50, 40, 30, 20, 10]


def test_overlap_deduplication_and_invalid_intervals():
    assert resolve_overlaps([Highlight(0, 2, "dash"), Highlight(0, 2, "dash"), Highlight(2, 3, "dash")]) == [Highlight(0, 3, "dash")]
    with pytest.raises(ValueError):
        resolve_overlaps([Highlight(0, 0, "dash")])
    with pytest.raises(ValueError):
        resolve_overlaps([Highlight(0, 1, "unknown")])


def test_empty_text_and_invalid_input():
    assert check_text("") == []
    with pytest.raises(TypeError):
        check_text(None)
