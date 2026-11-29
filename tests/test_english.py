"""English and mixed-language checks with the installed English NLP model."""
import pytest

from app.ai import Finding, locate_findings
from app.rules import check_numbers, check_repetitions, check_text


def fragments(text, findings, kind=None):
    return [text[h.start:h.end] for h in findings if kind is None or h.rule_id == kind]


@pytest.mark.parametrize("text, expected", [
    ("Report report", ["Report", "report"]),
    ("The company reviewed documents from several companies.", ["company", "companies"]),
    ("She writes a note and wrote another letter.", ["writes", "wrote"]),
    ("The children met a child.", ["children", "child"]),
    ("The analysis includes several analyses.", ["analysis", "analyses"]),
    ("The company's policy protects the company.", ["company's", "company"]),
    ("The company’s policy protects the company.", ["company’s", "company"]),
])
def test_english_identical_words_inflections_and_possessives(text, expected):
    assert fragments(text, check_repetitions(text)) == expected


@pytest.mark.parametrize("text, expected", [
    ("Development helps teams develop.", ["Development", "develop"]),
    ("Investment enables investors to invest.", ["Investment", "investors", "invest"]),
    ("Training helps the trainer.", ["Training", "trainer"]),
    ("Managers review management decisions.", ["Managers", "management"]),
    ("Organization helps us organise.", ["Organization", "organise"]),
    ("Analyse the analysis.", ["Analyse", "analysis"]),
])
def test_reviewed_english_derivational_families(text, expected):
    assert fragments(text, check_repetitions(text)) == expected


@pytest.mark.parametrize("text", [
    "The report covers the budget and the dates.",
    "Not today, not tomorrow; neither here nor there.",
    "Don't panic and don’t worry.",
    "The request is ready and the result is available.",
    "USD 10 and USD 20",
    "usd 10 and usd 20",
    "A business card describes a car.",
    "The organ is outside the organization.",
    "A general strategy reaches the generator.",
])
def test_no_function_word_currency_or_prefix_false_matches(text):
    assert check_repetitions(text) == []


def test_english_currency_homonym_still_compares_as_an_ordinary_verb():
    text = "We rub the surface and rub the cloth."
    assert fragments(text, check_repetitions(text)) == ["rub", "rub"]


def test_english_distance_uses_russian_words_and_excluded_particles():
    between = "и не ни в на к с о от до для"
    accepted = f"Report {between} report"
    rejected = f"Report {between} при report"
    assert fragments(accepted, check_repetitions(accepted)) == ["Report", "report"]
    assert not check_repetitions(rejected)


def test_mixed_text_compares_words_within_each_language():
    text = "Компания company — компании companies."
    assert fragments(text, check_repetitions(text)) == ["Компания", "company", "компании", "companies"]
    assert not check_repetitions("компания company")


def test_english_contractions_and_hyphens_count_as_one_word():
    between = " ".join(["don't", "won't", "can't", "shouldn't", "isn't", "aren't", "hasn't", "haven't", "didn't", "mustn't", "business-related"])
    text = "Company " + between + " companies"
    assert fragments(text, check_repetitions(text)) == ["Company", "companies"]
    assert not check_repetitions("Company " + between + " extra companies")


@pytest.mark.parametrize("text", [
    "In 2026 the office opened. From 2025 to 2026 staffing increased.",
    "Between 2025 and 2026; the 2026 financial year.",
    "October 31, 2026; Oct. 31, 2026; 31 Oct 2026; 10/31/2026",
    "Document number: 120098. Order no. 1000. SKU 1000. Reference: 1200.98.",
    "Invoice #1000; ticket number: 1200; version 1.2000; phone: +1 (202) 555-0198",
])
def test_english_dates_years_and_identifiers(text):
    assert not check_numbers(text)


def test_english_quantities_are_not_mistaken_for_years():
    text = "The cost is 2026 USD. In 2026 units the problem recurs. Value: 0,001. Costs range from 2025 to 2026 USD. In 2026.5 days the task ends."
    assert fragments(text, check_numbers(text)) == ["2026", "2026", "0,001", "2025", "2026", "2026.5"]


def test_shared_formal_rules_work_in_english():
    text = "The budget — 1000 USD and $0,001."
    result = check_text(text)
    assert fragments(text, result, "number") == ["1000", "0,001"]
    assert fragments(text, result, "currency") == ["USD", "$"]
    assert fragments(text, result, "dash") == ["—"]


def test_english_ai_quotes_preserve_unicode_and_reject_substrings():
    text = "🙂 The employes is ready. The plan has been approved."
    findings = [
        Finding(kind="typo", quote="employes", before="", after=""),
        Finding(kind="agreement", quote="employes is", before="", after=""),
        Finding(kind="typo", quote="employees", before="", after=""),
        Finding(kind="typo", quote="ployes", before="", after=""),
    ]
    result = locate_findings(text, findings)
    assert fragments(text, result) == ["employes", "employes is"]
    assert result[0].start == text.index("employes")


def test_mixed_language_ai_anchors_and_ambiguous_english_quotes():
    text = "🙂 Новая договор. Teh report. Teh plan."
    findings = [
        Finding(kind="agreement", quote="Новая договор", before="", after=""),
        Finding(kind="typo", quote="Teh", before="", after=""),
        Finding(kind="typo", quote="Teh", before="report. ", after=" plan."),
    ]
    assert fragments(text, locate_findings(text, findings)) == ["Новая договор", "Teh"]
