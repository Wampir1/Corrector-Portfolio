"""Deterministic checks and the shared highlight contract.

Offsets use Python Unicode character indices; ``end`` is exclusive. Repetition
distance counts every letter/digit word, including English words, numbers and
function words. Punctuation does not increment the counter. Internal ASCII
hyphens and apostrophes stay inside one word. Russian and English words are
compared within their own language using the same document-wide counter.

Lemmatization is not a root dictionary: Russian derivational matches use the
pinned, curated MorphyNet index plus explicit reviewed supplements. English
uses its reviewed family registry. We do not stem, compare arbitrary prefixes,
or normalize the spelling of ё to е.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
import heapq
import json
from pathlib import Path
import re
from threading import RLock
from typing import Any, Iterable


@dataclass(frozen=True, slots=True)
class Highlight:
    start: int
    end: int
    rule_id: str


@dataclass(frozen=True, slots=True)
class RuleSpec:
    label: str
    color: str
    priority: int


# Larger priority wins wherever two rules cover the same character.
# typo > agreement > dash > currency > number > repetition.
RULES: dict[str, RuleSpec] = {
    "repetition": RuleSpec("Повторы", "#FFF0A8", 10),
    "number": RuleSpec("Формат чисел", "#CDEAFE", 20),
    "currency": RuleSpec("Обозначение валют", "#E4D4FA", 30),
    "dash": RuleSpec("Длинное тире", "#FFD3E3", 40),
    "agreement": RuleSpec("Согласование слов", "#D2EFCF", 50),
    "typo": RuleSpec("Очевидные опечатки", "#FFDDB8", 60),
}

_WORD_RE = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*", re.UNICODE)
_RUSSIAN_WORD_RE = re.compile(r"[А-Яа-яЁё]+(?:[-'’][А-Яа-яЁё]+)*\Z")
_ENGLISH_WORD_RE = re.compile(r"[A-Za-z]+(?:[-'’][A-Za-z]+)*\Z")
_SERVICE_POS = frozenset({"ADP", "CCONJ", "SCONJ"})
# A deliberately small safety list; spaCy's broad stop-word list is not used.
_SERVICE_WORDS = frozenset(
    "и а но или либо да не ни в во на к ко с со у об обо "
    "от ото до для по при из изо за над под".split()
)
_NLP_LOCK = RLock()
_ENGLISH_SERVICE_WORDS = frozenset(
    "a an the and or but nor for so yet as if than when while because although "
    "unless whether since until in on at of to from by with without about into "
    "onto over under through between among within beyond across against around "
    "before after during not no neither".split()
)
_NEGATIVE_CONTRACTIONS = frozenset(
    "don't doesn't didn't isn't aren't wasn't weren't hasn't haven't hadn't "
    "can't couldn't won't wouldn't shouldn't mustn't needn't".split()
)
_LANGUAGES = {"ru": _RUSSIAN_WORD_RE, "en": _ENGLISH_WORD_RE}
_MODEL_NAMES = {"ru": "ru_core_news_sm", "en": "en_core_web_sm"}
_NLP: dict[str, Any] = {}


def _load_nlp(language: str) -> Any:
    if language not in _NLP:
        try:
            import spacy

            pipeline = spacy.load(_MODEL_NAMES[language], exclude=["ner", "parser"])
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "Не удалось загрузить языковой анализатор: " + _MODEL_NAMES[language]
            ) from exc
        required = {"morphologizer", "lemmatizer"} if language == "ru" else {"tagger", "attribute_ruler", "lemmatizer"}
        if not required.issubset(pipeline.pipe_names):
            raise RuntimeError("Языковой модели недостает компонентов морфологии.")
        _NLP[language] = pipeline
    return _NLP[language]


@dataclass(frozen=True, slots=True)
class _Word:
    position: int
    start: int
    end: int
    surface: str
    lemma: str
    pos: str
    eligible: bool
    language: str


def _words(text: str) -> list[_Word]:
    matches = list(_WORD_RE.finditer(text))
    languages = [next((lang for lang, pattern in _LANGUAGES.items() if pattern.fullmatch(m.group())), "") for m in matches]
    present = set(languages) - {""}
    if not present:
        return []
    # Lazy initialization and inference are serialized. Each language pipeline
    # is reused safely by requests dispatched to a thread pool.
    with _NLP_LOCK:
        token_maps = {}
        for language in sorted(present):
            doc = _load_nlp(language)(text)
            token_maps[language] = {(token.idx, token.idx + len(token)): token for token in doc}
        result: list[_Word] = []
        for position, (match, language) in enumerate(zip(matches, languages)):
            surface = match.group().casefold()
            if language == "en":
                surface = surface.replace("’", "'")
            tokens = token_maps.get(language, {})
            token = tokens.get((match.start(), match.end()))
            # English possessives span a noun and a separate 's token.
            if token is None and language == "en" and surface.endswith("'s"):
                base = tokens.get((match.start(), match.end() - 2))
                if base is not None and base.pos_ in {"NOUN", "PROPN"}:
                    token = base
            # A custom hyphenated word can span multiple spaCy tokens. Exact
            # matches still work; we do not invent a compound lemma from parts.
            lemma = (token.lemma_ or surface).casefold() if token is not None else surface
            pos = token.pos_ if token is not None else ""
            if language == "ru":
                lemma = _russian_lemma(surface, lemma)
            excluded = _SERVICE_WORDS if language == "ru" else _ENGLISH_SERVICE_WORDS | _NEGATIVE_CONTRACTIONS
            eligible = bool(language) and pos not in _SERVICE_POS and surface not in excluded
            if language == "en":
                currency_code = match.group().upper() in CURRENCY_CODES and (
                    match.group().isupper() or _code_has_amount_context(text, match.start(), match.end())
                )
                eligible = eligible and pos != "AUX" and not currency_code
            result.append(
                _Word(position, match.start(), match.end(), surface, lemma, pos, eligible, language)
            )
        return result


@lru_cache(maxsize=1)
def _root_families() -> dict[tuple[str, str], frozenset[str]]:
    data_directory = Path(__file__).with_name("data")
    imported = json.loads((data_directory / "morphynet_ru.json").read_text(encoding="utf-8"))
    if imported.get("schema_version") != 1:
        raise RuntimeError("Неизвестная версия словообразовательного словаря.")
    families: dict[tuple[str, str], set[str]] = {}
    source_groups: dict[str, list[str]] = {}
    for index, lemmas in enumerate(imported["families"]):
        family_id = f"ru:morphynet:{index}"
        source_groups[family_id] = lemmas
        for lemma in lemmas:
            key = ("ru", lemma)
            if key in families:
                raise RuntimeError("Повторная запись в словообразовательном словаре.")
            families[key] = {family_id}
    # Keep several memberships for compounds instead of joining every root
    # transitively (e.g. рукопись can match рука and писать without those two
    # becoming repetitions of each other).
    supplements: dict[tuple[str, str], set[str]] = {}
    for language, filename in {"ru": "root_families.json", "en": "root_families_en.json"}.items():
        path = data_directory / filename
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema_version") != 1:
            raise RuntimeError("Неизвестная версия реестра однокоренных слов.")
        for family in data["families"]:
            family_id = language + ":reviewed:" + family["id"]
            for lemma in family["lemmas"]:
                key = (language, lemma.casefold())
                supplements.setdefault(key, set()).add(family_id)
    for lemmas in source_groups.values():
        attached = set().union(*(supplements.get(("ru", lemma), set()) for lemma in lemmas))
        if len(attached) == 1:
            # A supplement's single-root anchor also covers the attested
            # derivatives in that source family. Multi-root bridges stay local.
            for lemma in lemmas:
                families[("ru", lemma)].update(attached)
    for key, memberships in supplements.items():
        families.setdefault(key, set()).update(memberships)
    return {key: frozenset(value) for key, value in families.items()}


@lru_cache(maxsize=8192)
def _russian_analyses(surface: str) -> tuple[tuple[str, float], ...]:
    import pymorphy3
    with _NLP_LOCK:
        analyzer = _NLP.get("ru_fallback")
        if analyzer is None:
            analyzer = pymorphy3.MorphAnalyzer()
            _NLP["ru_fallback"] = analyzer
        return tuple((parse.normal_form, parse.score) for parse in analyzer.parse(surface))


def _russian_lemma(surface: str, contextual: str) -> str:
    """Keep a possible contextual reading; repair impossible model lemmas.

    For example, spaCy can leave подмастерья or рассвечивая inflected.
    A confident pymorphy3 analysis repairs that without accepting every homonym.
    Its predicted lemma must still occur in the actual root dictionary to match
    a different word: prediction alone never proves derivational relatedness.
    """
    analyses = _russian_analyses(surface)
    lemmas = {lemma for lemma, _ in analyses}
    if contextual in lemmas:
        return contextual
    if len(lemmas) == 1:
        return next(iter(lemmas))
    if analyses and analyses[0][1] >= 0.75 and (
        len(analyses) == 1 or analyses[0][1] >= 3 * analyses[1][1]
    ):
        return analyses[0][0]
    return surface


@lru_cache(maxsize=8192)
def _russian_dictionary_lemmas(surface: str) -> frozenset[str]:
    """Use ambiguous fallback readings only if all share an attested family."""
    families = _root_families()
    candidates = [(lemma, families.get(("ru", lemma), frozenset())) for lemma, _ in _russian_analyses(surface)]
    # An unresolved reading must not silently turn into a confirmed common root.
    if not candidates or any(not memberships for _, memberships in candidates):
        return frozenset()
    shared = set.intersection(*(set(memberships) for _, memberships in candidates))
    return frozenset(lemma for lemma, _ in candidates) if shared else frozenset()


def _word_families(word: _Word, families: dict[tuple[str, str], frozenset[str]]) -> frozenset[str]:
    memberships = families.get((word.language, word.lemma), frozenset())
    if memberships or word.language != "ru":
        return memberships
    # The source form may itself be a dictionary headword that spaCy mislabels.
    memberships = families.get(("ru", word.surface), frozenset())
    if memberships:
        return memberships
    candidates = _russian_dictionary_lemmas(word.surface)
    if not candidates:
        return frozenset()
    return frozenset.intersection(*(families[("ru", lemma)] for lemma in candidates))


def _matching_words(first: _Word, second: _Word, families: dict[tuple[str, str], frozenset[str]]) -> bool:
    if first.language != second.language:
        return False
    if first.surface == second.surface:
        return True
    # Minimal spelling pairs such as все/всё and отчет/отчёт must not become
    # identical merely because the morphological dictionary supplies ё.
    if first.surface.replace("ё", "е") == second.surface.replace("ё", "е"):
        return False
    first_pos = {"PROPN": "NOUN", "AUX": "VERB"}.get(first.pos, first.pos)
    second_pos = {"PROPN": "NOUN", "AUX": "VERB"}.get(second.pos, second.pos)
    if first.lemma == second.lemma and first_pos == second_pos:
        return True
    return bool(_word_families(first, families) & _word_families(second, families))


def check_repetitions(text: str) -> list[Highlight]:
    words = [word for word in _words(text) if word.eligible]
    families = _root_families()
    repeated: set[tuple[int, int]] = set()
    for index, first in enumerate(words):
        for second_index in range(index + 1, min(len(words), index + 13)):
            second = words[second_index]
            if second.position - first.position > 12:
                break
            if _matching_words(first, second, families):
                repeated.add((first.start, first.end))
                repeated.add((second.start, second.end))
    return [Highlight(start, end, "repetition") for start, end in sorted(repeated)]


# Add codes/symbols here to extend currency recognition. Codes are uppercase
# ISO-style designations, not Russian currency names. Symbols intentionally do
# not carry a currency identity: "$" and "¥" are ambiguous.
CURRENCY_CODES = frozenset(
    "AED ARS AUD AZN BGN BHD BRL BYN CAD CHF CLP CNY COP CZK DKK EGP EUR "
    "GBP GEL HKD HUF IDR ILS INR ISK JPY KRW KWD KZT MAD MXN MYR NOK NZD "
    "PEN PHP PKR PLN QAR RON RSD RUB SAR SEK SGD THB TWD UAH USD UZS VND "
    "ZAR".split()
)
CURRENCY_SYMBOLS = (
    "US$", "CA$", "C$", "AU$", "A$", "NZ$", "HK$", "NT$", "S$", "R$",
    "$", "€", "₽", "£", "¥", "₴", "₸", "₺", "₩", "₹", "₪", "₫", "฿",
    "₱", "₦", "₡", "₲", "₵", "₭", "₮", "₼", "﷼",
)
_CURRENCY_CODE_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(sorted(CURRENCY_CODES)) + r")(?!\w)", re.IGNORECASE
)
_CURRENCY_SYMBOL_RE = re.compile(
    "|".join(re.escape(symbol) for symbol in sorted(CURRENCY_SYMBOLS, key=len, reverse=True))
)


def _overlaps(start: int, end: int, spans: Iterable[tuple[int, int]]) -> bool:
    return any(start < right and left < end for left, right in spans)


_URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"(?<!\w)[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?!\w)")


def _web_spans(text: str) -> list[tuple[int, int]]:
    return [match.span() for pattern in (_URL_RE, _EMAIL_RE) for match in pattern.finditer(text)]


def _code_has_amount_context(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 40):start]
    after = text[end:end + 40]
    return bool(
        re.search(r"\d[ \t\u00A0\u202F]*\Z", before)
        or re.match(r"[ \t\u00A0\u202F]*[-+]?\d", after)
    )


def check_currencies(text: str) -> list[Highlight]:
    web_spans = _web_spans(text)
    codes = [
        m for m in _CURRENCY_CODE_RE.finditer(text)
        if not _overlaps(*m.span(), web_spans)
        # Lowercase words such as English "pen" and "rub" can also be ISO
        # codes; require an amount when the designation is not uppercase.
        and (m.group().isupper() or _code_has_amount_context(text, *m.span()))
    ]
    symbols = [
        m for m in _CURRENCY_SYMBOL_RE.finditer(text)
        if not _overlaps(*m.span(), web_spans)
        # $variable is not a monetary symbol; $100 and a standalone $ are.
        and not (
            m.group() == "$" and m.end() < len(text)
            and (text[m.end()].isalpha() or text[m.end()] == "_")
        )
    ]
    if not codes or not symbols:
        return []
    # The style must be consistent across the entire document, even when
    # different currencies are involved. All conflicting styles are shown.
    return sorted(
        [Highlight(m.start(), m.end(), "currency") for m in [*codes, *symbols]],
        key=lambda h: (h.start, h.end),
    )


_SPACE = r"[ \t\u00A0\u202F]"
_NUMBER_RE = re.compile(
    r"(?<!\w)\d+(?:[.,]\d+|" + _SPACE + r"\d{3}(?!\d))*(?!\w)"
)
# Thousands grouping cannot begin with zero: 0,001 is a decimal comma,
# whereas 1,001 is a correctly grouped integer. Decimal fractions use a dot.
_US_NUMBER_RE = re.compile(r"(?:[1-9]\d{0,2}(?:,\d{3})+|\d{1,3})(?:\.\d+)?\Z")
_DATE_DMY_RE = re.compile(r"(?<!\w)(\d{1,2})([./-])(\d{1,2})\2(\d{2}|\d{4})(?!\w)")
_DATE_YMD_RE = re.compile(r"(?<!\w)(\d{4})([/-])(\d{1,2})\2(\d{1,2})(?!\w)")
_DATE_MDY_RE = re.compile(r"(?<!\w)(\d{1,2})([/-])(\d{1,2})\2(\d{2}|\d{4})(?!\w)")
_RUSSIAN_MONTHS = (
    "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря"
)
_WORD_DATE_RE = re.compile(
    r"(?<!\w)\d{1,2}[ \t]+(?:" + _RUSSIAN_MONTHS
    + r")(?:[ \t]+\d{4})?(?:[ \t]*г(?:ода|оду|од|\.)?)?(?!\w)",
    re.IGNORECASE,
)
_EN_MONTHS = (
    "Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    "Aug(?:ust)?|Sep(?:tember)?|Sept|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_EN_WORD_DATE_RE = re.compile(
    r"\b(?:(?:" + _EN_MONTHS + r")\.?[ \t]+\d{1,2},?[ \t]+\d{4}|"
    r"\d{1,2}[ \t]+(?:" + _EN_MONTHS + r")\.?[ \t]+\d{4})\b",
    re.IGNORECASE,
)
_YEAR_SUFFIX = r"(?:гг?\.|год(?:а|у|ом|ы|ов)?)"
_YEAR_RE = re.compile(
    r"(?<!\w)\d{1,4}(?:[ \t]*[-–][ \t]*\d{1,4})?[ \t]*" + _YEAR_SUFFIX + r"(?!\w)",
    re.IGNORECASE,
)
_YEAR_RANGE_RE = re.compile(
    r"(?<!\w)\d{4}[ \t]+(?:по|до)[ \t]+\d{4}[ \t]*" + _YEAR_SUFFIX + r"(?!\w)",
    re.IGNORECASE,
)
_YEAR_PREFIX_RE = re.compile(r"\byear[ \t]+\d{4}\b", re.IGNORECASE)
_EN_YEAR_SUFFIX_RE = re.compile(r"\b[12]\d{3}[ \t]+(?:(?:fiscal|financial|calendar)[ \t]+)?year\b", re.IGNORECASE)
_EN_YEAR_CONTEXT_RE = re.compile(
    r"\b(?:in|during|since|until|by|before|after|from|between)[ \t]+[12]\d{3}"
    r"(?:[ \t]*(?:[-–]|to|through|and)[ \t]*[12]\d{3})?\b",
    re.IGNORECASE,
)
_EN_YEAR_AMOUNT_FOLLOWER_RE = re.compile(
    r"(?:[.,]\d|[ \t]*(?:[-–]|to|through|and)[ \t]*\d|"
    r"[ \t]+(?:" + "|".join(sorted(CURRENCY_CODES))
    + r"|dollars?|euros?|pounds?|units?|items?|days?|percent)\b)",
    re.IGNORECASE,
)
_ID_RE = re.compile(
    r"(?:[№#][ \t]*|(?<!\w)(?:ID|ИНН|КПП|ОГРН|ОГРНИП|СНИЛС|ГОСТ|ISO|артикул|арт\.|"
    r"код|номер(?:[ \t]+(?:документа|договора|счёта|счета|заказа|заявки|товара))?|"
    r"SKU|reference|ref\.|no\.|(?:document|contract|invoice|order|ticket|account|item)[ \t]+(?:number|no\.?))"
    r"[ \t]*[:#№]?[ \t]*)[\w./-]+",
    re.IGNORECASE,
)
_PHONE_LABEL_RE = re.compile(
    r"(?<!\w)(?:телефон|тел\.|phone|факс|fax|моб\.)[ \t]*[:.]?[ \t]*"
    r"\+?[\d(][\d \t().-]{5,}\d",
    re.IGNORECASE,
)
_PLUS_PHONE_RE = re.compile(r"(?<!\w)\+\d[\d \t().-]{6,}\d(?!\w)")
_PAREN_PHONE_RE = re.compile(r"(?<!\w)\(\d{2,4}\)[ \t]*\d{2,4}[- ][\d -]{3,}\d(?!\w)")
_VERSION_RE = re.compile(
    r"(?<!\w)(?:верси(?:я|и|ю|ей)|version|ver\.|v)[ \t]*[:=]?[ \t]*"
    r"\d+(?:\.\d+)+(?:[-+][\w.-]+)?",
    re.IGNORECASE,
)
_MULTI_DOT_RE = re.compile(r"(?<!\w)\d+(?:\.\d+){2,}(?!\w)")


def _protected_number_spans(text: str) -> list[tuple[int, int]]:
    spans = _web_spans(text)
    for pattern in (
        _WORD_DATE_RE, _EN_WORD_DATE_RE, _YEAR_RE, _YEAR_RANGE_RE, _YEAR_PREFIX_RE,
        _EN_YEAR_SUFFIX_RE, _EN_YEAR_CONTEXT_RE,
        _ID_RE, _PHONE_LABEL_RE, _PLUS_PHONE_RE, _PAREN_PHONE_RE, _VERSION_RE,
    ):
        for match in pattern.finditer(text):
            if pattern is _EN_YEAR_CONTEXT_RE and _EN_YEAR_AMOUNT_FOLLOWER_RE.match(text[match.end():]):
                continue
            spans.append(match.span())
    for match in _DATE_DMY_RE.finditer(text):
        day, _, month, year = match.groups()
        year_number = int(year) + (2000 if len(year) == 2 else 0)
        try:
            date(year_number, int(month), int(day))
        except ValueError:
            continue
        spans.append(match.span())
    for match in _DATE_YMD_RE.finditer(text):
        year, _, month, day = match.groups()
        try:
            date(int(year), int(month), int(day))
        except ValueError:
            continue
        spans.append(match.span())
    for match in _DATE_MDY_RE.finditer(text):
        month, _, day, year = match.groups()
        year_number = int(year) + (2000 if len(year) == 2 else 0)
        try:
            date(year_number, int(month), int(day))
        except ValueError:
            continue
        spans.append(match.span())
    for match in _MULTI_DOT_RE.finditer(text):
        groups = match.group().split(".")
        # A bare version/IP is an identifier, but 1.000.000 is a recognizably
        # grouped amount and should still fail the US-format requirement.
        grouped_amount = len(groups[0]) <= 3 and all(len(group) == 3 for group in groups[1:])
        if not grouped_amount:
            spans.append(match.span())
    return spans


def check_numbers(text: str) -> list[Highlight]:
    protected = _protected_number_spans(text)
    result: list[Highlight] = []
    for match in _NUMBER_RE.finditer(text):
        if _overlaps(*match.span(), protected):
            continue
        if not _US_NUMBER_RE.fullmatch(match.group()):
            result.append(Highlight(match.start(), match.end(), "number"))
    return result


def resolve_overlaps(highlights: Iterable[Highlight]) -> list[Highlight]:
    """Split overlaps by RULES priority and merge adjacent identical colors.

    The caller must validate AI offsets against the source text first. Invalid
    intervals and unknown rules are rejected, rather than silently rendered.
    """
    unique = sorted(set(highlights), key=lambda h: (h.start, h.end, h.rule_id))
    starts: dict[int, list[tuple[int, Highlight]]] = {}
    boundaries: set[int] = set()
    for index, highlight in enumerate(unique):
        if highlight.start < 0 or highlight.end <= highlight.start:
            raise ValueError("Подсветка должна содержать непустой диапазон текста.")
        if highlight.rule_id not in RULES:
            raise ValueError(f"Неизвестное правило: {highlight.rule_id}")
        starts.setdefault(highlight.start, []).append((index, highlight))
        boundaries.update((highlight.start, highlight.end))
    points = sorted(boundaries)
    active: list[tuple[int, int, int, Highlight]] = []
    result: list[Highlight] = []
    for start, end in zip(points, points[1:]):
        for index, highlight in starts.get(start, ()):
            heapq.heappush(active, (-RULES[highlight.rule_id].priority, highlight.end, index, highlight))
        while active and active[0][1] <= start:
            heapq.heappop(active)
        if not active:
            continue
        rule_id = active[0][3].rule_id
        if result and result[-1].end == start and result[-1].rule_id == rule_id:
            previous = result[-1]
            result[-1] = Highlight(previous.start, end, rule_id)
        else:
            result.append(Highlight(start, end, rule_id))
    return result


def check_text(text: str) -> list[Highlight]:
    """Return deterministic Python highlights; agreement/typo are added by AI."""
    if not isinstance(text, str):
        raise TypeError("Текст должен быть строкой.")
    if not text:
        return []
    highlights = check_repetitions(text)
    highlights.extend(Highlight(m.start(), m.end(), "dash") for m in re.finditer("—", text))
    highlights.extend(check_currencies(text))
    highlights.extend(check_numbers(text))
    return resolve_overlaps(highlights)
