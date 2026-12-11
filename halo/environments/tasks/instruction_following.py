"""Strict instruction-following (IFEval-style) grading: each supported instruction id reproduces the verifiable-instructions
``check_following`` with the standard library alone, and a row scores 1.0 only when every instruction passes. Ids whose
reference check needs language detection or an NLTK tokenizer are not supported."""

from __future__ import annotations

import json
import re
import types
from collections.abc import Callable, Mapping
from typing import Any

_RELATIONS = ("less than", "at least")
_CONSTRAINED_OPTIONS = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
_FIRST_WORD_PUNCTUATION = frozenset(".,?!'\"")

_ALPHABETS = "([A-Za-z])"
_PREFIXES = "(Mr|St|Mrs|Ms|Dr)[.]"
_SUFFIXES = "(Inc|Ltd|Jr|Sr|Co)"
_STARTERS = (
    r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s|This\s|Wherever)"
)
_ACRONYMS = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
_WEBSITES = "[.](com|net|org|io|gov|edu|me)"
_DIGITS = "([0-9])"
_MULTIPLE_DOTS = r"\.{2,}"

_Check = Callable[[str, Mapping[str, Any]], bool]


def _split_into_sentences(text: str) -> list[str]:
    """The reference's rule-based sentence splitter (not NLTK's punkt): stripped sentences in order."""
    text = " " + text + "  "
    text = text.replace("\n", " ")
    text = re.sub(_PREFIXES, "\\1<prd>", text)
    text = re.sub(_WEBSITES, "<prd>\\1", text)
    text = re.sub(_DIGITS + "[.]" + _DIGITS, "\\1<prd>\\2", text)
    text = re.sub(_MULTIPLE_DOTS, lambda match: "<prd>" * len(match.group(0)) + "<stop>", text)
    if "Ph.D" in text:
        text = text.replace("Ph.D.", "Ph<prd>D<prd>")
    text = re.sub(r"\s" + _ALPHABETS + "[.] ", " \\1<prd> ", text)
    text = re.sub(_ACRONYMS + " " + _STARTERS, "\\1<stop> \\2", text)
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]" + _ALPHABETS + "[.]", "\\1<prd>\\2<prd>\\3<prd>", text)
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]", "\\1<prd>\\2<prd>", text)
    text = re.sub(" " + _SUFFIXES + "[.] " + _STARTERS, " \\1<stop> \\2", text)
    text = re.sub(" " + _SUFFIXES + "[.]", " \\1<prd>", text)
    text = re.sub(" " + _ALPHABETS + "[.]", " \\1<prd>", text)
    if "”" in text:
        text = text.replace(".”", "”.")
    if '"' in text:
        text = text.replace('."', '".')
    if "!" in text:
        text = text.replace('!"', '"!')
    if "?" in text:
        text = text.replace('?"', '"?')
    text = text.replace(".", ".<stop>")
    text = text.replace("?", "?<stop>")
    text = text.replace("!", "!<stop>")
    text = text.replace("<prd>", ".")
    sentences = [sentence.strip() for sentence in text.split("<stop>")]
    if sentences and not sentences[-1]:
        sentences = sentences[:-1]
    return sentences


def _int_arg(args: Mapping[str, Any], key: str, minimum: int) -> int:
    value = args.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"instruction argument {key!r} must be an integer >= {minimum}, got {value!r}")
    return value


def _text_arg(args: Mapping[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"instruction argument {key!r} must be a non-blank string, got {value!r}")
    return value


def _relation_arg(args: Mapping[str, Any], key: str) -> str:
    value = args.get(key)
    if value not in _RELATIONS:
        raise ValueError(f"instruction argument {key!r} must be one of {_RELATIONS}, got {value!r}")
    return value


def _words_arg(args: Mapping[str, Any], key: str) -> list[str]:
    value = args.get(key)
    if not isinstance(value, list) or not value or not all(isinstance(word, str) for word in value):
        raise ValueError(f"instruction argument {key!r} must be a non-empty list of strings, got {value!r}")
    return value


def _pattern(source: str, flags: int = 0) -> re.Pattern[str]:
    try:
        return re.compile(source, flags)
    except re.error as error:
        raise ValueError(f"instruction argument {source!r} is not a valid regular expression: {error}") from error


def _compare(count: int, relation: str, threshold: int) -> bool:
    return count < threshold if relation == "less than" else count >= threshold


def _star_paragraph_count(value: str) -> int | None:
    """Paragraphs split on the ``***`` divider; None when an inner paragraph is empty."""
    paragraphs = re.split(r"\s?\*\*\*\s?", value)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index in (0, len(paragraphs) - 1):
                count -= 1
            else:
                return None
    return count


def _keyword_existence(value: str, args: Mapping[str, Any]) -> bool:
    patterns = [_pattern(keyword, re.IGNORECASE) for keyword in _words_arg(args, "keywords")]
    return all(pattern.search(value) for pattern in patterns)


def _keyword_frequency(value: str, args: Mapping[str, Any]) -> bool:
    pattern = _pattern(_text_arg(args, "keyword").strip(), re.IGNORECASE)
    frequency = _int_arg(args, "frequency", 0)
    return _compare(len(pattern.findall(value)), _relation_arg(args, "relation"), frequency)


def _keyword_once(value: str, args: Mapping[str, Any]) -> bool:
    return len(_pattern(_text_arg(args, "keyword").strip(), re.IGNORECASE).findall(value)) == 1


def _forbidden_words(value: str, args: Mapping[str, Any]) -> bool:
    patterns = [_pattern(r"\b" + word + r"\b", re.IGNORECASE) for word in set(_words_arg(args, "forbidden_words"))]
    return not any(pattern.search(value) for pattern in patterns)


def _letter_frequency(value: str, args: Mapping[str, Any]) -> bool:
    letter = args.get("letter")
    if not isinstance(letter, str) or len(letter) != 1 or len(letter.lower()) != 1 or not "a" <= letter.lower() <= "z":
        raise ValueError(f"instruction argument 'letter' must be one ASCII letter, got {letter!r}")
    frequency = _int_arg(args, "let_frequency", 0)
    return _compare(value.lower().count(letter.lower()), _relation_arg(args, "let_relation"), frequency)


def _no_comma(value: str, args: Mapping[str, Any]) -> bool:
    return "," not in value


def _no_dot(value: str, args: Mapping[str, Any]) -> bool:
    return "." not in value


def _no_exclamation(value: str, args: Mapping[str, Any]) -> bool:
    return "!" not in value


def _no_adjacent_consecutive(value: str, args: Mapping[str, Any]) -> bool:
    words = value.split()
    for word, following in zip(words, words[1:], strict=False):
        first, second = word[0].lower(), following[0].lower()
        if len(first) != 1 or len(second) != 1 or ord(second) - ord(first) == 1:
            return False
    return True


def _lowercase_counting(value: str, args: Mapping[str, Any]) -> bool:
    return len(re.findall(r"\b[a-z]+\b", value)) <= _int_arg(args, "N", 1)


def _letter_counting(value: str, args: Mapping[str, Any]) -> bool:
    threshold = _int_arg(args, "N", 1)
    return _compare(len(re.findall(r"[a-zA-Z]", value)), _relation_arg(args, "relation"), threshold)


def _placeholders(value: str, args: Mapping[str, Any]) -> bool:
    return len(re.findall(r"\[.*?\]", value)) >= _int_arg(args, "num_placeholders", 0)


def _postscript(value: str, args: Mapping[str, Any]) -> bool:
    marker = _text_arg(args, "postscript_marker").strip()
    if marker == "P.P.S":
        source = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        source = r"\s*p\.\s?s\..*$"
    else:
        source = r"\s*" + marker.lower() + r".*$"
    return _pattern(source, re.MULTILINE).search(value.lower()) is not None


def _bullet_lists(value: str, args: Mapping[str, Any]) -> bool:
    stars = re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", value, flags=re.MULTILINE)
    return len(stars) + len(dashes) == _int_arg(args, "num_bullets", 0)


def _constrained_response(value: str, args: Mapping[str, Any]) -> bool:
    value = value.strip()
    return any(option in value for option in _CONSTRAINED_OPTIONS)


def _highlighted_sections(value: str, args: Mapping[str, Any]) -> bool:
    single = sum(1 for match in re.findall(r"\*[^\n\*]*\*", value) if match.strip("*").strip())
    double = sum(
        1 for match in re.findall(r"\*\*[^\n\*]*\*\*", value) if match.removeprefix("**").removesuffix("**").strip()
    )
    return single + double >= _int_arg(args, "num_highlights", 0)


def _multiple_sections(value: str, args: Mapping[str, Any]) -> bool:
    splitter = _text_arg(args, "section_spliter").strip()
    sections = _pattern(r"\s?" + splitter + r"\s?\d+\s?").split(value)
    return len(sections) - 1 >= _int_arg(args, "num_sections", 0)


def _json_format(value: str, args: Mapping[str, Any]) -> bool:
    value = (
        value.strip()
        .removeprefix("```json")
        .removeprefix("```Json")
        .removeprefix("```JSON")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def _title(value: str, args: Mapping[str, Any]) -> bool:
    return any(title.lstrip("<").rstrip(">").strip() for title in re.findall(r"<<[^\n]+>>", value))


def _two_responses(value: str, args: Mapping[str, Any]) -> bool:
    responses = value.split("******")
    valid = []
    for index, response in enumerate(responses):
        if response.strip():
            valid.append(response)
        elif index not in (0, len(responses) - 1):
            return False
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def _end_checker(value: str, args: Mapping[str, Any]) -> bool:
    return value.strip().strip('"').lower().endswith(_text_arg(args, "end_phrase").strip().lower())


def _quotation(value: str, args: Mapping[str, Any]) -> bool:
    value = value.strip()
    return len(value) > 1 and value[0] == '"' and value[-1] == '"'


def _repeat_phrase(value: str, args: Mapping[str, Any]) -> bool:
    reference = _text_arg(args, "phrase").strip().split()
    repeats = _int_arg(args, "small_n", 1)
    found = _pattern(rf"{reference[0]} .*? {reference[-1]}").findall(value)
    if len(found) != repeats:
        return False
    differences = 0
    for phrase in found:
        words = phrase.split()
        if len(words) != len(reference):
            return False
        differences = sum(1 for word, expected in zip(words, reference, strict=True) if word != expected)
        if differences > 1:
            return False
    return differences == 1


def _star_paragraphs(value: str, args: Mapping[str, Any]) -> bool:
    return _star_paragraph_count(value) == _int_arg(args, "num_paragraphs", 0)


def _two_star_paragraphs(value: str, args: Mapping[str, Any]) -> bool:
    return _star_paragraph_count(value) == 2


def _two_blank_line_paragraphs(value: str, args: Mapping[str, Any]) -> bool:
    paragraphs = re.split(r"\n\n", value)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index in (0, len(paragraphs) - 1):
                count -= 1
            else:
                return False
    return count == 2


def _nth_paragraph_first_word(value: str, args: Mapping[str, Any]) -> bool:
    expected_count = _int_arg(args, "num_paragraphs", 0)
    nth = _int_arg(args, "nth_paragraph", 1)
    if nth > expected_count:
        raise ValueError(f"instruction argument 'nth_paragraph' {nth} exceeds 'num_paragraphs' {expected_count}")
    expected_word = _text_arg(args, "first_word").lower()
    paragraphs = re.split(r"\n\n", value)
    count = sum(1 for paragraph in paragraphs if paragraph.strip())
    if nth > count:
        return False
    paragraph = paragraphs[nth - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    first_word = ""
    for letter in word:
        if letter in _FIRST_WORD_PUNCTUATION:
            break
        first_word += letter.lower()
    return count == expected_count and first_word == expected_word


def _number_words(value: str, args: Mapping[str, Any]) -> bool:
    threshold = _int_arg(args, "num_words", 0)
    return _compare(len(re.findall(r"\w+", value)), _relation_arg(args, "relation"), threshold)


def _first_word_of_answer(value: str, args: Mapping[str, Any]) -> bool:
    expected = _text_arg(args, "first_word").strip()
    words = value.split()
    return bool(words) and words[0].strip().lower() == expected.lower()


def _first_word_of_sentences(value: str, args: Mapping[str, Any]) -> bool:
    expected = _text_arg(args, "first_word").strip().lower()
    return all(
        sentence.strip() and sentence.split()[0].lower() == expected for sentence in _split_into_sentences(value)
    )


def _last_word(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.split()[-1].strip()).lower()


def _last_word_of_sentences(value: str, args: Mapping[str, Any]) -> bool:
    expected = _text_arg(args, "last_word").strip().lower()
    return all(sentence.strip() and _last_word(sentence) == expected for sentence in _split_into_sentences(value))


def _last_word_of_answer(value: str, args: Mapping[str, Any]) -> bool:
    """False on a blank response, where the reference raises and its caller scores the row 0."""
    expected = _text_arg(args, "last_word").strip().lower()
    return bool(value.split()) and _last_word(value) == expected


def _bigram_wrapping(value: str, args: Mapping[str, Any]) -> bool:
    words = value.split()
    return all(words[i].startswith("<<") and words[i + 1].endswith(">>") for i in range(0, len(words) - 1, 2))


def _square_brackets(value: str, args: Mapping[str, Any]) -> bool:
    return all(word.startswith("[") and word.endswith("]") for word in value.split())


def _palindrome(value: str, args: Mapping[str, Any]) -> bool:
    return any(word == word[::-1] for word in value.split())


def _sentence_hyphens(value: str, args: Mapping[str, Any]) -> bool:
    gold = _split_into_sentences(value.replace("-", " "))
    return all(
        sentence.strip() == sentence and sentence == expected
        for sentence, expected in zip(value.split("-"), gold, strict=False)
    )


_CHECKS: Mapping[str, tuple[_Check, frozenset[str]]] = types.MappingProxyType(
    {
        "keywords:existence": (_keyword_existence, frozenset({"keywords"})),
        "keywords:frequency": (_keyword_frequency, frozenset({"keyword", "frequency", "relation"})),
        "keywords:word_count_different_numbers": (_keyword_frequency, frozenset({"keyword", "frequency", "relation"})),
        "keywords:word_once": (_keyword_once, frozenset({"keyword"})),
        "keywords:forbidden_words": (_forbidden_words, frozenset({"forbidden_words"})),
        "keywords:letter_frequency": (_letter_frequency, frozenset({"letter", "let_frequency", "let_relation"})),
        "letters:letter_counting2": (_letter_frequency, frozenset({"letter", "let_frequency", "let_relation"})),
        "keywords:no_adjacent_consecutive": (_no_adjacent_consecutive, frozenset()),
        "keywords:palindrome": (_palindrome, frozenset()),
        "punctuation:no_comma": (_no_comma, frozenset()),
        "punctuation:punctuation_dot": (_no_dot, frozenset()),
        "punctuation:punctuation_exclamation": (_no_exclamation, frozenset()),
        "count:lowercase_counting": (_lowercase_counting, frozenset({"N"})),
        "letters:letter_counting": (_letter_counting, frozenset({"N", "relation"})),
        "detectable_content:number_placeholders": (_placeholders, frozenset({"num_placeholders"})),
        "detectable_content:postscript": (_postscript, frozenset({"postscript_marker"})),
        "detectable_format:number_bullet_lists": (_bullet_lists, frozenset({"num_bullets"})),
        "detectable_format:constrained_response": (_constrained_response, frozenset()),
        "detectable_format:number_highlighted_sections": (_highlighted_sections, frozenset({"num_highlights"})),
        "detectable_format:multiple_sections": (_multiple_sections, frozenset({"section_spliter", "num_sections"})),
        "detectable_format:json_format": (_json_format, frozenset()),
        "detectable_format:title": (_title, frozenset()),
        "detectable_format:bigram_wrapping": (_bigram_wrapping, frozenset()),
        "detectable_format:square_brackets": (_square_brackets, frozenset()),
        "detectable_format:sentence_hyphens": (_sentence_hyphens, frozenset()),
        "combination:two_responses": (_two_responses, frozenset()),
        "startend:end_checker": (_end_checker, frozenset({"end_phrase"})),
        "startend:quotation": (_quotation, frozenset()),
        "copy:repeat_phrase": (_repeat_phrase, frozenset({"phrase", "small_n"})),
        "paragraphs:paragraphs": (_two_star_paragraphs, frozenset()),
        "paragraphs:paragraphs2": (_two_blank_line_paragraphs, frozenset()),
        "length_constraints:number_paragraphs": (_star_paragraphs, frozenset({"num_paragraphs"})),
        "length_constraints:nth_paragraph_first_word": (
            _nth_paragraph_first_word,
            frozenset({"num_paragraphs", "nth_paragraph", "first_word"}),
        ),
        "length_constraints:number_words": (_number_words, frozenset({"num_words", "relation"})),
        "first_word:first_word_answer": (_first_word_of_answer, frozenset({"first_word"})),
        "first_word:first_word_sent": (_first_word_of_sentences, frozenset({"first_word"})),
        "last_word:last_word_answer": (_last_word_of_answer, frozenset({"last_word"})),
        "last_word:last_word_sent": (_last_word_of_sentences, frozenset({"last_word"})),
    }
)

SUPPORTED_INSTRUCTIONS = frozenset(_CHECKS)


def check_instruction(instruction_id: str, response: str, kwargs: dict[str, Any] | None) -> bool:
    """Whether ``response`` follows one instruction; ``None``-valued arguments count as absent, as in the reference
    caller. Raises ValueError for an unsupported id, an unknown argument, or an argument the reference would fill at
    random or reject."""
    if instruction_id not in _CHECKS:
        raise ValueError(f"instruction id {instruction_id!r} is not in SUPPORTED_INSTRUCTIONS")
    if kwargs is not None and not isinstance(kwargs, dict):
        raise ValueError(f"kwargs for {instruction_id!r} must be a dict or None, got {type(kwargs).__name__}")
    check, accepted = _CHECKS[instruction_id]
    args = {key: value for key, value in (kwargs or {}).items() if value is not None}
    unknown = set(args) - accepted
    if unknown:
        raise ValueError(f"{instruction_id!r} takes arguments {sorted(accepted)}, got unknown {sorted(unknown)}")
    return check(response, args)


def instruction_following_reward(
    response: str, instruction_ids: list[str], kwargs: list[dict[str, Any] | None]
) -> float:
    """1.0 when ``response`` follows every instruction of the row, else 0.0; raises ValueError on a malformed row."""
    if not instruction_ids or len(instruction_ids) != len(kwargs):
        raise ValueError(
            f"a row needs one kwargs entry per instruction id, got {len(instruction_ids)} ids and {len(kwargs)} kwargs"
        )
    results = [
        check_instruction(instruction_id, response, args)
        for instruction_id, args in zip(instruction_ids, kwargs, strict=True)
    ]
    return float(all(results))
