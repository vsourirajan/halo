"""Deterministic golden and per-instruction violating responses for instruction-following rows. Each row's
instructions become requirements on one composed document; every response is graded by the strict checker before it
is returned, so a returned golden scores 1.0 and a returned violation fails exactly the instruction it targets."""

from __future__ import annotations

import dataclasses
import json
import math
import re
import types
from collections.abc import Callable, Mapping
from typing import Any

from halo.environments.tasks.instruction_following import check_instruction

_VOCABULARY = tuple(
    """
    amber anchor autumn basket breeze bright canyon cargo cedar charm cloud coral cotton craft dawn delta drift
    eagle ember engine fabric falcon field flint forest frost garden glow granite gravel harbor hollow honey island
    ivory jacket journey jolly jump kettle kingdom kind kiwi knot lantern lunar maple marble meadow mint moss
    nectar north oak orbit orchard paper pebble pilot plain quartz quick quilt quiet quiz raven ribbon river saddle
    salt shadow silver smoke spark storm summit timber trail tulip upland valley vast velvet violet vivid voyage
    walnut warm wavy window winter wool box fox wax axle yarn yonder zinc zone zigzag hymn crypt lynx myth
    """.split()
)
_DIGIT_WORDS = ("12", "34", "56", "78", "90", "13", "57", "80", "24", "68", "35", "79")
_PALINDROMES = ("level", "noon", "civic", "radar", "refer", "kayak", "madam", "stats", "1221")
_CONSTRAINED_SENTENCE = ("My", "answer", "is", "yes.")
_POSTSCRIPT_TOKENS = types.MappingProxyType({"P.S.": "P.S.", "P.P.S": "P.P.S."})
_ATTEMPTS = 10
_LAYOUTS = ((False, False), (True, False), (False, True), (True, True))


class _Conflict(Exception):
    """The row's requirements cannot hold together in one composed document."""


@dataclasses.dataclass(eq=False)
class _Slot:
    """A filler word chosen while the document is filled."""

    capital: bool = False
    prefix: str = ""
    suffix: str = ""


@dataclasses.dataclass(frozen=True)
class _Sep:
    """Whitespace between two tokens, or glue: ``""`` joins them and ``"-"`` joins them with a hyphen."""

    text: str


@dataclasses.dataclass
class _Needs:
    """What one composed response must satisfy: counted ranges, literal tokens and layout choices."""

    ranges: dict[tuple[str, str], tuple[int, int | None]] = dataclasses.field(default_factory=dict)
    literals: dict[str, str] = dataclasses.field(default_factory=dict)
    values: dict[str, Any] = dataclasses.field(default_factory=dict)

    def narrow(self, kind: str, key: str, low: int, high: int | None) -> None:
        old_low, old_high = self.ranges.get((kind, key), (0, None))
        low = max(low, old_low)
        high = old_high if high is None else high if old_high is None else min(high, old_high)
        if high is not None and high < low:
            raise _Conflict(f"{kind} {key!r}")
        self.ranges[(kind, key)] = (low, high)

    def count(self, pattern: str, literal: str, low: int, high: int | None) -> None:
        self.narrow("count", pattern, low, high)
        self.literals.setdefault(pattern, literal)

    def set(self, name: str, value: Any) -> None:
        if self.values.setdefault(name, value) != value:
            raise _Conflict(name)

    def get(self, name: str, default: Any = None) -> Any:
        return self.values.get(name, default)

    def low(self, kind: str, key: str = "") -> int:
        return self.ranges.get((kind, key), (0, None))[0]

    def high(self, kind: str, key: str = "") -> int | None:
        return self.ranges.get((kind, key), (0, None))[1]


@dataclasses.dataclass
class _Plan:
    """The adjustable sizes the fixpoint in :func:`_compose` tunes until every counted range holds."""

    sentences: int = 2
    words: int = 7
    inserts: dict[str, int] = dataclasses.field(default_factory=dict)
    extras: dict[str, int] = dataclasses.field(default_factory=dict)


def _relation_range(relation: str, threshold: int, flipped: bool) -> tuple[int, int | None]:
    below = (relation == "less than") != flipped
    return (0, threshold - 1) if below else (threshold, None)


def _only(negation: int | None, available: int) -> None:
    if negation is not None and negation >= available:
        raise _Conflict("no further violation")


def _existence(needs: _Needs, args: dict, negation: int | None) -> None:
    keywords = sorted(args["keywords"])
    _only(negation, len(keywords))
    for index, keyword in enumerate(keywords):
        needs.count(keyword, keyword, *((0, 0) if index == negation else (1, None)))


def _forbidden(needs: _Needs, args: dict, negation: int | None) -> None:
    words = sorted(set(args["forbidden_words"]))
    _only(negation, len(words))
    for index, word in enumerate(words):
        needs.count(r"\b" + word + r"\b", word, *((1, None) if index == negation else (0, 0)))


def _frequency(needs: _Needs, args: dict, negation: int | None) -> None:
    _only(negation, 1)
    keyword = args["keyword"].strip()
    needs.count(keyword, keyword, *_relation_range(args["relation"], args["frequency"], negation is not None))


def _once(needs: _Needs, args: dict, negation: int | None) -> None:
    _only(negation, 2)
    keyword = args["keyword"].strip()
    occurrences = {None: 1, 0: 0, 1: 2}[negation]
    needs.count(keyword, keyword, occurrences, occurrences)


def _letter(needs: _Needs, args: dict, negation: int | None) -> None:
    _only(negation, 1)
    low, high = _relation_range(args["let_relation"], args["let_frequency"], negation is not None)
    needs.narrow("letter", args["letter"].lower(), low, high)


def _character(character: str) -> Callable[[_Needs, dict, int | None], None]:
    def require(needs: _Needs, args: dict, negation: int | None) -> None:
        _only(negation, 1)
        needs.set(f"char:{character}", negation is not None)

    return require


def _flag(name: str) -> Callable[[_Needs, dict, int | None], None]:
    def require(needs: _Needs, args: dict, negation: int | None) -> None:
        _only(negation, 1)
        needs.set(name, negation is None)

    return require


def _no_adjacent(needs: _Needs, args: dict, negation: int | None) -> None:
    _only(negation, 1)
    needs.set("no_adjacent" if negation is None else "adjacent", True)


def _lowercase(needs: _Needs, args: dict, negation: int | None) -> None:
    _only(negation, 1)
    needs.narrow("lowercase", "", *((0, args["N"]) if negation is None else (args["N"] + 1, None)))


def _letter_total(needs: _Needs, args: dict, negation: int | None) -> None:
    _only(negation, 1)
    needs.narrow("letters", "", *_relation_range(args["relation"], args["N"], negation is not None))


def _at_least(kind: str, key: str) -> Callable[[_Needs, dict, int | None], None]:
    def require(needs: _Needs, args: dict, negation: int | None) -> None:
        _only(negation, 1 if args[key] > 0 else 0)
        needs.narrow(kind, "", *((args[key], None) if negation is None else (0, args[key] - 1)))

    return require


def _exactly(name: str, key: str | None, fixed: int | None = None) -> Callable[[_Needs, dict, int | None], None]:
    def require(needs: _Needs, args: dict, negation: int | None) -> None:
        target = fixed if key is None else args[key]
        options = [target] if negation is None else [n for n in (target + 1, target - 1) if n >= 0]
        _only(negation, len(options))
        needs.set(name, options[negation or 0])

    return require


def _postscript(needs: _Needs, args: dict, negation: int | None) -> None:
    _only(negation, 1)
    marker = args["postscript_marker"].strip()
    if marker not in _POSTSCRIPT_TOKENS:
        raise _Conflict("postscript marker")
    if negation is None:
        needs.set("postscript", _POSTSCRIPT_TOKENS[marker])


def _sections(needs: _Needs, args: dict, negation: int | None) -> None:
    _only(negation, 1 if args["num_sections"] > 0 else 0)
    needs.set("splitter", args["section_spliter"].strip())
    needs.set("sections", args["num_sections"] if negation is None else args["num_sections"] - 1)


def _word_value(name: str, key: str) -> Callable[[_Needs, dict, int | None], None]:
    def require(needs: _Needs, args: dict, negation: int | None) -> None:
        _only(negation, 1)
        if negation is None:
            needs.set(name, args[key].strip())

    return require


def _end_phrase(needs: _Needs, args: dict, negation: int | None) -> None:
    _only(negation, 1)
    if negation is None:
        needs.set("end", args["end_phrase"].strip())


def _repeat(needs: _Needs, args: dict, negation: int | None) -> None:
    _only(negation, 2)
    phrase, count = args["phrase"].strip(), args["small_n"]
    if len(phrase.split()) < 3:
        raise _Conflict("phrase too short to change its centre")
    needs.set("repeat", {None: (phrase, count, 1), 0: (phrase, count, 0), 1: (phrase, count + 1, 1)}[negation])


def _nth_paragraph(needs: _Needs, args: dict, negation: int | None) -> None:
    _only(negation, 2)
    count, nth, word = args["num_paragraphs"], args["nth_paragraph"], args["first_word"].lower()
    needs.set("blank", count + 1 if negation == 1 else count)
    needs.set("paragraph_first", (nth, None if negation == 0 else word))


def _words(needs: _Needs, args: dict, negation: int | None) -> None:
    _only(negation, 1)
    needs.narrow("words", "", *_relation_range(args["relation"], args["num_words"], negation is not None))


_REQUIREMENTS: Mapping[str, Callable[[_Needs, dict, int | None], None]] = types.MappingProxyType(
    {
        "keywords:existence": _existence,
        "keywords:forbidden_words": _forbidden,
        "keywords:frequency": _frequency,
        "keywords:word_count_different_numbers": _frequency,
        "keywords:word_once": _once,
        "keywords:letter_frequency": _letter,
        "letters:letter_counting2": _letter,
        "keywords:no_adjacent_consecutive": _no_adjacent,
        "keywords:palindrome": _flag("palindrome"),
        "punctuation:no_comma": _character(","),
        "punctuation:punctuation_dot": _character("."),
        "punctuation:punctuation_exclamation": _character("!"),
        "count:lowercase_counting": _lowercase,
        "letters:letter_counting": _letter_total,
        "detectable_content:number_placeholders": _at_least("placeholders", "num_placeholders"),
        "detectable_content:postscript": _postscript,
        "detectable_format:number_bullet_lists": _exactly("bullets", "num_bullets"),
        "detectable_format:constrained_response": _flag("constrained"),
        "detectable_format:number_highlighted_sections": _at_least("highlights", "num_highlights"),
        "detectable_format:multiple_sections": _sections,
        "detectable_format:json_format": _flag("json"),
        "detectable_format:title": _flag("title"),
        "detectable_format:bigram_wrapping": _flag("bigram"),
        "detectable_format:square_brackets": _flag("square"),
        "detectable_format:sentence_hyphens": _flag("hyphens"),
        "combination:two_responses": _flag("two_responses"),
        "startend:end_checker": _end_phrase,
        "startend:quotation": _flag("quotation"),
        "copy:repeat_phrase": _repeat,
        "paragraphs:paragraphs": _exactly("star", None, 2),
        "paragraphs:paragraphs2": _exactly("blank", None, 2),
        "length_constraints:number_paragraphs": _exactly("star", "num_paragraphs"),
        "length_constraints:nth_paragraph_first_word": _nth_paragraph,
        "length_constraints:number_words": _words,
        "first_word:first_word_answer": _word_value("first_word", "first_word"),
        "first_word:first_word_sent": _word_value("sentence_first", "first_word"),
        "last_word:last_word_answer": _word_value("last_word", "last_word"),
        "last_word:last_word_sent": _word_value("sentence_last", "last_word"),
    }
)


def _fits(needs: _Needs, word: str) -> bool:
    """Whether ``word`` adds no counted keyword, no capped letter and no repeated-phrase anchor."""
    repeat = needs.get("repeat")
    anchors = [repeat[0].split()[0].lower(), repeat[0].split()[-1].lower()] if repeat else []
    return not (
        any(re.search(key, word, re.IGNORECASE) for (kind, key) in needs.ranges if kind == "count")
        or any(key in word for (kind, key), (_, high) in needs.ranges.items() if kind == "letter" and high is not None)
        or any(anchor in word for anchor in anchors)
    )


def _vocabulary(needs: _Needs, topic: str, digits: bool) -> list[str]:
    """Filler words that fit the row and are not palindromes, topic words first."""
    candidates = _DIGIT_WORDS if digits else (*re.findall(r"[a-z]{3,}", topic.lower()), *_VOCABULARY)
    return list(dict.fromkeys(word for word in candidates if word != word[::-1] and _fits(needs, word)))


class _Filler:
    """Hands out filler words in a fixed rotation, honouring the no-consecutive-initials rule."""

    def __init__(self, vocabulary: list[str], title_case: bool, no_adjacent: bool) -> None:
        self.vocabulary = vocabulary
        self.title_case = title_case
        self.no_adjacent = no_adjacent
        self.position = 0

    def case(self, word: str, capital: bool = False) -> str:
        return word.capitalize() if self.title_case or capital else word

    def word(
        self, capital: bool = False, before: str = "", after: str = "", prefix: str = "", suffix: str = ""
    ) -> str:
        for offset in range(len(self.vocabulary)):
            word = self.vocabulary[(self.position + offset) % len(self.vocabulary)]
            token = prefix + self.case(word, capital) + suffix
            if self.no_adjacent and (_consecutive(before, token) or _consecutive(token, after)):
                continue
            self.position += offset + 1
            return token
        raise _Conflict("no filler word fits between its neighbours")


def _consecutive(first: str, second: str) -> bool:
    return bool(first) and bool(second) and ord(second[0].lower()) - ord(first[0].lower()) == 1


def _phrase_variants(phrase: str, count: int, differences: int, filler: _Filler) -> list[list[str]]:
    words = phrase.split()
    centre = len(words) // 2
    variants = []
    for _ in range(count):
        variant = list(words)
        for _ in range(len(filler.vocabulary) + 1 if differences else 0):
            variant[centre] = filler.word()
            if variant[centre].lower() != words[centre].lower():
                break
        else:
            if differences:
                raise _Conflict("no replacement for the phrase centre")
        variants.append(variant)
    return variants


def _palindrome_token(needs: _Needs, filler: _Filler) -> str:
    for word in _PALINDROMES:
        if _fits(needs, word):
            return word.upper() if filler.title_case else word
    raise _Conflict("no palindrome fits")


def _adjacent_pair(filler: _Filler) -> list[str]:
    for first in filler.vocabulary:
        for second in filler.vocabulary:
            if ord(second[0]) - ord(first[0]) == 1:
                return [filler.case(first), filler.case(second)]
    raise _Conflict("no consecutive-initial pair")


def _middle_items(needs: _Needs, plan: _Plan, filler: _Filler, inline: bool) -> list[list[Any]]:
    items: list[list[Any]] = []
    for pattern, copies in plan.inserts.items():
        items += [[filler.case(needs.literals[pattern])] for _ in range(copies)]
    for letter, copies in plan.extras.items():
        word = max(filler.vocabulary, key=lambda candidate: candidate.count(letter))
        if letter not in word:
            raise _Conflict(f"no filler word carries {letter!r}")
        items += [[filler.case(word)] for _ in range(copies)]
    items += [[filler.word(prefix="[", suffix="]")] for _ in range(needs.low("placeholders"))]
    if needs.get("palindrome"):
        items.append([_palindrome_token(needs, filler)])
    if needs.get("adjacent"):
        items.append(_adjacent_pair(filler))
    if needs.get("repeat"):
        items += _phrase_variants(*needs.get("repeat"), filler)
    if inline and needs.get("title"):
        items.insert(0, [_Slot(capital=True, prefix="<<"), _Slot(capital=True, suffix=">>")])
    return items


def _sentence(head: Any, middle: list[list[Any]], tail: Any, size: int) -> list[Any]:
    body: list[Any] = []
    for item in middle:
        body += [_Slot(), *item]
    body += [_Slot() for _ in range(max(0, size - len(body) - 2))]
    return [head, *body, tail]


def _tail(word: str | None, terminator: str, filler: _Filler) -> Any:
    return _Slot(suffix=terminator) if word is None else filler.case(word) + terminator


def _boundary(kind: str, glued: bool) -> list[Any]:
    """The separator between two blocks: a blank line, a ``***`` divider, or the two-responses divider."""
    if kind == "blank":
        return [_Sep("\n\n")]
    marker = "******" if kind.startswith("response") else "***"
    before = _Sep("") if glued else _Sep("\n\n" if kind == "response:blank" else "\n")
    return [before, marker, _Sep("\n")]


def _drop_terminator(document: list[Any], terminator: str) -> None:
    last = next(index for index in range(len(document) - 1, -1, -1) if not isinstance(document[index], _Sep))
    item = document[last]
    if isinstance(item, _Slot):
        item.suffix = item.suffix.removesuffix(terminator)
    else:
        document[last] = item.removesuffix(terminator)


def _render(needs: _Needs, plan: _Plan, filler: _Filler, inline: bool, run_on: bool) -> str:
    """One document for ``needs``; ``inline`` embeds title, postscript, end phrase and headers in sentences, and
    ``run_on`` drops sentence terminators so the whole response reads as one sentence."""
    terminator = "" if run_on else "?" if needs.get("char:.") is False else "."
    glued = needs.get("palindrome") is False
    star, blank = needs.get("star"), needs.get("blank")
    if star == 0 or blank == 0:
        raise _Conflict("zero paragraphs")
    boundaries = ["blank"] * ((blank or 1) - 1) + ["star"] * ((star or 1) - 1)
    if needs.get("two_responses"):
        boundaries = boundaries or ["plain"]
        boundaries[len(boundaries) // 2] = "response:" + boundaries[len(boundaries) // 2]
    blocks = len(boundaries) + 1
    sections = needs.get("sections") or 0
    per_block = math.ceil(sections / blocks)
    highlights = needs.low("highlights")
    sentences = max(plan.sentences, per_block, math.ceil(highlights / blocks), 1)
    middle = _middle_items(needs, plan, filler, inline)
    slots = blocks * sentences
    shares = [middle[index::slots] for index in range(slots)]
    sentence_first, sentence_last = needs.get("sentence_first"), needs.get("sentence_last")
    first_word, last_word = needs.get("first_word"), needs.get("last_word")
    if first_word and sentence_first and first_word.lower() != sentence_first.lower():
        raise _Conflict("first word")
    paragraph_first = needs.get("paragraph_first")
    postscript, end, bullets = needs.get("postscript"), needs.get("end"), needs.get("bullets") or 0
    trailing_lines = not inline and bool(postscript or end)
    open_ends = inline and sentence_first is not None

    def head(block: int, index: int) -> Any:
        if block == 0 and index == 0 and first_word:
            return filler.case(first_word, capital=True)
        if index == 0 and paragraph_first and paragraph_first[0] == block + 1:
            return filler.case(paragraph_first[1], capital=True) if paragraph_first[1] else _Slot(capital=True)
        return filler.case(sentence_first, capital=True) if sentence_first else _Slot(capital=True)

    document: list[Any] = []
    if needs.get("constrained") and not inline:
        document += [*_CONSTRAINED_SENTENCE, _Sep("\n")]
    if needs.get("title") and not inline:
        document += [_Slot(capital=True, prefix="<<"), _Slot(capital=True, suffix=">>"), _Sep("\n")]
    section = 0
    for block in range(blocks):
        if block:
            if open_ends and boundaries[block - 1] != "blank":
                _drop_terminator(document, terminator)
            document += _boundary(boundaries[block - 1], glued)
        for index in range(sentences):
            header: list[Any] = []
            if section < sections and index < per_block:
                section += 1
                header = [needs.get("splitter"), *([_Sep("")] if glued else []), str(section)]
            final = block == blocks - 1 and index == sentences - 1
            share = list(shares[block * sentences + index])
            if final and inline and postscript:
                share.append([postscript])
            tail_word = (last_word if final and not trailing_lines else None) or sentence_last
            ends_inline = final and inline and bool(end)
            words = _sentence(
                head(block, index), share, _tail(tail_word, "" if ends_inline else terminator, filler), plan.words
            )
            if highlights and len(words) > 3:
                words[1] = _Slot(prefix="*", suffix="*")
                highlights -= 1
            if block == 0 and index == 0 and needs.get("char:,") is True:
                words[-2] = _Slot(suffix=",") if isinstance(words[-2], _Slot) else words[-2] + ","
            if block == 0 and index == 0 and needs.get("char:!") is True:
                words[-1] = (
                    _Slot(suffix="!") if isinstance(words[-1], _Slot) else words[-1].removesuffix(terminator) + "!"
                )
            if final and bullets:
                bullet = ["*", _Sep("")] if glued else ["*"]
                lines: list[Any] = []
                for _ in range(bullets):
                    lines += [_Sep("\n"), *bullet, _Slot(), _Slot()]
                words = [*words[:-1], *lines, words[-1]]
            if ends_inline:
                words += end.split()
            if block == 0 and index == 0 and inline and needs.get("constrained"):
                words = [*words[:-1], *_CONSTRAINED_SENTENCE]
            if header and inline:
                words = [words[0], _Sep("\n"), *header, _Sep("\n"), *words[1:]]
            elif header:
                words = [*header, _Sep("\n"), *words]
            if index:
                document.append(_Sep("\n" if header and not inline else "-" if needs.get("hyphens") else " "))
            document += words
    if highlights:
        raise _Conflict("too few sentences to highlight")
    if postscript and not inline:
        closing = (None if end else last_word) or sentence_last
        document += [_Sep("\n"), postscript, _Slot(), _Slot(), _Slot(), _tail(closing, terminator, filler)]
    if end and not inline:
        document += [_Sep("\n"), *end.split()]
    return _finish(needs, _fill(document, filler))


def _fill(document: list[Any], filler: _Filler) -> list[Any]:
    filled: list[Any] = []
    previous = ""
    for position, item in enumerate(document):
        if isinstance(item, _Slot):
            after = next((n for n in document[position + 1 :] if not isinstance(n, _Sep)), "")
            item = filler.word(
                item.capital, previous, after if isinstance(after, str) else "", item.prefix, item.suffix
            )
        if not isinstance(item, _Sep):
            previous = item
        filled.append(item)
    return filled


def _finish(needs: _Needs, document: list[Any]) -> str:
    tokens: list[str] = []
    separators: list[str] = []
    glue: str | None = None
    for item in document:
        if isinstance(item, _Sep):
            if item.text in ("", "-"):
                glue = item.text
            elif separators:
                separators[-1] = item.text
            continue
        if glue is not None and tokens:
            tokens[-1] += glue + item
        else:
            tokens.append(item)
            separators.append(" ")
        glue = None
    if needs.get("square"):
        tokens = [f"[{token}]" for token in tokens]
    if needs.get("bigram"):
        tokens = [f"<<{token}" if index % 2 == 0 else f"{token}>>" for index, token in enumerate(tokens)]
        if len(tokens) % 2:
            tokens[-1] = tokens[-1].removeprefix("<<")
    text = "".join(token + separator for token, separator in zip(tokens, separators, strict=True)).strip()
    if needs.get("json"):
        return json.dumps({"response": text} if needs.get("quotation") is False else text)
    return f'"{text}"' if needs.get("quotation") else text


def _compose(needs: _Needs, topic: str, inline: bool, run_on: bool) -> str | None:
    """Fill the document, then grow or trim its sizes until every counted range holds."""
    letters_high = needs.high("letters")
    vocabulary = _vocabulary(needs, topic, digits=letters_high is not None and letters_high < 60)
    if not vocabulary:
        return None
    title_case = needs.high("lowercase") is not None
    plan = _Plan(inserts={pattern: low for (kind, pattern), (low, _) in needs.ranges.items() if kind == "count"})
    for _ in range(_ATTEMPTS):
        filler = _Filler(vocabulary, title_case, bool(needs.get("no_adjacent")))
        try:
            text = _render(needs, plan, filler, inline, run_on)
        except _Conflict:
            return None
        settled = True
        for (kind, key), (low, high) in needs.ranges.items():
            if kind == "count":
                found = len(re.findall(key, text, flags=re.IGNORECASE))
            elif kind == "letter":
                found = text.lower().count(key)
            elif kind == "letters":
                found = len(re.findall(r"[a-zA-Z]", text))
            elif kind == "lowercase":
                found = len(re.findall(r"\b[a-z]+\b", text))
            elif kind == "words":
                found = len(re.findall(r"\w+", text))
            else:
                continue
            if found >= low and (high is None or found <= high):
                continue
            settled = False
            if kind == "count":
                plan.inserts[key] += low - found if found < low else high - found
                if plan.inserts[key] < 0:
                    return None
            elif kind == "letter" and found < low:
                plan.extras[key] = plan.extras.get(key, 0) + low - found
            elif kind == "words" and high is not None and found > high:
                if plan.sentences > 1:
                    plan.sentences -= 1
                elif plan.words > 4:
                    plan.words -= 1
                else:
                    return None
            elif found < low:
                plan.sentences += max(1, math.ceil((low - found) / (2 * plan.words)))
            else:
                return None
        if settled:
            return text
    return None


def _verdicts(instruction_ids: list[str], kwargs: list[dict | None], response: str) -> list[bool]:
    return [check_instruction(iid, response, args) for iid, args in zip(instruction_ids, kwargs, strict=True)]


def _build(instruction_ids: list[str], kwargs: list[dict | None], topic: str, violated: int | None) -> str | None:
    if len(instruction_ids) != len(kwargs):
        raise ValueError(f"{len(instruction_ids)} instruction ids but {len(kwargs)} kwargs")
    _verdicts(instruction_ids, kwargs, "")
    expected = [index != violated for index in range(len(instruction_ids))]
    cleaned = [{key: value for key, value in (args or {}).items() if value is not None} for args in kwargs]
    for negation in range(3) if violated is not None else [None]:
        needs = _Needs()
        try:
            for index, (iid, args) in enumerate(zip(instruction_ids, cleaned, strict=True)):
                _REQUIREMENTS[iid](needs, args, negation if index == violated else None)
        except _Conflict:
            continue
        for inline, run_on in _LAYOUTS:
            response = _compose(needs, topic, inline, run_on)
            if response is not None and _verdicts(instruction_ids, kwargs, response) == expected:
                return response
    return None


def golden_response(instruction_ids: list[str], kwargs: list[dict | None], topic: str) -> str | None:
    """A response following every instruction of the row, or None when the constructor cannot satisfy them all."""
    return _build(instruction_ids, kwargs, topic, None)


def violating_response(instruction_ids: list[str], kwargs: list[dict | None], index: int, topic: str) -> str | None:
    """A response following every instruction except the one at ``index``, or None when none can be built."""
    if not 0 <= index < len(instruction_ids):
        raise ValueError(f"index {index} is outside the row's {len(instruction_ids)} instructions")
    return _build(instruction_ids, kwargs, topic, index)
