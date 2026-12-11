"""Litmus molecular-property grading (NVIDIA Nemotron-RL-litmus-bench), NeMo-Gym ``litmus_agent``'s verifier: a
row-defined extraction regex and comparison rule scoring a response against ``expected_answer``. Standard library only,
so an offline evaluator scores with the grader training uses."""

import math
import re
from collections.abc import Callable
from typing import Any

from halo.rewards.graders.matching import extract_last_boxed

FLOAT, BOOL, STRING = "float", "bool", "string"
ANSWER_TYPES = (FLOAT, BOOL, STRING)

_PROPERTY_TYPE_TO_ANSWER_TYPE = {"float": FLOAT, "count": FLOAT, "fragment": FLOAT, "bool": BOOL, "presence": BOOL}
_LEGACY_DISCRETE_PROPERTY_TYPES = frozenset({"count", "fragment", "bool", "presence"})
_TRUE_TOKENS = frozenset({"1", "1.0", "true", "yes", "present", "t", "y"})
_FALSE_TOKENS = frozenset({"0", "0.0", "false", "no", "absent", "f", "n"})
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
ANSWER_FORMATS: dict[str, re.Pattern[str]] = {
    "fmt_00": re.compile(r"\(\((.*?)\)\)", re.S),
    "fmt_01": re.compile(r"\(Answer:\s*(.+?)\)", re.S),
    "fmt_02": re.compile(r"Final answer:\s*\((.+?)\)", re.S),
    "fmt_03": re.compile(r"Answer is\s*\[(.+?)\]", re.S),
    "fmt_04": re.compile(r"\[Answer:\s*(.+?)\]", re.S),
    "fmt_05": re.compile(r"\[\[(.+?)\]\]", re.S),
    "fmt_06": re.compile(r"Correct Answer:\s*\[(.+?)\]", re.S),
    "fmt_07": re.compile(r"\\boxed\{(.+?)\}", re.S),
    "fmt_08": re.compile(r"\\boxed\{(.+?)\}", re.S),
    "fmt_09": re.compile(r"\{\{(.+?)\}\}", re.S),
    "fmt_10": re.compile(r"Answer Value:\s*\{(.+?)\}", re.S),
    "fmt_11": re.compile(r"<<(.+?)>>", re.S),
    "fmt_12": re.compile(r"<<(.+?)>>", re.S),
    "fmt_13": re.compile(r"<(.+?)>", re.S),
    "fmt_14": re.compile(r"<Answer:\s*(.+?)>", re.S),
    "fmt_15": re.compile(r"<final_answer>\s*(.+?)\s*</final_answer>", re.S),
    "fmt_16": re.compile(r"Final Answer:\s*\|\|(.+?)\|\|", re.S),
    "fmt_17": re.compile(r"The answer is:\s*\|(.+?)\|", re.S),
    "fmt_18": re.compile(r"\*\*Answer:\s*(.+?)\*\*", re.S),
    "fmt_19": re.compile(r"\*\*Final answer is:\s*(.+?)\*\*", re.S),
    "fmt_20": re.compile(r"Answer:\s*\*(.+?)\*", re.S),
    "fmt_21": re.compile(r"## Answer:\s*(.+?)\s*##", re.S),
    "fmt_22": re.compile(r"ANSWER IS\s*(.+)"),
    "fmt_23": re.compile(r"Response:\s*(.+)"),
    "fmt_24": re.compile(r"Final Answer\s*->\s*(.+)"),
    "fmt_25": re.compile(r"Final value is:\s*(.+)"),
    "fmt_26": re.compile(r"Correct Answer >>\s*(.+)"),
    "fmt_27": re.compile(r"Answer Value:\s*(.+)"),
    "fmt_28": re.compile(r"Final Answer\s*=\s*(.+)"),
    "fmt_29": re.compile(r"Correct answer is\s*(.+)"),
    "fmt_30": re.compile(r"Final Answer:\s*(.+)"),
}
# Read by brace depth, since a LaTeX answer nests braces the formats' lazy ``\boxed\{(.+?)\}`` would cut.
BOXED_FORMATS = ("fmt_07", "fmt_08")

_LATEX_TEXT_COMMAND_RE = re.compile(r"\\(?:text|textrm|mathrm|mathbf|textbf|mbox|operatorname|unit)\s*\{([^{}]*)\}")
_LATEX_THOUSANDS_RE = re.compile(r"(?<=\d)(?:,|\{,\}|\\,)(?=\d{3}(?!\d))")
_LATEX_NOISE_RE = re.compile(r"\\(?:left|right|displaystyle)(?![A-Za-z])|\\[,;:! ]|\^\s*\{?\s*\\circ\s*\}?|\\%|[$~%°]")
_LATEX_RELATION_RE = re.compile(r"=|\\approx(?![A-Za-z])|≈")
_LATEX_INDEX_RE = re.compile(r"[\^_]\s*(?:\{[^{}]*\}|[-+]?\d+)")
_UNSIGNED_NUMBER = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_MULTIPLY = ("\\times", "\\cdot", "*", "×", "·")
_DIVIDE = ("\\div", "/", "÷")
_IMPLICIT_FACTOR_STARTS = ("\\sqrt", "\\frac", "\\dfrac", "\\tfrac", "\\pi", "π", "(", "{")
_JSON_ANSWER_RE = re.compile(r'"(?:final_)?answer"\s*:\s*(?:"([^"\n]*)"|([^\s,}"][^,}\n]*))')
_STRING_MARKUP = "*_`'\" "
_CHOICE_LETTER_RE = re.compile(r"[(\[]?([a-z])(?:[)\].:](?:\s.*)?)?", re.S)


def _normalized(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


class _LatexArithmetic:
    """Recursive-descent reader of one arithmetic value written in LaTeX or plain text: numbers, ``+ - * / ^``,
    ``\\times``/``\\cdot``/``\\div``, groups, ``\\frac``/``\\dfrac``/``\\tfrac``, ``\\sqrt[n]{}``, ``\\pi`` and
    implicit products (``12\\sqrt{2}``). Raises ``ValueError`` on anything else, or on digits left after a unit."""

    def __init__(self, text: str) -> None:
        self.text, self.pos = text, 0

    def read(self) -> float:
        value = self._sum()
        rest = _LATEX_INDEX_RE.sub("", self.text[self.pos :]).strip()
        if any(char.isdigit() for char in rest) or rest[:1] in ("!", "\\", "^", "_", "."):
            raise ValueError(f"{self.text!r} holds more than one value")
        return value

    def _skip_space(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def _take(self, token: str) -> bool:
        self._skip_space()
        end = self.pos + len(token)
        if not self.text.startswith(token, self.pos):
            return False
        if token[-1].isalpha() and end < len(self.text) and self.text[end].isalpha():
            return False
        self.pos = end
        return True

    def _expect(self, token: str) -> None:
        if not self._take(token):
            raise ValueError(f"expected {token!r} at {self.pos} of {self.text!r}")

    def _sum(self) -> float:
        value = self._product()
        while True:
            if self._take("+"):
                value += self._product()
            elif self._take("-"):
                value -= self._product()
            else:
                return value

    def _product(self) -> float:
        value = self._signed()
        while True:
            if any(self._take(op) for op in _MULTIPLY):
                value *= self._signed()
            elif any(self._take(op) for op in _DIVIDE):
                value /= self._signed()
            elif any(self.text.startswith(op, self.pos) for op in _IMPLICIT_FACTOR_STARTS):
                start = self.pos
                try:
                    value *= self._power()
                except ValueError:
                    # A trailing group that is no factor, such as ``(approx.)``, ends the value instead.
                    self.pos = start
                    return value
            else:
                return value

    def _signed(self) -> float:
        if self._take("-"):
            return -self._signed()
        if self._take("+"):
            return self._signed()
        return self._power()

    def _power(self) -> float:
        base = self._atom()
        if self._take("^") or self._take("**"):
            return math.pow(base, self._argument(whole_number=True))
        return base

    def _argument(self, *, whole_number: bool) -> float:
        """A braced group, else a plain-text exponent (``10^-4``), else LaTeX's one-character argument (``\\frac12``)."""
        if self._take("{"):
            value = self._sum()
            self._expect("}")
            return value
        if whole_number:
            return self._signed()
        if self.pos < len(self.text) and self.text[self.pos].isdigit():
            self.pos += 1
            return float(self.text[self.pos - 1])
        return self._atom()

    def _atom(self) -> float:
        self._skip_space()
        number = _UNSIGNED_NUMBER.match(self.text, self.pos)
        if number is not None:
            self.pos = number.end()
            return float(number.group())
        for opening, closing in (("(", ")"), ("{", "}")):
            if self._take(opening):
                value = self._sum()
                self._expect(closing)
                return value
        if self._take("\\frac") or self._take("\\dfrac") or self._take("\\tfrac"):
            numerator = self._argument(whole_number=False)
            return numerator / self._argument(whole_number=False)
        if self._take("\\sqrt"):
            index = None
            if self._take("["):
                index = self._sum()
                self._expect("]")
            radicand = self._argument(whole_number=False)
            return math.sqrt(radicand) if index is None else math.pow(radicand, 1.0 / index)
        if self._take("\\pi") or self._take("π"):
            return math.pi
        raise ValueError(f"no value at {self.pos} of {self.text!r}")


def _read_arithmetic(text: str) -> float | None:
    """The one value an answer states after its last ``=``/``\\approx``, ``None`` when it states no single value."""
    text = _LATEX_TEXT_COMMAND_RE.sub(r" \1 ", _LATEX_THOUSANDS_RE.sub("", text.replace("\N{MINUS SIGN}", "-")))
    text = _LATEX_RELATION_RE.split(_LATEX_NOISE_RE.sub(" ", text))[-1]
    try:
        return _LatexArithmetic(text).read()
    except (ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return None


def _parse_numeric(text: str) -> float | None:
    """The capture as a float, else as one arithmetic value (:class:`_LatexArithmetic`), else its last number-like
    token."""
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        pass
    value = _read_arithmetic(text)
    if value is not None:
        return value
    numbers = _NUMBER.findall(text)
    return float(numbers[-1]) if numbers else None


def _parse_bool(text: str) -> float | None:
    token = text.strip().lower()
    if token in _TRUE_TOKENS:
        return 1.0
    if token in _FALSE_TOKENS:
        return 0.0
    number = _parse_numeric(token)
    return None if number is None else float(number != 0.0)


def _rule_exact(predicted, expected, **_) -> float:
    return float(round(float(predicted)) == round(float(expected)))


def _rule_isclose(predicted, expected, *, rel_tol: float = 1e-6, abs_tol: float = 1e-6, **_) -> float:
    return float(math.isclose(float(predicted), float(expected), rel_tol=rel_tol, abs_tol=abs_tol))


def _rule_abs_window(predicted, expected, *, abs_tol: float = 0.0, **_) -> float:
    return float(abs(float(predicted) - float(expected)) <= abs_tol)


def _rule_rel_window(predicted, expected, *, rel_tol: float = 0.0, **_) -> float:
    return float(abs(float(predicted) - float(expected)) <= abs(rel_tol * float(expected)))


def _rule_bool_eq(predicted, expected, **_) -> float:
    expected_bool = _parse_bool(str(expected))
    return float(expected_bool is not None and float(predicted) == expected_bool)


def _rule_string_eq(predicted, expected, **_) -> float:
    """Markdown, quotes and a closing period around the answer are ignored; a one-letter choice also reads from
    ``(D)``, ``D)`` or ``D: ...``."""
    got = _normalized(str(predicted).strip(_STRING_MARKUP).rstrip(".").strip(_STRING_MARKUP))
    want = _normalized(expected)
    if got == want:
        return 1.0
    if len(want) == 1 and want.isalpha():
        choice = _CHOICE_LETTER_RE.fullmatch(got)
        return float(choice is not None and choice.group(1) == want)
    return 0.0


REWARD_RULES: dict[str, Callable[..., float]] = {
    "exact": _rule_exact,
    "isclose": _rule_isclose,
    "abs_window": _rule_abs_window,
    "rel_window": _rule_rel_window,
    "bool_eq": _rule_bool_eq,
    "string_eq": _rule_string_eq,
}
_DEFAULT_RULE = {FLOAT: "isclose", BOOL: "bool_eq", STRING: "string_eq"}


def resolve_contract(row: dict[str, Any]) -> tuple[str, str, dict[str, Any] | None]:
    """``(answer_type, parsing_type, match)`` of a row. A legacy row (``property_type``, no ``answer_type``) parses as
    a number, and its discrete kinds match rounded-exactly unless the row names a rule. Raises on an unknown type."""
    answer_type, property_type, match = row.get("answer_type"), row.get("property_type"), row.get("match")
    if answer_type:
        if answer_type not in ANSWER_TYPES:
            raise ValueError(f"Litmus answer_type={answer_type!r} is not one of {ANSWER_TYPES}")
        return answer_type, answer_type, match
    resolved = _PROPERTY_TYPE_TO_ANSWER_TYPE.get(property_type) if isinstance(property_type, str) else None
    if resolved is None:
        raise ValueError(
            f"Litmus row has no answer_type and property_type={property_type!r} maps to none of {ANSWER_TYPES}"
        )
    if property_type in _LEGACY_DISCRETE_PROPERTY_TYPES:
        return resolved, FLOAT, match or {"rule": "exact"}
    return resolved, resolved, match


def extract_predicted_value(
    response: str,
    parsing_type: str,
    *,
    output_regex: str | None = None,
    answer_format: str | None = None,
    use_box_format: bool = False,
) -> float | str | None:
    """The last match of the row's ``output_regex``, else of its ``answer_format`` (``fmt_07`` boxed or ``fmt_00``
    double parentheses when absent; a boxed format reads its last balanced box), else a JSON ``"answer"`` value,
    parsed by ``parsing_type``; ``None`` when nothing matches. A Unicode minus reads as ``-`` and ``$`` is ignored."""
    response = response.replace("\N{MINUS SIGN}", "-").replace("$", "")
    if output_regex is not None:
        pattern = re.compile(output_regex, re.S)
        if pattern.groups != 1:
            raise ValueError(f"Litmus output_regex={output_regex!r} needs exactly one capture group")
        matches = pattern.findall(response.strip())
    else:
        name = answer_format or ("fmt_07" if use_box_format else "fmt_00")
        if name not in ANSWER_FORMATS:
            raise ValueError(f"Litmus answer_format={name!r} is not one of fmt_00..fmt_30")
        if name in BOXED_FORMATS:
            boxed = extract_last_boxed(response)
            matches = [] if boxed is None else [boxed]
        else:
            matches = ANSWER_FORMATS[name].findall(response.strip())
    if not matches:
        matches = _JSON_ANSWER_RE.findall(response)
    if not matches:
        return None
    last = matches[-1]
    raw = (next((group for group in last if group), "") if isinstance(last, tuple) else last).strip()
    if parsing_type == STRING:
        return raw
    return _parse_bool(raw) if parsing_type == BOOL else _parse_numeric(raw)


def litmus_reward(
    response: str, expected: Any, row: dict[str, Any], *, float_rel_tol: float = 1e-6, float_abs_tol: float = 1e-6
) -> float:
    """The row's resolved rule on the extracted value: 0 for no value or NaN. Raises on an unknown rule."""
    answer_type, parsing_type, match = resolve_contract(row)
    predicted = extract_predicted_value(
        response,
        parsing_type,
        output_regex=row.get("output_regex"),
        answer_format=row.get("answer_format"),
        use_box_format=bool(row.get("use_box_format")),
    )
    if predicted is None or (isinstance(predicted, float) and math.isnan(predicted)):
        return 0.0
    if match:
        if not match.get("rule"):
            raise ValueError(f"Litmus match={match!r} must name a 'rule'")
        rule_name, params = match["rule"], {k: v for k, v in match.items() if k != "rule"}
    else:
        rule_name, params = _DEFAULT_RULE[answer_type], {}
    if rule_name not in REWARD_RULES:
        raise ValueError(f"Litmus reward rule {rule_name!r} is not one of {sorted(REWARD_RULES)}")
    return float(
        REWARD_RULES[rule_name](predicted, expected, **{"rel_tol": float_rel_tol, "abs_tol": float_abs_tol, **params})
    )
