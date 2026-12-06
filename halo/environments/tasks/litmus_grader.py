"""Litmus molecular-property grading (NVIDIA Nemotron-RL-litmus-bench), NeMo-Gym ``litmus_agent``'s verifier: a
row-defined extraction regex and comparison rule scoring a response against ``expected_answer``. Standard library only,
so an offline evaluator scores with the grader training uses."""

import math
import re
from collections.abc import Callable
from typing import Any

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


def _normalized(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _parse_numeric(text: str) -> float | None:
    """The capture as a float, else its last number-like token."""
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        pass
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
    return float(_normalized(predicted) == _normalized(expected))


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
    double parentheses when absent), parsed by ``parsing_type``; ``None`` when nothing matches."""
    if output_regex is not None:
        pattern = re.compile(output_regex, re.S)
        if pattern.groups != 1:
            raise ValueError(f"Litmus output_regex={output_regex!r} needs exactly one capture group")
    else:
        name = answer_format or ("fmt_07" if use_box_format else "fmt_00")
        if name not in ANSWER_FORMATS:
            raise ValueError(f"Litmus answer_format={name!r} is not one of fmt_00..fmt_30")
        pattern = ANSWER_FORMATS[name]
    matches = pattern.findall(response.strip())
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
    return float(REWARD_RULES[rule_name](predicted, expected, **{"rel_tol": float_rel_tol, "abs_tol": float_abs_tol, **params}))
