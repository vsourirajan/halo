"""The stdlib instruction-following checker grades each supported id as the verifiable-instructions reference does,
refuses ids and arguments it cannot reproduce, and scores a row 1.0 only when every instruction passes."""

import pytest

from halo.environments.tasks.instruction_following import (
    SUPPORTED_INSTRUCTIONS,
    check_instruction,
    instruction_following_reward,
)

_CASES = [
    ("keywords:existence", {"keywords": ["river", "stone"]}, "The River runs by a stone.", "The river runs by."),
    ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"}, "cat, concatenate", "one cat"),
    ("keywords:frequency", {"keyword": "dog", "frequency": 2, "relation": "less than"}, "a dog", "Dog and dog"),
    (
        "keywords:word_count_different_numbers",
        {"keyword": "tree", "frequency": 3, "relation": "less than"},
        "tree tree",
        "tree tree TREE",
    ),
    ("keywords:word_once", {"keyword": "moon"}, "The moon rose.", "Moon after moon."),
    ("keywords:forbidden_words", {"forbidden_words": ["red", "blue"]}, "A reddish sky.", "The sky was Blue."),
    (
        "keywords:letter_frequency",
        {"letter": "z", "let_frequency": 2, "let_relation": "at least"},
        "Zany zebra",
        "zebra",
    ),
    ("letters:letter_counting2", {"letter": "E", "let_frequency": 3, "let_relation": "less than"}, "tree", "Eeee"),
    ("keywords:no_adjacent_consecutive", None, "apple cherry egg", "apple Banana cherry"),
    ("keywords:palindrome", None, "noon came", "no such words here"),
    ("punctuation:no_comma", None, "Hello there", "Hello, there"),
    ("punctuation:punctuation_dot", None, "No dots here", "One dot."),
    ("punctuation:punctuation_exclamation", None, "Calm.", "Wow!"),
    ("count:lowercase_counting", {"N": 2}, "ONE two Three four", "one two three"),
    ("letters:letter_counting", {"N": 5, "relation": "less than"}, "abcd 123", "abcde"),
    ("detectable_content:number_placeholders", {"num_placeholders": 2}, "Dear [name], at [place].", "Dear [name]."),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Hi.\np.s. bye", "Hi.\nPS bye"),
    ("detectable_content:postscript", {"postscript_marker": "P.P.S"}, "Hi\nP. P. S more", "Hi\nP.S. more"),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* one\n- two", "* one\n* two\n* three"),
    ("detectable_format:constrained_response", None, " My answer is maybe. ", "My answer is perhaps."),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*one* and **two**", "*one* and ** **"),
    (
        "detectable_format:multiple_sections",
        {"section_spliter": "Section", "num_sections": 2},
        "Section 1\nA\nSection 2\nB",
        "Section 1\nA\nsection 2\nB",
    ),
    ("detectable_format:json_format", None, '```json\n{"a": 1}\n```', "{'a': 1}"),
    ("detectable_format:title", None, "<<My Title>>\nbody", "<< >>\nbody"),
    ("detectable_format:bigram_wrapping", None, "<<I am>> <<at home>>", "<<I am>> at home"),
    ("detectable_format:square_brackets", None, "[a] [b]", "[a] b"),
    ("detectable_format:sentence_hyphens", None, "I ran.-You hid.", "I ran. You hid."),
    ("combination:two_responses", None, "First answer.\n******\nSecond answer.", "Same.\n******\nSame."),
    (
        "startend:end_checker",
        {"end_phrase": "Any other questions?"},
        '"Thanks. any other questions?"',
        "Any other questions? Ok.",
    ),
    ("startend:quotation", None, '  "quoted"  ', '"unclosed'),
    (
        "copy:repeat_phrase",
        {"phrase": "The early bird catches the worm", "small_n": 2},
        "The early cat catches the worm, and The early bird eats the worm.",
        "The early bird catches the worm. The early bird catches the worm.",
    ),
    ("paragraphs:paragraphs", {}, "One.\n***\nTwo.", "One.\n***\n***\nTwo."),
    ("paragraphs:paragraphs2", {}, "One.\n\nTwo.", "One.\n\nTwo.\n\nThree."),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 3}, "A\n***\nB\n***\nC", "A\n***\nB"),
    (
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "Then"},
        'First part.\n\n"Then, more."',
        "First part.\n\nAfter that.",
    ),
    ("length_constraints:number_words", {"num_words": 3, "relation": "at least"}, "one two-three", "one two"),
    ("first_word:first_word_answer", {"first_word": "Hello"}, "  hello world", "Hello, world"),
    ("first_word:first_word_sent", {"first_word": "we"}, "We go. We stay!", "We go. They stay."),
    ("last_word:last_word_answer", {"last_word": "end"}, "This is the END!", "The end is near."),
    ("last_word:last_word_sent", {"last_word": "now"}, "Ask Dr. Smith now. Go now!", "Go now. Stop later."),
]


def test_every_supported_instruction_has_a_case():
    assert {case[0] for case in _CASES} == SUPPORTED_INSTRUCTIONS


@pytest.mark.parametrize(("instruction_id", "kwargs", "passing", "failing"), _CASES)
def test_check_passes_and_fails_by_hand(instruction_id, kwargs, passing, failing):
    assert check_instruction(instruction_id, passing, kwargs) is True
    assert check_instruction(instruction_id, failing, kwargs) is False


def test_a_row_scores_zero_when_either_instruction_fails():
    ids = ["punctuation:no_comma", "keywords:existence"]
    kwargs = [None, {"keywords": ["river"]}]
    assert instruction_following_reward("the river flows", ids, kwargs) == 1.0
    assert instruction_following_reward("the river, flows", ids, kwargs) == 0.0
    assert instruction_following_reward("the lake flows", ids, kwargs) == 0.0


def test_a_blank_response_has_no_last_word():
    assert check_instruction("last_word:last_word_answer", "  \n", {"last_word": "end"}) is False


@pytest.mark.parametrize(
    "instruction_id", ["language:response_language", "change_case:english_capital", "count:count_unique"]
)
def test_an_id_needing_a_language_model_or_tokenizer_is_refused(instruction_id):
    with pytest.raises(ValueError, match="SUPPORTED_INSTRUCTIONS"):
        check_instruction(instruction_id, "text", None)


@pytest.mark.parametrize(
    ("instruction_id", "kwargs"),
    [
        ("keywords:frequency", {"keyword": "cat", "frequency": 2}),
        ("keywords:frequency", {"keyword": "cat", "frequency": None, "relation": "at least"}),
        ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at most"}),
        ("count:lowercase_counting", {"N": 0}),
        ("keywords:existence", {"keywords": []}),
        ("keywords:letter_frequency", {"letter": "ab", "let_frequency": 1, "let_relation": "at least"}),
        ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 3, "first_word": "a"}),
        ("punctuation:no_comma", {"unexpected": 1}),
        ("keywords:word_once", {"keyword": "("}),
    ],
)
def test_an_argument_the_reference_would_randomize_or_reject_is_refused(instruction_id, kwargs):
    with pytest.raises(ValueError):
        check_instruction(instruction_id, "text", kwargs)


def test_a_row_with_mismatched_kwargs_is_refused():
    with pytest.raises(ValueError, match="one kwargs entry per instruction id"):
        instruction_following_reward("text", ["punctuation:no_comma"], [None, None])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
