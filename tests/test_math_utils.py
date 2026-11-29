import importlib.util
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[1] / "openrlhf/utils/math_utils.py"
_spec = importlib.util.spec_from_file_location("_math_utils_test", _path)
math_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(math_utils)


@pytest.mark.parametrize("response", [r"so the answer is $\boxed{7}$.", r"so the answer is $\fbox{7}$."])
def test_extract_boxed_answer_accepts_boxed_and_fbox(response):
    answer = math_utils.extract_boxed_answer(response)
    assert answer == "7"
    assert math_utils.grade_answer(answer, "7")


@pytest.mark.parametrize(
    "given,expected",
    [
        (r"\frac{1}{2+3}", "0.2"),
        (r"\frac{1+2}{5}", "0.6"),
        (r"\frac{1}{\frac{2}{3}}", "1.5"),
        (r"\frac{x+1}{2}", "(x+1)/2"),
        (r"\frac{2}{x+1}", "2/(x+1)"),
        (r"\frac{\frac{1}{2}+3}{5}", "0.7"),
        (r"\tfrac{1}{2+3}", "0.2"),
        (r"\dfrac{1+2}{5}", "0.6"),
    ],
)
def test_fraction_arguments_keep_their_arithmetic_grouping(given, expected):
    assert math_utils.grade_answer(given, expected)
    assert math_utils.grade_answer(expected, given)


@pytest.mark.parametrize(
    "given,incorrect",
    [
        (r"\frac{1}{2+3}", "3.5"),
        (r"\frac{1+2}{5}", "1.4"),
        (r"\frac{1}{\frac{2}{3}}", "1/6"),
        (r"\frac{x+1}{2}", "x+1/2"),
        (r"\frac{2}{x+1}", "2/x+1"),
    ],
)
def test_fraction_arguments_do_not_match_flattened_arithmetic(given, incorrect):
    assert not math_utils.grade_answer(given, incorrect)
    assert not math_utils.grade_answer(incorrect, given)


@pytest.mark.parametrize(
    "given,expected",
    [
        (r"2\frac{1}{2}", "2.5"),
        (r" 2 \frac{ 1 }{ 2 } ", "2.5"),
        (r"2\frac{+1}{2}", "2.5"),
        (r"2\frac{ + 1 }{ 2 }", "2.5"),
        (r"2\frac{ 1.5 }{ 2 }", "2.75"),
        (r"2\frac{-1}{2}", "1.5"),
        (r"2\frac{1}{-2}", "1.5"),
        (r"\frac{.5}{2}", "0.25"),
        (r"\frac{1}{2}", "0.5"),
        (r"\frac{-3}{4}", "-0.75"),
    ],
)
def test_numeric_fractions_and_mixed_numbers_keep_their_value(given, expected):
    assert math_utils.grade_answer(given, expected)
    assert math_utils.grade_answer(expected, given)


def test_math_reward_keeps_fraction_groups():
    import torch

    from examples.python.math_reward_func import reward_func

    result = reward_func(
        queries=[r"Answer: \boxed{\frac{1}{2+3}}", r"Answer: \boxed{\frac{1}{2+3}}"],
        prompts=["Answer: ", "Answer: "],
        labels=["3.5", "0.2"],
    )

    torch.testing.assert_close(result["rewards"], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(result["scores"], result["rewards"])
    torch.testing.assert_close(result["extra_logs"]["math_accuracy"], torch.tensor(0.5))
