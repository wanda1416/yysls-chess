"""保护 OCR 文本到题目/选项、模型回复到选项的解析契约。"""
from __future__ import annotations

import pytest
from lvjiang.apps.yysls_quiz.core.quiz import (
    OcrItem,
    QuizOption,
    QuizQuestion,
    build_messages,
    parse_items,
    resolve_answer,
)

QUESTION_BOX = (1150, 767, 1652, 810)
OPTION_BOXES = {
    "甲": (739, 956, 904, 1005),
    "乙": (1140, 956, 1265, 1005),
    "丙": (1506, 956, 1674, 1005),
    "丁": (1910, 956, 2042, 1005),
}
OPTION_TEXTS = {"甲": "五谷神", "乙": "天神", "丙": "土地神", "丁": "河神"}
SUBMIT_BOX = (2456, 1144, 2634, 1196)


def recorded_items() -> list[OcrItem]:
    """录像首帧的真实 OCR 结果（题目 + 四个选项 + 提交按钮）。"""
    items = [OcrItem("“社稷”中的“社”指的是？", QUESTION_BOX)]
    items.extend(
        OcrItem(f"{label}.{text}", OPTION_BOXES[label])
        for label, text in OPTION_TEXTS.items()
    )
    items.append(OcrItem("提交答案", SUBMIT_BOX))
    return items


def math_options() -> tuple[QuizOption, ...]:
    return (
        QuizOption("甲", "四千", (739, 956, 850, 1005)),
        QuizOption("乙", "四千六百", (1000, 956, 1180, 1005)),
        QuizOption("丙", "三千七百", (1290, 956, 1470, 1005)),
        QuizOption("丁", "四千三百", (1570, 956, 1760, 1005)),
    )


def land_options() -> tuple[QuizOption, ...]:
    return tuple(
        QuizOption(label, text, OPTION_BOXES[label])
        for label, text in OPTION_TEXTS.items()
    )


def test_parses_recorded_question_and_four_options():
    result = parse_items(recorded_items())

    assert result.status == "question"
    assert result.question is not None
    assert result.question.text == "“社稷”中的“社”指的是？"
    assert [option.label for option in result.question.options] == ["甲", "乙", "丙", "丁"]
    assert result.question.options[2].text == "土地神"
    assert result.question.options[2].box == OPTION_BOXES["丙"]


def test_waiting_screen_is_not_treated_as_question():
    items = [
        OcrItem("第9/25题", (1320, 732, 1476, 766)),
        OcrItem("出题中...", (1320, 789, 1482, 838)),
    ]
    assert parse_items(items).status == "waiting"


def test_revealed_screen_is_not_answered_again():
    items = recorded_items()
    items[0] = OcrItem("答案：土地神 用时：6.87秒", (900, 790, 1900, 840))
    assert parse_items(items).status == "revealed"


def test_missing_option_falls_back_to_unreadable():
    items = recorded_items()
    items = [item for item in items if not item.text.startswith("丁.")]
    assert parse_items(items).status == "unreadable"


def test_question_starting_with_label_is_not_mistaken_for_option():
    items = [
        OcrItem("甲军有四千人，乙军有多少人？", (1000, 767, 1600, 810)),
        *(OcrItem(f"{label}.{text}", box)
          for label, text, box in (
              ("甲", "四千", (739, 956, 850, 1005)),
              ("乙", "四千六百", (1000, 956, 1180, 1005)),
              ("丙", "三千七百", (1290, 956, 1470, 1005)),
              ("丁", "四千三百", (1570, 956, 1760, 1005)),
          )),
    ]
    result = parse_items(items)

    assert result.status == "question"
    assert result.question is not None
    assert result.question.text == "甲军有四千人，乙军有多少人？"
    assert result.question.options[0].text == "四千"


def test_split_label_and_text_on_same_line_are_merged():
    items = [
        OcrItem("“社稷”中的“社”指的是？", QUESTION_BOX),
        OcrItem("甲.", (739, 956, 782, 1005)),
        OcrItem("五谷神", (788, 958, 904, 1005)),
        OcrItem("乙.天神", OPTION_BOXES["乙"]),
        OcrItem("丙.土地神", OPTION_BOXES["丙"]),
        OcrItem("丁.河神", OPTION_BOXES["丁"]),
    ]
    result = parse_items(items)

    assert result.status == "question"
    assert result.question is not None
    assert result.question.options[0].text == "五谷神"


def test_hud_text_above_panel_is_not_part_of_question():
    items = recorded_items() + [
        OcrItem("当前得分", (2500, 300, 2700, 340)),
        OcrItem("退出", (2700, 100, 2780, 140)),
    ]
    result = parse_items(items)

    assert result.status == "question"
    assert result.question is not None
    assert result.question.text == "“社稷”中的“社”指的是？"


def test_long_options_do_not_merge_into_one_line():
    """实机长选项的框间距约 1.8 个字高，不能被当成同一行的标签+文本。"""
    items = [
        OcrItem("楷书笔法可归纳为“永字八法”，它讲的是？", (978, 761, 1802, 815)),
        OcrItem("甲.印章的刻法", (700, 959, 944, 1007)),
        OcrItem("乙.楷书基本笔画的写法", (1032, 955, 1378, 1005)),
        OcrItem("丙.字幅的布局章法", (1430, 961, 1752, 1007)),
        OcrItem("丁.碑帖的装裱", (1854, 961, 2100, 1007)),
        OcrItem("提交答案", (2430, 1145, 2640, 1199)),
    ]
    result = parse_items(items)

    assert result.status == "question"
    assert result.question is not None
    assert result.question.text == "楷书笔法可归纳为“永字八法”，它讲的是？"
    assert [option.text for option in result.question.options] == [
        "印章的刻法", "楷书基本笔画的写法", "字幅的布局章法", "碑帖的装裱",
    ]


def test_adjacent_options_are_split_by_label_not_gap():
    """选项框几乎贴在一起时，靠下一个标签判断新选项，不能按间距合并。"""
    items = [
        OcrItem("两军共计八千人，问甲军多少人？", (1000, 761, 1800, 815)),
        OcrItem("甲.四千", (700, 959, 900, 1007)),
        OcrItem("乙.四千六百", (908, 955, 1150, 1005)),
        OcrItem("丙.三千七百", (1156, 959, 1400, 1007)),
        OcrItem("丁.四千三百", (1406, 959, 1650, 1007)),
    ]
    result = parse_items(items)

    assert result.status == "question"
    assert result.question is not None
    assert [option.text for option in result.question.options] == [
        "四千", "四千六百", "三千七百", "四千三百",
    ]


@pytest.mark.parametrize(("reply", "expected"), [
    ("丙", "丙"),
    ("丙.土地神", "丙"),
    ("丙 土地神", "丙"),
    ("丙：土地神", "丙"),
    ("丙（土地神）", "丙"),
    ("答案是丙", "丙"),
    ("答案是土地神", "丙"),
    ("土地神", "丙"),
])
def test_answer_reply_is_normalized_to_label(reply, expected):
    answer = resolve_answer(reply, land_options())

    assert answer is not None
    assert answer.label == expected
    assert answer.text == OPTION_TEXTS[expected]


@pytest.mark.parametrize("reply", ["", "不知道", "甲、乙、丙、丁", "123"])
def test_unusable_reply_returns_none(reply):
    assert resolve_answer(reply, land_options()) is None


def test_longest_option_text_wins_when_texts_nest():
    answer = resolve_answer("四千六百", math_options())

    assert answer is not None
    assert (answer.label, answer.text) == ("乙", "四千六百")


def test_prompt_contains_question_and_labeled_options():
    question = QuizQuestion("“社稷”中的“社”指的是？", land_options())
    messages = build_messages(question)

    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    user_text = messages[1]["content"]
    assert "“社稷”中的“社”指的是？" in user_text
    for label, text in OPTION_TEXTS.items():
        assert f"{label}.{text}" in user_text
