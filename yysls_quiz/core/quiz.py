"""答题文本解析：OCR 文本 → 题目/选项，AI 回复 → 选项。"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

LABELS = ("甲", "乙", "丙", "丁")
#: 选项行形如「甲.五谷神」；OCR 偶尔丢点号，因此点号可选。
_OPTION_RE = re.compile(r"^([甲乙丙丁])\s*[.．、·:：]?\s*(.+)$")
#: 出题中过渡页顶部的「第 9/25 题」。
_PROGRESS_RE = re.compile(r"^第\s*\d+\s*/\s*\d+\s*题$")

SYSTEM_PROMPT = (
    "你在参加《燕云十六声》的活动答题。题目和四个选项来自游戏画面，"
    "选出唯一正确的一项。只输出一个汉字：甲、乙、丙、丁。"
    "不要输出解释、标点或其它文字。"
)


@dataclass(frozen=True)
class OcrItem:
    """一行 OCR 文本及其在原始帧中的像素框。"""

    text: str
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class QuizOption:
    label: str
    text: str
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class QuizQuestion:
    text: str
    options: tuple[QuizOption, ...]


@dataclass(frozen=True)
class QuizAnswer:
    label: str
    text: str
    raw: str


@dataclass(frozen=True)
class ParseResult:
    status: Literal["question", "waiting", "revealed", "unreadable"]
    question: QuizQuestion | None = None


def merge_lines(items: list[OcrItem]) -> list[OcrItem]:
    """把同一视觉行、且水平紧邻的多个 OCR 框合并成一行文本。

    同一行上的四个选项框彼此隔得很远，不能拼成一行；只有标签与文本被拆开
    （间隔接近一个字高）时才合并。
    """
    if not items:
        return []
    ordered = sorted(items, key=lambda item: (_center_y(item.box), item.box[0]))
    rows: list[list[OcrItem]] = []
    for item in ordered:
        for row in rows:
            row_center = sum(_center_y(entry.box) for entry in row) / len(row)
            row_height = max(_height(entry.box) for entry in row)
            tolerance = max(_height(item.box), row_height) * 0.5
            if abs(_center_y(item.box) - row_center) <= tolerance:
                row.append(item)
                break
        else:
            rows.append([item])

    merged: list[OcrItem] = []
    for row in rows:
        row.sort(key=lambda entry: entry.box[0])
        segment = [row[0]]
        for item in row[1:]:
            segment_right = max(entry.box[2] for entry in segment)
            segment_height = max(_height(entry.box) for entry in segment)
            gap = item.box[0] - segment_right
            # 选项文本会随题目变长，相邻选项框可能只隔半个字高；只要新框
            # 又带一个标签（甲/乙/丙/丁），就说明它是下一个选项，不能再拼。
            next_label = _starts_with_label(item.text)
            segment_has_label = any(_starts_with_label(entry.text) for entry in segment)
            if gap <= max(_height(item.box), segment_height) and not (
                    next_label and segment_has_label):
                segment.append(item)
            else:
                merged.append(_merge_segment(segment))
                segment = [item]
        merged.append(_merge_segment(segment))

    merged.sort(key=lambda item: (_center_y(item.box), item.box[0]))
    return merged


def _merge_segment(segment: list[OcrItem]) -> OcrItem:
    segment.sort(key=lambda entry: entry.box[0])
    box = (
        min(entry.box[0] for entry in segment),
        min(entry.box[1] for entry in segment),
        max(entry.box[2] for entry in segment),
        max(entry.box[3] for entry in segment),
    )
    return OcrItem("".join(entry.text for entry in segment), box)


def _starts_with_label(text: str) -> bool:
    cleaned = text.strip()
    return bool(cleaned) and cleaned[0] in LABELS


def parse_items(items: list[OcrItem]) -> ParseResult:
    """把一帧 OCR 结果解析成题目、等待、已提交或不可识别。"""
    lines = merge_lines([item for item in items if item.text.strip()])
    joined = "".join(item.text for item in lines)
    if "出题中" in joined:
        return ParseResult("waiting")
    if any(item.text.startswith("答案") for item in lines) and "用时" in joined:
        return ParseResult("revealed")

    candidates: list[tuple[str, str, OcrItem]] = []
    for item in lines:
        match = _OPTION_RE.match(item.text.strip())
        if match and match.group(2).strip():
            candidates.append((match.group(1), match.group(2).strip(), item))
    group = _option_group(candidates)
    if group is None:
        return ParseResult("unreadable")

    options = tuple(
        QuizOption(label, text, item.box)
        for label, text, item in sorted(group, key=lambda entry: LABELS.index(entry[0]))
    )
    option_item_ids = {id(item) for _label, _text, item in group}
    option_top = min(option.box[1] for option in options)
    # 全帧兜底时会把顶部玩家名/得分等 HUD 一起识别进来；题目紧贴选项上方，
    # 距选项过远的文本不是题目。
    option_height = max(option.box[3] - option.box[1] for option in options)
    question_floor = option_top - option_height * 6
    question_items = [
        item for item in lines
        if id(item) not in option_item_ids
        and not _PROGRESS_RE.match(item.text.strip())
        and question_floor <= item.box[3]
        and _center_y(item.box) < option_top
    ]
    if not question_items:
        return ParseResult("unreadable")
    question_items.sort(key=lambda item: (item.box[1], item.box[0]))
    question_text = "".join(item.text for item in question_items).strip()
    question_text = question_text.removeprefix("题目：").strip()
    if not question_text:
        return ParseResult("unreadable")
    return ParseResult("question", QuizQuestion(question_text, options))


def resolve_answer(raw: str, options: Sequence[QuizOption]) -> QuizAnswer | None:
    """把模型回复归一为选项：标签、选项文本或「答案是 X」都接受。"""
    text = (raw or "").strip()
    if not text:
        return None
    label = _leading_label(text, options)
    if label is None:
        label = _text_match_label(text, options)
    if label is None:
        found = [name for name in LABELS if name in text]
        if len(found) == 1:
            label = found[0]
    if label is None:
        return None
    option = next(option for option in options if option.label == label)
    return QuizAnswer(option.label, option.text, text)


def build_messages(question: QuizQuestion) -> list[dict[str, str]]:
    """构造 Chat Completions 消息：只给题目与四个带标签的选项。"""
    lines = [f"题目：{question.text}", "选项："]
    lines.extend(f"{option.label}.{option.text}" for option in question.options)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _leading_label(text: str, options: Sequence[QuizOption]) -> str | None:
    """开头就是标签，且后面为空或紧接该选项文本时才认。"""
    if not text or text[0] not in LABELS:
        return None
    label = text[0]
    rest = text[1:].lstrip(" .．、·:：,，;；")
    rest = rest.lstrip("（(【[「“\"'")
    if not rest:
        return label
    return next(
        (label for option in options
         if option.label == label and option.text and rest.startswith(option.text)),
        None,
    )


def _text_match_label(text: str, options: Sequence[QuizOption]) -> str | None:
    """回复里只命中一个选项文本时取它；「四千六百」优先于「四千」。"""
    hits = [option for option in options if option.text and option.text in text]
    if not hits:
        return None
    longest = max(len(option.text) for option in hits)
    best = [option for option in hits if len(option.text) == longest]
    return best[0].label if len(best) == 1 else None


def _option_group(
    candidates: list[tuple[str, str, OcrItem]],
) -> list[tuple[str, str, OcrItem]] | None:
    """选项是同一行上的四个标签；题目里以「甲」开头的句子不能被当成选项。"""
    if not candidates:
        return None
    groups: list[list[tuple[str, str, OcrItem]]] = []
    for candidate in sorted(candidates, key=lambda entry: _center_y(entry[2].box)):
        center = _center_y(candidate[2].box)
        for group in groups:
            group_center = sum(_center_y(entry[2].box) for entry in group) / len(group)
            group_height = max(_height(entry[2].box) for entry in group)
            tolerance = max(group_height, _height(candidate[2].box)) * 0.6
            if abs(center - group_center) <= tolerance:
                group.append(candidate)
                break
        else:
            groups.append([candidate])

    complete = [group for group in groups if len({entry[0] for entry in group}) == 4]
    if not complete:
        return None
    chosen: dict[str, tuple[str, str, OcrItem]] = {}
    for label, text, item in max(complete, key=lambda group: sum(len(e[1]) for e in group)):
        chosen.setdefault(label, (label, text, item))
    return list(chosen.values())


def _center_y(box: tuple[int, int, int, int]) -> float:
    return (box[1] + box[3]) / 2


def _height(box: tuple[int, int, int, int]) -> int:
    return max(1, box[3] - box[1])
