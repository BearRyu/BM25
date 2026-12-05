"""Render the three Qwen output heads; all diagram labels describe computation."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
INK, MUTED = "#142D3A", "#435C67"
PALETTE = {"A": "#475C6B", "B": "#285D83", "C": "#006759"}


def selected_alpha(selection: Path, required: bool = True) -> float | None:
    if not required and not selection.exists():
        return None
    value = float(json.loads(selection.read_text(encoding="utf-8-sig"))["alpha"])
    if value not in (0, 0.25, 0.5, 0.75, 1):
        raise ValueError(f"Unexpected alpha in frozen development selection: {value}")
    return value


def korean_font() -> Path:
    for family in ("Noto Sans KR", "Noto Sans CJK KR", "Malgun Gothic",
                   "Apple SD Gothic Neo", "NanumGothic"):
        try:
            return Path(font_manager.findfont(family, fallback_to_default=False))
        except ValueError:
            continue
    raise SystemExit("Install a Korean gothic font, or set --font PATH.")


def render(destination: Path, font_path: Path, vocab_size: int = 151936,
           alpha: float | None = None) -> None:
    canvas = Image.new("RGB", (1770, 1150), "white")
    draw = ImageDraw.Draw(canvas)

    @lru_cache(maxsize=None)
    def font(size: int, bold: bool):
        value = ImageFont.truetype(str(font_path), size)
        try:
            axes = value.get_variation_axes()
        except OSError:
            axes = []
        if axes:
            value.set_variation_by_axes([
                (690 if bold else 420) if axis["name"] in (b"Weight", b"weight")
                else axis["default"] for axis in axes
            ])
        return value

    def text(x, y, wording, size, *, color=INK, bold=False, width=None, anchor="lm"):
        typeface = font(size, bold)
        if width and draw.textlength(wording, font=typeface) > width:
            raise ValueError(f"Text exceeds {width}px: {wording}")
        draw.text((x, y), wording, font=typeface, fill=color, anchor=anchor)

    def box(bounds, fill, outline=None, radius=12):
        draw.rounded_rectangle(bounds, radius=radius, fill=fill, outline=outline,
                               width=2 if outline else 1)

    text(61, 43, "Qwen2.5-1.5B-Instruct · 검색 결과 재순위화 구조도", 27,
         color=PALETTE["C"], bold=True)
    text(58, 108, "Qwen의 마지막 출력 계산을 바꾸는 세 조건", 59, bold=True, width=1640)
    text(62, 178, "목표는 관련 문서를 상위에 배치하면서, 질의마다 출력층에서 수행하는 계산을 줄이는 것입니다.",
         30, color=MUTED, width=1645)

    text(62, 250, "공통 입력과 본체", 33, bold=True)
    boxes = [(62, 375, "사용자 질의", "검색 1회"),
             (432, 881, "BM25가 후보 문서 20개 선택", "세 조건에 같은 후보 제공"),
             (940, 1707, "Qwen이 각 질의–문서 쌍을 인코딩", "마지막 유효 토큰의 은닉 벡터 h 추출")]
    for left, right, heading, detail in boxes:
        box((left, 284, right, 394), "#F2F5F6", "#CCD6DA")
        text((left + right) / 2, 317, heading, 31, bold=True,
             anchor="mm", width=right - left - 16)
        text((left + right) / 2, 366, detail, 27, color=MUTED,
             anchor="mm", width=right - left - 15)
    for x in (404, 912):
        text(x, 337, "→", 38, color=MUTED, bold=True, anchor="mm")

    text(62, 450, "세 조건에서 달라지는 출력층", 33, bold=True)
    text(1707, 451, "W(t)는 토큰 t에 해당하는 출력 가중치 한 행", 25,
         color=MUTED, anchor="rm", width=877)
    columns = [
        ("A", 62, 594, "기존 전체 출력층", "#F4F6F7", "#CFD8DE"),
        ("B", 619, 1151, "소문자 점수 차", "#F1F6F9", "#C8DAE8"),
        ("C", 1176, 1707, "두 표기의 점수 차 결합", "#F1F8F5", "#C0DCCE"),
    ]
    for key, left, right, title, fill, edge in columns:
        box((left, 496, right, 897), fill, edge, radius=15)
        box((left + 1, 497, right - 1, 568), PALETTE[key], radius=12)
        text(left + 22, 531, f"{key}   {title}", 34, color="white", bold=True,
             width=right - left - 42)

    def card_line(key, x, y, words, size, bold=False, accent=False):
        text(x + 23, y, words, size, bold=bold,
             color=PALETTE[key] if accent else INK, width=486)

    card_line("A", 62, 615, "질의–문서 쌍마다", 26, True, True)
    card_line("A", 62, 669, f"어휘 {vocab_size:,}개 로짓 계산", 32, True)
    card_line("A", 62, 722, "그중 yes와 no의 로짓 선택", 28)
    card_line("B", 619, 615, "미리 합성한 벡터", 26, True, True)
    card_line("B", 619, 669, "u = W(yes) − W(no)", 33, True)
    card_line("B", 619, 722, "A의 점수식을 내적 1회로 계산", 28)
    card_line("C", 1176, 615, "미리 합성한 벡터", 26, True, True)
    card_line("C", 1176, 669, "v = W(Yes) − W(No)", 32, True)
    card_line("C", 1176, 722, "d = (1 − α) u + α v", 33, True)
    for key, left, right, score in (
        ("A", 62, 594, "z(yes) − z(no)"),
        ("B", 619, 1151, "h · u"),
        ("C", 1176, 1707, "h · d"),
    ):
        draw.line((left + 23, 762, right - 23, 762), fill="#A9BDC4", width=2)
        card_line(key, left, 796, "문서의 관련성 점수", 25, False, True)
        card_line(key, left, 851, score, 38, True, True)

    box((62, 932, 1707, 1011), "#F2F5F6", "#CCD6DA")
    text(88, 970, "공통 출력", 29, bold=True)
    text(294, 970, "같은 후보 20개를 관련성 점수로 재정렬하고, 상위 10개 순위의 품질 평가",
         30, bold=True, width=1350)
    draw.line((62, 1050, 1707, 1050), fill="#CFD8DC", width=2)
    text(62, 1094, "C의 가중치 α", 27, color=PALETTE["C"], bold=True, width=230)
    if alpha is None:
        detail = "개발 질의에서 0, 0.25, 0.5, 0.75, 1 중 선택하고 테스트 전에 고정합니다."
    else:
        meaning = {0: "yes/no만 사용", 1: "Yes/No만 사용"}.get(alpha, "두 표기를 혼합")
        detail = f"개발 후보 0, 0.25, 0.5, 0.75, 1 중 α = {alpha:g} 선택. 실측 C는 {meaning}합니다."
    text(303, 1094, detail, 28, color=MUTED, width=1320)

    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, format="PNG", dpi=(150, 150), optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--selection", type=Path, default=ROOT / "results" / "selection.json")
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "head_logic.png")
    args = parser.parse_args()
    render(args.output, args.font or korean_font(), args.vocab_size,
           selected_alpha(args.selection, required=False))
    print(args.output)


if __name__ == "__main__":
    main()
