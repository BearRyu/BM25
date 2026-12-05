"""Plot measured ranking quality and query latency from the real summary CSV."""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import string
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

from plot_logic import INK, MUTED, PALETTE, ROOT, korean_font, selected_alpha


CONDITIONS = ("BM25", "A", "B", "C")
COLORS = {"BM25": "#88949A", **PALETTE}


def measure(row: dict[str, str], column: str) -> float:
    try:
        value = float(row[column])
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(f"Measured {column} missing for {row.get('condition')}") from error
    if not math.isfinite(value):
        raise ValueError(f"Expected a finite {column} for {row.get('condition')}")
    return value


def load_measures(summary: Path):
    """Missing head measurements are an error; an empty set never makes a plot."""
    with summary.open(encoding="utf-8-sig", newline="") as stream:
        raw = list(csv.DictReader(stream))
    rows = {row["condition"]: row for row in raw}
    if len(rows) != len(raw) or set(rows) != set(CONDITIONS):
        raise ValueError("Expected one real result for each of BM25, A, B and C")
    n_queries = {int(row["n_queries"]) for row in raw}
    e2e_n = {int(rows[key]["n_timed_e2e"]) for key in ("A", "B", "C")}
    head_n = {int(rows[key]["n_timed_head"]) for key in ("A", "B", "C")}
    if len(n_queries) != 1 or len(e2e_n) != 1 or len(head_n) != 1:
        raise ValueError("Query counts must agree across quality and timing comparisons")
    if any(not 0 < n <= next(iter(n_queries)) for n in (next(iter(e2e_n)), next(iter(head_n)))):
        raise ValueError("Timed samples must be nonempty subsets of the evaluated queries")
    for key in CONDITIONS:
        row = rows[key]
        if not 0 <= measure(row, "ndcg_at_10") <= 1:
            raise ValueError(f"nDCG@10 outside its range for {key}")
        if key != "BM25":
            for prefix in ("e2e", "head"):
                p50 = measure(row, prefix + "_p50_ms")
                p95 = measure(row, prefix + "_p95_ms")
                if not 0 < p50 <= p95:
                    raise ValueError(f"Invalid {prefix} latency distribution for {key}")
    return rows, n_queries.pop(), e2e_n.pop(), head_n.pop()


def ms(value):
    if value >= 10:
        return f"{value:,.2f}"
    if value >= 0.1:
        return f"{value:.3f}"
    return f"{value:.5f}"


def use_legible_font_weights(fig, source: Path, tempdir: Path) -> None:
    # Matplotlib can render a variable font at its thinnest master regardless
    # of the requested weight. Subset only the glyphs used in the chart and
    # instantiate regular/bold variants locally for this render.
    with TTFont(str(source), fontNumber=0) as family:
        if "fvar" not in family or "wght" not in {a.axisTag for a in family["fvar"].axes}:
            return
        fig.canvas.draw()
        labels = fig.findobj(Text)
        glyphs = "".join(t.get_text() for t in labels) + string.printable + "−×α"
        selected = subset.Subsetter()
        selected.populate(text=glyphs)
        selected.subset(family)
        files = {}
        for bold, weight in ((False, 440), (True, 720)):
            destination = tempdir / f"plot-{weight}.ttf"
            static = instantiateVariableFont(family, {"wght": weight}, inplace=False)
            static.save(destination)
            static.close()
            files[bold] = str(destination)
        for label in labels:
            properties = label.get_fontproperties().copy()
            weight = properties.get_weight()
            is_bold = weight in ("bold", "semibold", "heavy") or isinstance(weight, int) and weight >= 600
            properties.set_file(files[is_bold])
            label.set_fontproperties(properties)


def draw_plot(summary: Path, output: Path, font_file: Path, dataset_name: str, alpha: float):
    rows, n_queries, e2e_n, head_n = load_measures(summary)
    input_hash = hashlib.sha256(summary.read_bytes()).hexdigest()
    font_manager.fontManager.addfont(str(font_file))
    family = font_manager.FontProperties(fname=font_file).get_name()
    with plt.rc_context({"font.family": family, "font.size": 11, "axes.unicode_minus": False,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                         "text.color": INK, "savefig.facecolor": "white"}):
        fig, axes = plt.subplots(1, 3, figsize=(14, 6.8), sharey=True,
                                 gridspec_kw={"width_ratios": [1.06, 1, 1]})
        fig.subplots_adjust(left=0.155, right=0.966, top=0.751, bottom=0.238, wspace=0.26)
        positions = (3, 2, 1, 0)
        fig.text(0.055, 0.945, "Qwen 출력층 변경에 따른 검색 품질과 처리 시간",
                 fontsize=23.5, weight="bold", ha="left", va="top")
        fig.text(0.055, 0.855,
                 f"{dataset_name}  ·  품질 평가 {n_queries}개 질의  ·  전체 시간 {e2e_n}개 질의"
                 f"  ·  출력층 시간 {head_n}개 질의  ·  질의당 후보 20개",
                 fontsize=12.2, color=MUTED)
        titles = ("검색 품질", "전체 재순위화 시간", "출력층 시간")
        for ax, title in zip(axes, titles):
            ax.set_title(title, loc="left", fontsize=15.5, weight="bold", pad=13)
            ax.set_ylim(-0.56, 3.57)
            ax.grid(axis="x", color="#E1E7E9", linewidth=0.8, zorder=0)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#9DAFB7")
            ax.tick_params(axis="y", length=0, pad=12)
            ax.tick_params(axis="x", labelsize=9.8, pad=5)
        c_label = {0: "C  소문자만", 1: "C  첫 글자 대문자만"}.get(alpha, f"C  혼합 α={alpha:g}")
        axes[0].set_yticks(positions, ("BM25  후보 순서", "A  전체 어휘", "B  소문자", c_label),
                           fontsize=12)
        axes[0].set_xlim(0, 1.18)
        axes[0].set_xticks([0, 0.25, 0.5, 0.75, 1])
        axes[0].set_xlabel("nDCG@10  ·  높을수록 좋음", labelpad=12)
        for key, y in zip(CONDITIONS, positions):
            score = measure(rows[key], "ndcg_at_10")
            axes[0].barh(y, score, height=0.32, color=COLORS[key], zorder=2)
            axes[0].text(score + 0.018, y, f"{score:.4f}", va="center", fontsize=10.5)
        for ax, prefix in zip(axes[1:], ("e2e", "head")):
            max_p95 = max(measure(rows[key], f"{prefix}_p95_ms") for key in ("A", "B", "C"))
            min_p50 = min(measure(rows[key], f"{prefix}_p50_ms") for key in ("A", "B", "C"))
            use_log = prefix == "head" and max_p95 / min_p50 >= 20
            if use_log:
                ax.set_xscale("log")
                ax.set_xlim(min_p50 / 1.8, max_p95 * 1.5)
                ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
                ax.xaxis.set_minor_formatter(NullFormatter())
                text_left = min_p50 / 1.7
            else:
                ax.set_xlim(0, 1.10 * max_p95)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
                text_left = 0.01 * max_p95
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.4g}"))
            scale_note = "  ·  로그 축" if use_log else ""
            ax.set_xlabel("ms / 질의" + scale_note + "  ·  짧을수록 좋음", labelpad=12)
            for key, y in zip(CONDITIONS, positions):
                if key == "BM25":
                    ax.text(text_left, y, "미측정", va="center", color=MUTED, fontsize=10)
                    continue
                median = measure(rows[key], f"{prefix}_p50_ms")
                tail = measure(rows[key], f"{prefix}_p95_ms")
                ax.plot([median, tail], [y - 0.08] * 2, color=COLORS[key], lw=1.7, zorder=2)
                ax.scatter(median, y - 0.08, s=47, color=COLORS[key], zorder=3)
                ax.plot([tail, tail], [y - 0.165, y + 0.005], color=COLORS[key], lw=1.7, zorder=3)
                ax.text(text_left, y + 0.185, f"{ms(median)} / {ms(tail)}",
                        va="center", fontsize=10.5)
        fig.text(0.055, 0.108,
                 "전체 시간은 토큰화된 GPU 입력에서 순위 반환까지입니다. 출력층 시간은 미리 구한 은닉 벡터를 사용합니다.",
                 color=MUTED, fontsize=10.4)
        fig.text(0.055, 0.055,
                 "시간 패널의 점과 선 끝은 질의별 반복 측정 중앙값의 50백분위수와 95백분위수입니다. "
                 "숫자도 같은 순서입니다.", color=MUTED, fontsize=10.4)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as temp:
            use_legible_font_weights(fig, font_file, Path(temp))
            fig.savefig(output, dpi=165, metadata={"Title": "Qwen reranking quality and latency",
                        "Description": f"Real data from {summary.name}; SHA-256 {input_hash}"})
            plt.close(fig)
            # Free FreeType's cached file handles so Windows can remove the
            # short-lived static font files when the temporary directory closes.
            font_manager._get_font.cache_clear()
    return input_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "results" / "summary.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "time_quality.png")
    parser.add_argument("--dataset-name", default="Cranfield 문서 500개")
    parser.add_argument("--font", type=Path)
    parser.add_argument("--selection", type=Path, help="Frozen development selection JSON")
    args = parser.parse_args()
    alpha = selected_alpha(args.selection or args.summary.with_name("selection.json"))
    checksum = draw_plot(args.summary, args.output, args.font or korean_font(), args.dataset_name,
                         alpha)
    print(f"{args.output}\nSource SHA-256 {checksum}")


if __name__ == "__main__":
    main()
