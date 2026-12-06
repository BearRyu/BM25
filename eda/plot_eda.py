"""Render the three Korean EDA figures from the released Cranfield experiment."""

import argparse
import csv
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


HERE = Path(__file__).resolve().parent
PAPER = "#FCFCFA"
INK = "#18353E"
MUTED = "#51666D"
FAINT = "#D3DFDC"
TINT = "#EAF2EF"
GREEN = "#09695B"
RUST = "#A64130"
BLUE = "#426882"
NEUTRAL = "#8EA09E"
EPS = 1e-10


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def configure_font(path):
    if path:
        font_manager.fontManager.addfont(str(path))
        family = font_manager.FontProperties(fname=path).get_name()
    else:
        for family in ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR",
                       "Apple SD Gothic Neo", "AppleGothic"):
            try:
                path = Path(font_manager.findfont(family, fallback_to_default=False))
                break
            except ValueError:
                continue
        else:
            raise ValueError("Provide a Korean font with --font (e.g. NanumGothic.ttf).")
    if any(FT2Font(str(path)).get_char_index(ord(c)) == 0 for c in "질의별검색"):
        raise ValueError(f"{path} does not cover the chart labels.")
    plt.rcParams.update({"font.family": family, "font.size": 11, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.unicode_minus": False, "pdf.fonttype": 42,
                         "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                         "savefig.facecolor": PAPER, "axes.axisbelow": True})


def label(fig, x, y, value, *, size=12, color=INK, bold=False, align="left", zorder=3):
    return fig.text(x, y, value, ha=align, va="center", fontsize=size, color=color,
                    fontweight="bold" if bold else "normal", zorder=zorder)


def rule(fig, x1, x2, y, color=FAINT, width=.8):
    fig.add_artist(Line2D([x1, x2], [y, y], transform=fig.transFigure,
                          color=color, lw=width, zorder=0))


def band(fig, y, height):
    fig.add_artist(Rectangle((.056, y), .888, height, transform=fig.transFigure,
                             facecolor=TINT, edgecolor="none", zorder=0))


def page(number, heading, subtitle, source):
    fig = plt.figure(figsize=(14.4, 8.1))
    label(fig, .056, .956, "Qwen2.5-1.5B-Instruct  /  Cranfield", size=10, color=MUTED)
    label(fig, .944, .956, f"{number} / 3", size=10, color=MUTED, align="right")
    label(fig, .054, .881, heading, size=26, bold=True)
    label(fig, .057, .807, subtitle, size=13, color=MUTED)
    rule(fig, .056, .944, .763)
    rule(fig, .056, .944, .069)
    label(fig, .056, .038, source, size=9, color=MUTED)
    return fig


def clean_axis(ax):
    for side in ax.spines:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=6)


def direction(number):
    return int(number > EPS) - int(number < -EPS)


def rank_examples(result_dir):
    pairs = ((89, 420), (17, 106), (30, 466))
    rank = {}
    with (result_dir / "rankings.tsv").open(encoding="utf-8-sig", newline="") as handle:
        for qid, _, docid, pos, _, run in csv.reader(handle, delimiter="\t"):
            key = int(qid), int(docid)
            if key in pairs and run in ("B", "C"):
                rank[key, run] = int(pos)
    with (result_dir.parent / "data/reference_qrels/test.tsv").open(
            encoding="utf-8-sig", newline="") as handle:
        labels = {(int(row["query-id"]), int(row["corpus-id"])): int(row["score"])
                  for row in csv.DictReader(handle, delimiter="\t")}
    if any(labels.get(key, 0) < 1 for key in pairs):
        raise ValueError("The example requires a positive judgment for every displayed document.")
    return [(qid, docid, rank[(qid, docid), "B"], rank[(qid, docid), "C"])
            for qid, docid in pairs]


def quality_page(rows, contrasts, examples):
    ordered = sorted(rows, key=lambda r: (float(r["delta_C_B"]), int(r["qid"])))
    values = [float(r["delta_C_B"]) for r in ordered]
    signs = [direction(v) for v in values]
    estimate = contrasts["C", "B", "ndcg_at_10"]
    point, lo, hi = (float(estimate[x]) for x in ("estimate", "ci_low", "ci_high"))
    sensitivity = mean(float(r["delta_C_B"]) for r in rows if r["qid"] != "89")
    changed_ties = sum(s == 0 and int(r["top10_order_changed_C_B"])
                       for s, r in zip(signs, ordered))
    fig = page(1, "표기를 바꾼 뒤 평균 검색 품질은 얼마나 달라졌나",
               "B는 yes/no, C는 Yes/No로 같은 후보 20개를 채점한다. 양의 차이는 C가 관련 문서를 더 높은 순위에 놓았다는 뜻이다.",
               "자료   query_eda.csv  ·  results/contrasts.csv  ·  results/rankings.tsv  ·  data/reference_qrels/test.tsv")
    label(fig, .057, .714, "질의별 nDCG@10 변화", size=16, bold=True)
    label(fig, .058, .661, "점 하나가 시험 질의 하나이며, C - B 차이가 작은 순서로 배열했다.", size=11, color=MUTED)
    ax = fig.add_axes([.099, .335, .463, .279])
    clean_axis(ax)
    ax.set_ylim(-.29, .435)
    ax.set_xlim(-2, len(values) + 1)
    ax.set_yticks([-.2, 0, .2, .4], ["-0.20", "0", "+0.20", "+0.40"])
    ax.set_xticks([])
    ax.grid(axis="y", color=FAINT, lw=.75)
    ax.axhline(0, color=MUTED, lw=1)
    colors = [{1: GREEN, 0: NEUTRAL, -1: RUST}[s] for s in signs]
    for j, value in enumerate(values):
        ax.vlines(j, min(value, 0), max(value, 0), color=colors[j], lw=1.3)
    ax.scatter(range(len(values)), values, c=colors, s=21, zorder=3, linewidths=0)
    for j, row in enumerate(ordered):
        if row["qid"] not in {"17", "89"}:
            continue
        up = values[j] > 0
        offset = (-3, 6) if up else (4, -8)
        ax.annotate(f"Q{row['qid']}", (j, values[j]), xytext=offset,
                    textcoords="offset points", ha="right" if up else "left",
                    va="bottom" if up else "top", color=colors[j], fontsize=10.5,
                    fontweight="bold")
    for x, sign, word, color in ((.125, -1, "하락", RUST), (.307, 0, "동일", MUTED), (.49, 1, "상승", GREEN)):
        label(fig, x, .278, f"{word}  {signs.count(sign)}개", size=15.5, bold=True, color=color, align="center")
    label(fig, .058, .212, f"nDCG@10이 같은 {signs.count(0)}개 중 {changed_ties}개는 상위 10개 문서의 순서가 달라졌다.",
          size=11, color=MUTED)
    label(fig, .633, .714, "전체 62개 질의의 평균 차이", size=15, bold=True)
    label(fig, .633, .638, f"{point:+.5f}", size=26, color=GREEN, bold=True)
    label(fig, .634, .570, f"짝지은 95% 구간    {lo:+.5f}  ~  {hi:+.5f}", size=12)
    label(fig, .634, .524, "구간이 0을 포함해 평균 개선을 확정하기 어렵다.", size=10.5, color=MUTED)
    rule(fig, .634, .939, .477)
    label(fig, .635, .437, "질의", size=10.5, color=MUTED)
    label(fig, .728, .437, "관련 문서", size=10.5, color=MUTED)
    label(fig, .935, .437, "B → C 순위", size=10.5, color=MUTED, align="right")
    for j, (qid, did, before, after) in enumerate(examples):
        y = .385 - j * .051
        label(fig, .635, y, f"Q{qid}", size=13, bold=True)
        label(fig, .731, y, str(did), size=13)
        label(fig, .935, y, f"{before}위  →  {after}위", size=13, color=GREEN if after < before else RUST, align="right")
    band(fig, .096, .077)
    label(fig, .072, .134, f"Q89를 빼면 평균은 {sensitivity:+.5f}이다(61개).", size=13.5, bold=True)
    label(fig, .517, .134, "결과를 확인한 뒤 한 질의를 제외해 본 민감도 분석이다.", size=11, color=MUTED)
    return fig


def candidate_page(rows):
    cohorts = [(f"{j}개" if j < 3 else "3개 이상",
                [r for r in rows if min(int(r["positives_in_pool"]), 3) == j]) for j in range(4)]
    cohorts.append(("전체", rows))
    table = []
    for title, cohort in cohorts:
        table.append((title, len(cohort), *[mean(float(r[key]) for r in cohort)
                      for key in ("ndcg_BM25", "ndcg_B", "ndcg_C", "oracle_ndcg")]))
    positives = sum(int(r["positive_qrels"]) for r in rows)
    in_pool = sum(int(r["positives_in_pool"]) for r in rows)
    fig = page(2, "첫 검색의 후보가 재정렬 품질의 상한을 정한다",
               "BM25 상위 20개 안에 들어온 양성 판정 문서 수로 질의를 묶었다. 표의 값은 각 집단에서 질의마다 같은 가중치를 준 평균이다.",
               "자료   query_eda.csv  ·  data/reference_qrels/test.tsv     /     A와 B의 문서 순위는 모든 시험 질의에서 일치했다.")
    label(fig, .057, .708, "후보 양성 수별 평균 nDCG@10", size=16, bold=True)
    label(fig, .944, .708, "상한은 후보의 양성 문서를 모두 앞에 둔 경우다.", size=11, color=MUTED, align="right")
    columns = [.062, .232, .344, .432, .522, .63]
    headers = ["후보 안 양성", "질의 수", "BM25", "A = B", "C", "상한"]
    for j, (x, title) in enumerate(zip(columns, headers)):
        label(fig, x, .637, title, size=11, color=MUTED, align="left" if j == 0 else "right")
    label(fig, .694, .637, "● C 실측", size=11, color=GREEN)
    label(fig, .831, .637, "○ 후보 상한", size=11, color=BLUE)
    rule(fig, .057, .943, .604)
    positions = [.550, .487, .424, .361, .261]
    for j, (row, y) in enumerate(zip(table, positions)):
        total = j == len(table) - 1
        if total:
            band(fig, y - .028, .058)
        texts = [row[0], str(row[1]), *(f"{v:.4f}" for v in row[2:5]),
                 f"{row[5]:.5f}" if total else f"{row[5]:.4f}"]
        for k, (x, value) in enumerate(zip(columns, texts)):
            label(fig, x, y, value, size=13, bold=total or (k == 0), color=GREEN if k == 4 else INK,
                  align="left" if k == 0 else "right")
    scale = fig.add_axes([.704, .224, .225, .381], facecolor="none", zorder=2)
    clean_axis(scale)
    scale.set_xlim(-.015, 1.015)
    scale.set_ylim(.224, .605)
    scale.set_yticks([])
    scale.set_xticks([0, .5, 1], ["0", "0.5", "1"])
    scale.tick_params(axis="x", labelsize=9.5, pad=2)
    scale.grid(axis="x", color=FAINT, lw=.8)
    for row, y in zip(table, positions):
        actual, ceiling = row[-2:]
        scale.plot([actual, ceiling], [y, y], color=NEUTRAL, lw=2.5, solid_capstyle="round")
        scale.scatter([ceiling], [y], s=90, facecolors=PAPER, edgecolors=BLUE, linewidths=1.6, zorder=3)
        scale.scatter([actual], [y], s=28, facecolors=GREEN, edgecolors=GREEN, linewidths=.5, zorder=4)
    label(fig, .060, .158, f"후보에 들어온 양성 판정은 {in_pool}/{positives}개({in_pool/positives:.1%})였다.", size=14, bold=True)
    label(fig, .060, .108, f"후보에 양성이 없는 {table[0][1]}개도 전체 {len(rows)}개의 평균에 포함했다. "
          "상한도 500문서 전체의 판정으로 만든 이상적 DCG@10에 맞춰 정규화했다.", size=11, color=MUTED)
    return fig


def latency_page(rows, summary, contrasts, supplement):
    timed = sorted((r for r in rows if r["e2e_A_ms"] != ""), key=lambda r: int(r["qid"]))
    deltas = {k: [float(r[f"delta_e2e_{k}_A_ms"]) for r in timed] for k in ("B", "C")}
    point = {k: float(contrasts[k, "A", "e2e_p50_ms"]["estimate"]) for k in ("B", "C")}
    fig = page(3, "전체 재정렬 시간의 중앙값은 얼마나 줄었나",
               "A는 전체 어휘 출력층, B는 소문자 단일 벡터, C는 대문자 단일 벡터다. RTX 3090에서 고정한 16개 질의를 조건별로 6회 측정했다.",
               "자료   query_eda.csv  ·  results/summary.csv  ·  results/contrasts.csv  ·  results/supplementary_summary.csv")
    label(fig, .057, .711, "질의별 중앙시간 차이", size=16, bold=True)
    label(fig, .058, .657, "각 점은 같은 질의의 반복 중앙값 차이(수정 조건 - A)다.", size=11, color=MUTED)
    ax = fig.add_axes([.105, .253, .399, .363])
    clean_axis(ax)
    ax.set_xlim(-8.7, 2.15)
    ax.set_ylim(len(timed) - .3, -.7)
    ax.set_yticks(range(len(timed)), ["Q" + r["qid"] for r in timed], fontsize=9.5)
    ax.set_xticks([-8, -6, -4, -2, 0, 2], ["-8", "-6", "-4", "-2", "0", "+2"])
    ax.tick_params(axis="x", labelsize=10, pad=2)
    ax.grid(axis="x", color=FAINT, lw=.8)
    ax.axvline(0, color=MUTED, lw=1.1)
    for j, (b, c) in enumerate(zip(deltas["B"], deltas["C"])):
        ax.plot([b, c], [j, j], lw=1.2, color=NEUTRAL)
    ax.scatter(deltas["B"], range(len(timed)), s=26, marker="s", facecolor=PAPER, edgecolor=BLUE, linewidth=1.3, zorder=3)
    ax.scatter(deltas["C"], range(len(timed)), s=24, marker="o", facecolor=GREEN, edgecolor=GREEN, linewidth=.6, zorder=4)
    label(fig, .060, .190, "□  B - A", size=12, bold=True, color=BLUE)
    label(fig, .170, .190, "●  C - A", size=12, bold=True, color=GREEN)
    label(fig, .505, .190, "시간 차이(ms) · 음수일수록 빠름", size=10.5, color=MUTED, align="right")
    label(fig, .573, .711, "조건별 p50의 차이", size=16, bold=True)
    label(fig, .573, .657, f"A의 p50은 {float(summary['A']['e2e_p50_ms']):.3f} ms다. 아래 구간은 짝지은 95% 구간이다.",
          size=10.6, color=MUTED)
    for j, k in enumerate(("B", "C")):
        y = .597 - j*.056
        contrast = contrasts[k, "A", "e2e_p50_ms"]
        lo, hi = (float(contrast[key]) for key in ("ci_low", "ci_high"))
        color = BLUE if k == "B" else GREEN
        label(fig, .573, y, f"{k} - A", size=13, bold=True, color=color)
        label(fig, .715, y, f"{point[k]:+.4f} ms", size=15, bold=True, color=color, align="center")
        label(fig, .943, y, f"[{lo:+.4f}, {hi:+.4f}]", size=11, align="right")
    label(fig, .573, .485, f"질의별 차이의 중앙값은 B {median(deltas['B']):+.3f}, C {median(deltas['C']):+.3f} ms다.",
          size=10.5, color=MUTED)
    rule(fig, .573, .943, .452)
    label(fig, .573, .411, "같은 질의에서 본 C의 품질·시간 변화", size=13.5, bold=True)
    label(fig, .574, .359, "A 대비 C의 nDCG@10", size=10.5, color=MUTED)
    label(fig, .802, .359, "A보다 빠름", size=10.5, color=MUTED, align="right")
    label(fig, .94, .359, "A보다 느림", size=10.5, color=MUTED, align="right")
    for j, (sign, title) in enumerate(((1, "상승"), (0, "동일"), (-1, "하락"))):
        y = .316 - j * .040
        subset = [v for r, v in zip(timed, deltas["C"]) if
                  direction(float(r["ndcg_C"]) - float(r["ndcg_A"])) == sign]
        label(fig, .574, y, title, size=11.5)
        label(fig, .801, y, f"{sum(v < -EPS for v in subset)}개", size=12, bold=True, align="right")
        label(fig, .939, y, f"{sum(v > EPS for v in subset)}개", size=12, align="right")
    band(fig, .095, .062)
    tail = [float(supplement[k]["single_shot_p95_ms"]) for k in ("A", "B", "C")]
    label(fig, .069, .126, f"62개 단회 보조 측정의 p95는 A {tail[0]:,.2f}, B {tail[1]:,.2f}, C {tail[2]:,.2f} ms였다. "
          "두 수정 조건 모두 이 측정의 p95는 높아졌다.", size=11.5, bold=True)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-csv", type=Path, default=HERE / "query_eda.csv")
    parser.add_argument("--results-dir", type=Path, default=HERE.parent / "results")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--font", type=Path, help="Path to an installed Korean TrueType or OpenType font")
    args = parser.parse_args()
    configure_font(args.font)
    query = load_rows(args.query_csv)
    summary = {r["condition"]: r for r in load_rows(args.results_dir / "summary.csv")}
    contrasts = {(r["condition"], r["reference"], r["metric"]): r
                 for r in load_rows(args.results_dir / "contrasts.csv")}
    supplement = {r["condition"]: r for r in load_rows(args.results_dir / "supplementary_summary.csv")}
    n = int(summary["C"]["n_queries"])
    if len({r["qid"] for r in query}) != n or len(query) != n:
        raise ValueError("Each test query must appear exactly once.")
    if sum(r["e2e_A_ms"] != "" for r in query) != int(summary["A"]["n_timed_e2e"]):
        raise ValueError("Timed queries do not match the primary measurement.")
    for k in ("BM25", "A", "B", "C"):
        if abs(mean(float(r["ndcg_" + k]) for r in query) - float(summary[k]["ndcg_at_10"])) > EPS:
            raise ValueError(f"Query scores and summary.csv disagree for {k}")
    charts = [("quality", quality_page(query, contrasts, rank_examples(args.results_dir))),
              ("candidates", candidate_page(query)),
              ("latency", latency_page(query, summary, contrasts, supplement))]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with PdfPages(args.output_dir / "qwen_eda.pdf", metadata={
            "Title": "Qwen 문서 재정렬의 질의별 품질·후보·시간 탐색 분석",
            "Author": "", "CreationDate": None, "ModDate": None}) as pdf:
        for name, fig in charts:
            fig.savefig(args.output_dir / (name + ".png"), dpi=150)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
