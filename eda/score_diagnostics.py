"""Extended score, ranking, relevance-separation and input-length diagnostics.

Run from the repository root:
    python eda/score_diagnostics.py
The script reads only frozen test outputs; it does not rerun the model or tune
hyperparameters. Unjudged query-document pairs are kept separate from judged
non-relevant pairs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("A", "B", "C")


def read_csv(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def quantile(values, p):
    xs = sorted(float(x) for x in values)
    if not xs:
        return None
    pos = (len(xs) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])


def describe(values):
    xs = [float(x) for x in values]
    if not xs:
        return {"n": 0, "mean": None, "sd": None, "median": None,
                "q05": None, "q25": None, "q75": None, "q95": None,
                "min": None, "max": None}
    return {
        "n": len(xs), "mean": mean(xs),
        "sd": stdev(xs) if len(xs) > 1 else 0.0,
        "median": median(xs), "q05": quantile(xs, .05),
        "q25": quantile(xs, .25), "q75": quantile(xs, .75),
        "q95": quantile(xs, .95), "min": min(xs), "max": max(xs),
    }


def rank_map(order):
    return {doc: i + 1 for i, doc in enumerate(order)}


def spearman_from_orders(left, right):
    if len(left) != len(right) or len(set(left)) != len(left) or set(left) != set(right):
        raise ValueError("Rank correlation requires identical unique candidate sets.")
    a, b = rank_map(left), rank_map(right)
    n = len(left)
    if n < 2:
        return None
    d2 = sum((a[doc] - b[doc]) ** 2 for doc in a)
    return 1.0 - 6.0 * d2 / (n * (n * n - 1))


def kendall_tau(left, right):
    if len(left) != len(right) or len(set(left)) != len(left) or set(left) != set(right):
        raise ValueError("Kendall tau requires identical unique candidate sets.")
    a, b = rank_map(left), rank_map(right)
    docs = list(left)
    concordant = discordant = 0
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            product = (a[docs[i]] - a[docs[j]]) * (b[docs[i]] - b[docs[j]])
            if product > 0:
                concordant += 1
            elif product < 0:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else None


def load_inputs():
    qrels = defaultdict(dict)
    for row in read_csv(ROOT / "data/reference_qrels/test.tsv", delimiter="\\t"):
        qrels[row["query-id"]][row["corpus-id"]] = int(row["score"])

    scores = defaultdict(dict)
    for row in read_csv(ROOT / "results/test_scores.csv"):
        qid, doc = row["qid"], row["docid"]
        scores[qid][doc] = {m: float(row[m]) for m in METHODS}

    orders = defaultdict(dict)
    with (ROOT / "results/rankings.tsv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if not row:
                continue
            qid, _, doc, rank, _, condition = row
            orders[qid].setdefault(condition, {})[int(rank)] = doc

    ordered = {}
    for qid, conditions in orders.items():
        ordered[qid] = {}
        for condition, positions in conditions.items():
            if set(positions) != set(range(1, 21)):
                raise ValueError(f"Expected ranks 1..20 for {qid}/{condition}")
            ordered[qid][condition] = [positions[i] for i in range(1, 21)]

    qids = set(qrels)
    if set(scores) != qids or set(ordered) != qids:
        raise ValueError("Scores, rankings and test qrels must cover the same test queries.")
    for qid in qids:
        candidate_set = set(ordered[qid]["A"])
        if set(scores[qid]) != candidate_set:
            raise ValueError(f"Score/ranking candidate mismatch for query {qid}.")
        for m in METHODS:
            if set(ordered[qid][m]) != candidate_set:
                raise ValueError(f"Candidate pool changed for query {qid}/{m}.")
    return qrels, scores, ordered


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(output, no_plots=False):
    qrels, scores, orders = load_inputs()
    score_rows = []
    score_values = defaultdict(list)
    for qid in sorted(qrels, key=int):
        for doc, vals in scores[qid].items():
            grade = qrels[qid].get(doc)
            group = "unjudged" if grade is None else ("relevant" if grade > 0 else "judged_nonrelevant")
            for method in METHODS:
                score_values[method, group].append(vals[method])
    for method in METHODS:
        for group in ("relevant", "judged_nonrelevant", "unjudged"):
            d = describe(score_values[method, group])
            score_rows.append({"method": method, "judgment_group": group, **d})

    query_rows = []
    rank_stats = defaultdict(list)
    margin_stats = defaultdict(list)
    score_error = defaultdict(list)
    for qid in sorted(qrels, key=int):
        row = {"qid": int(qid)}
        a_order, b_order, c_order = (orders[qid][m] for m in METHODS)
        for left, right, name in ((a_order, b_order, "A_B"), (b_order, c_order, "B_C"), (a_order, c_order, "A_C")):
            rho = spearman_from_orders(left, right)
            tau = kendall_tau(left, right)
            row[f"spearman_{name}"] = rho
            row[f"kendall_{name}"] = tau
            row[f"full_order_changed_{name}"] = int(left != right)
            rank_stats[f"spearman_{name}"].append(rho)
            rank_stats[f"kendall_{name}"].append(tau)

        rb, rc = rank_map(b_order), rank_map(c_order)
        displacements = [rc[d] - rb[d] for d in b_order]
        row["mean_abs_rank_displacement_B_C"] = mean(abs(x) for x in displacements)
        row["max_abs_rank_displacement_B_C"] = max(abs(x) for x in displacements)
        row["top1_changed_B_C"] = int(b_order[0] != c_order[0])
        row["top10_order_changed_B_C"] = int(b_order[:10] != c_order[:10])
        row["top10_set_changed_B_C"] = int(set(b_order[:10]) != set(c_order[:10]))
        rank_stats["mean_abs_rank_displacement_B_C"].append(row["mean_abs_rank_displacement_B_C"])

        judged_pos = [d for d, g in qrels[qid].items() if g > 0 and d in scores[qid]]
        judged_neg = [d for d, g in qrels[qid].items() if g == 0 and d in scores[qid]]
        row["judged_relevant_in_pool"] = len(judged_pos)
        row["judged_nonrelevant_in_pool"] = len(judged_neg)
        for method in METHODS:
            if judged_pos and judged_neg:
                delta = median(scores[qid][d][method] for d in judged_pos) - median(
                    scores[qid][d][method] for d in judged_neg)
                row[f"median_relevant_minus_nonrelevant_{method}"] = delta
                margin_stats[method].append(delta)
            else:
                row[f"median_relevant_minus_nonrelevant_{method}"] = ""
        for doc, vals in scores[qid].items():
            score_error["A_B"].append(abs(vals["A"] - vals["B"]))
            score_error["C_B"].append(abs(vals["C"] - vals["B"]))
        query_rows.append(row)

    # Relate query-level token volume to repeated end-to-end time descriptively.
    token_rows = {r["qid"]: r for r in read_csv(ROOT / "results/token_lengths.csv")
                  if r["split"] == "test"}
    timing_values = defaultdict(list)
    for r in read_csv(ROOT / "results/timings.csv"):
        if r["scope"] == "e2e":
            timing_values[r["qid"], r["condition"]].append(float(r["per_call_ms"]))
    token_time_rows = []
    for qid in sorted(token_rows, key=int):
        if (qid, "A") not in timing_values:
            continue
        token_volume = int(token_rows[qid]["sum_tokens"])
        for method in METHODS:
            vals = timing_values.get((qid, method), [])
            if vals:
                token_time_rows.append({"qid": int(qid), "sum_tokens": token_volume,
                                        "method": method, "e2e_median_ms": median(vals)})
    correlations = {}
    for method in METHODS:
        pairs = [r for r in token_time_rows if r["method"] == method]
        x = [r["sum_tokens"] for r in pairs]
        y = [r["e2e_median_ms"] for r in pairs]
        # Spearman is computed by ranking values; ties receive average ranks.
        def average_ranks(values):
            order = sorted(range(len(values)), key=lambda i: values[i])
            ranks = [0.0] * len(values)
            i = 0
            while i < len(order):
                j = i + 1
                while j < len(order) and values[order[j]] == values[order[i]]:
                    j += 1
                rank = (i + 1 + j) / 2
                for k in order[i:j]:
                    ranks[k] = rank
                i = j
            return ranks
        rx, ry = average_ranks(x), average_ranks(y)
        if len(rx) > 1:
            mx, my = mean(rx), mean(ry)
            cov = sum((a-mx)*(b-my) for a,b in zip(rx,ry))
            den = math.sqrt(sum((a-mx)**2 for a in rx) * sum((b-my)**2 for b in ry))
            correlations[method] = {"n_queries": len(x), "spearman_token_volume_vs_e2e": cov/den if den else None}
        else:
            correlations[method] = {"n_queries": len(x), "spearman_token_volume_vs_e2e": None}

    summary = {
        "scope": "Frozen test outputs only; no model inference or parameter selection.",
        "test_queries": len(qrels),
        "candidate_pairs": sum(len(x) for x in scores.values()),
        "score_distributions": {f"{m}_{g}": describe(score_values[m, g])
                                for m in METHODS for g in ("relevant", "judged_nonrelevant", "unjudged")},
        "absolute_score_error": {k: describe(v) for k, v in score_error.items()},
        "rank_agreement": {k: describe(v) for k, v in rank_stats.items()},
        "B_vs_C_rank_changes": {
            "full_order_changed_queries": sum(r["full_order_changed_B_C"] for r in query_rows),
            "top1_changed_queries": sum(r["top1_changed_B_C"] for r in query_rows),
            "top10_order_changed_queries": sum(r["top10_order_changed_B_C"] for r in query_rows),
            "top10_set_changed_queries": sum(r["top10_set_changed_B_C"] for r in query_rows),
        },
        "within_query_relevance_margin": {m: describe(margin_stats[m]) for m in METHODS},
        "token_volume_latency_association": correlations,
        "interpretation_notes": [
            "Unjudged pairs are not treated as judged non-relevant in score-distribution comparisons.",
            "Within-query median score separation is descriptive and is not a calibrated probability.",
            "Token-volume/latency associations use only the 16 primary end-to-end timing queries and are exploratory.",
            "A/B rank equality is evaluated on the frozen candidate sets; it does not establish equality in all numerical formats or models."
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "score_distributions.csv", score_rows,
              ["method", "judgment_group", "n", "mean", "sd", "median", "q05", "q25", "q75", "q95", "min", "max"])
    write_csv(output / "query_rank_diagnostics.csv", query_rows, list(query_rows[0].keys()))
    write_csv(output / "token_latency_diagnostics.csv", token_time_rows,
              ["qid", "sum_tokens", "method", "e2e_median_ms"])
    (output / "score_diagnostics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    if not no_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise SystemExit("Install matplotlib from figures/requirements.txt or pass --no-plots.") from exc
        colors = {"A": "#49677A", "B": "#16806A", "C": "#C16B3D"}
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for method in METHODS:
            axes[0].hist(score_values[method, "relevant"], bins=35, density=True,
                         histtype="step", linewidth=1.8, color=colors[method], label=method)
        axes[0].set_title("Scores for judged relevant pairs")
        axes[0].set_xlabel("Relevance score (logit difference)")
        axes[0].set_ylabel("Density")
        axes[0].legend()
        for method in METHODS:
            axes[1].hist(score_values[method, "judged_nonrelevant"], bins=35, density=True,
                         histtype="step", linewidth=1.8, color=colors[method], label=method)
        axes[1].set_title("Scores for judged non-relevant pairs")
        axes[1].set_xlabel("Relevance score (logit difference)")
        axes[1].set_ylabel("Density")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(output / "score_distributions.png", dpi=220)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        ab = [abs(x) for x in score_error["A_B"]]
        cb = [abs(x) for x in score_error["C_B"]]
        axes[0].boxplot([ab, cb], tick_labels=["|A-B|", "|C-B|"], showfliers=True)
        axes[0].set_yscale("symlog", linthresh=1e-7)
        axes[0].set_ylabel("Absolute score difference")
        axes[0].set_title("Numerical deviation across 1,240 pairs")
        for key, label in (("spearman_A_B", "A vs B"), ("spearman_B_C", "B vs C"),
                           ("spearman_A_C", "A vs C")):
            vals = [r[key] for r in query_rows]
            axes[1].hist(vals, bins=12, alpha=.48, label=label)
        axes[1].set_xlim(-1.05, 1.05)
        axes[1].set_xlabel("Per-query Spearman rank correlation")
        axes[1].set_ylabel("Number of queries")
        axes[1].set_title("Rank agreement by query")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(output / "score_and_rank_diagnostics.png", dpi=220)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        for method in METHODS:
            subset = [r for r in token_time_rows if r["method"] == method]
            ax.scatter([r["sum_tokens"] for r in subset], [r["e2e_median_ms"] for r in subset],
                       label=method, color=colors[method], alpha=.85)
        ax.set_xlabel("Total effective input tokens across 20 candidates")
        ax.set_ylabel("End-to-end reranking latency (ms)")
        ax.set_title("Input volume and latency (16 repeated queries)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "token_volume_latency.png", dpi=220)
        plt.close(fig)

    print(f"Wrote extended diagnostics for {len(qrels)} test queries to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "eda" / "extended")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    main(args.output, args.no_plots)
