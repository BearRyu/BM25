"""Reconstruct paired test-query quality and timing from the released experiment."""
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from study_io import metrics, qrels, read, read_csv, write_csv

METHODS = ("BM25", "A", "B", "C")
EPS = 1e-12


def direction(delta):
    if abs(delta) <= EPS:
        return "equal"
    return "up" if delta > 0 else "down"


def load_orders(results):
    by_rank = defaultdict(dict)
    with (results / "rankings.tsv").open(encoding="utf-8", newline="") as stream:
        for qid, _, doc, rank, _, condition in csv.reader(stream, delimiter="\t"):
            positions = by_rank[qid, condition]
            rank = int(rank)
            if rank in positions:
                raise ValueError(f"Duplicate rank for {qid}/{condition}/{rank}")
            positions[rank] = doc
    orders = {}
    for key, positions in by_rank.items():
        if set(positions) != set(range(1, 21)) or len(set(positions.values())) != 20:
            raise ValueError(f"Invalid 20-document order for {key}")
        orders[key] = [positions[r] for r in range(1, 21)]
    return orders


def timed_medians(results, test_ids):
    obs = defaultdict(dict)
    plan = read(results / "timing_plan.json")
    primary = set(plan["primary_e2e_qids"])
    if not primary <= test_ids or set(plan["head_qids"]) != test_ids:
        raise ValueError("Timing plan must refer to held-out queries")
    for row in read_csv(results / "timings.csv"):
        key = row["scope"], row["qid"], row["condition"]
        repeat = int(row["repeat"])
        ns = int(row["elapsed_ns"])
        calls = int(row["inner_calls"])
        if repeat in obs[key] or calls < 1 or ns < 1:
            raise ValueError(f"Invalid raw timing: {key}/{repeat}")
        ms = ns / calls / 1e6
        if not math.isclose(ms, float(row["per_call_ms"]), abs_tol=1e-9):
            raise ValueError(f"Timing field mismatch for {key}")
        obs[key][repeat] = ms
    expected = {(scope, q, c) for scope, group in (("head", test_ids), ("e2e", primary))
                for q in group for c in METHODS[1:]}
    if set(obs) != expected:
        raise ValueError("Timing measurements and plan disagree")
    for key, repeats in obs.items():
        n = 6 if key[0] == "e2e" else 12
        if set(repeats) != set(range(1, n + 1)):
            raise ValueError(f"Incomplete timing repeats for {key}")
    return {key: median(r.values()) for key, r in obs.items()}, primary


def percentile(values, p):
    """Linear interpolation of order statistics, equivalent to numpy's default."""
    x = sorted(values)
    j = (len(x) - 1) * p
    i = int(j)
    return x[i] + (j - i) * (x[min(i + 1, len(x) - 1)] - x[i])


def main(output):
    results = ROOT / "results"
    labels = qrels(ROOT / "data" / "reference_qrels" / "test.tsv")
    orders = load_orders(results)
    published = {(r["qid"], r["condition"]): r for r in read_csv(results / "per_query.csv")}
    keys = {(q, c) for q in labels for c in METHODS}
    if set(orders) != keys or set(published) != keys:
        raise ValueError("Test qrels, rankings and reported metrics must cover the same queries")
    timing, primary = timed_medians(results, set(labels))
    queries = []
    for q in sorted(labels, key=int):
        judged = labels[q]
        positive = {doc for doc, grade in judged.items() if grade > 0}
        pool = set(orders[q, "BM25"])
        row = dict(qid=int(q), positive_qrels=len(positive), positives_in_pool=len(positive & pool),
                   judged_zero_in_pool=sum(judged.get(d) == 0 for d in pool),
                   unjudged_in_pool=len(pool - judged.keys()))
        for c in METHODS:
            order = orders[q, c]
            if set(order) != pool:
                raise ValueError(f"Candidate set changed at {q}/{c}")
            ndcg, recall = metrics(order, judged)
            check = published[q, c]
            for value, field in ((ndcg, "ndcg_at_10"), (recall, "recall_at_10"),
                                 (len(positive), "positive_qrels"),
                                 (row["positives_in_pool"], "positives_in_pool")):
                if abs(value - float(check[field])) > EPS:
                    raise ValueError(f"Mismatch on {q}/{c}/{field}")
            row["ndcg_" + c], row["recall_" + c] = ndcg, recall
        ideal_order = sorted(orders[q, "BM25"], key=lambda d: d not in positive)
        row["oracle_ndcg"], row["oracle_recall"] = metrics(ideal_order, judged)
        if row["oracle_ndcg"] + EPS < max(row["ndcg_" + c] for c in METHODS):
            raise ValueError(f"Candidate ceiling below measured quality for {q}")
        b, c_order = orders[q, "B"], orders[q, "C"]
        row.update(delta_C_B=row["ndcg_C"] - row["ndcg_B"],
                   delta_recall_C_B=row["recall_C"] - row["recall_B"],
                   full_order_changed_A_B=int(orders[q, "A"] != b),
                   full_order_changed_C_B=int(c_order != b),
                   top10_order_changed_C_B=int(c_order[:10] != b[:10]),
                   top10_set_changed_C_B=int(set(c_order[:10]) != set(b[:10])))
        for scope in ("head", "e2e"):
            for cond in METHODS[1:]:
                row[f"{scope}_{cond}_ms"] = timing.get((scope, q, cond))
        for cond in ("B", "C"):
            row[f"delta_e2e_{cond}_A_ms"] = (row[f"e2e_{cond}_ms"] - row["e2e_A_ms"]
                                              if q in primary else None)
        queries.append(row)
    primary_rows = [r for r in queries if r["e2e_A_ms"] is not None]
    differences = [r["delta_C_B"] for r in queries]
    loo = [{"omitted_qid": r["qid"], "mean_delta": (math.fsum(differences) - r["delta_C_B"]) /
            (len(differences) - 1)} for r in queries]
    delta_t = {}
    for cond in ("B", "C"):
        diffs = [r[f"delta_e2e_{cond}_A_ms"] for r in primary_rows]
        delta_t[cond] = dict(faster=sum(x < 0 for x in diffs), slower=sum(x > 0 for x in diffs),
                             median_of_paired_differences_ms=median(diffs),
                             q25_ms=percentile(diffs, .25), q75_ms=percentile(diffs, .75),
                             difference_of_condition_medians_ms=median(r[f"e2e_{cond}_ms"] for r in primary_rows)
                             - median(r["e2e_A_ms"] for r in primary_rows))
    summary = dict(test_queries=len(queries), primary_timed_queries=len(primary_rows),
                   positive_query_document_pairs=sum(r["positive_qrels"] for r in queries),
                   candidate_judgments={field: sum(r[field] for r in queries)
                                        for field in ("positives_in_pool", "judged_zero_in_pool", "unjudged_in_pool")},
                   zero_positive_pool_queries=sum(r["positives_in_pool"] == 0 for r in queries),
                   mean_ndcg={c: mean(r["ndcg_" + c] for r in queries) for c in METHODS},
                   mean_oracle_ndcg=mean(r["oracle_ndcg"] for r in queries),
                   C_vs_B_quality=dict(Counter(direction(d) for d in differences)),
                   C_vs_B_change_counts={field:sum(r[field] for r in queries) for field in
                                         ("full_order_changed_C_B", "top10_order_changed_C_B", "top10_set_changed_C_B")},
                   mean_delta_C_B=mean(differences), median_delta_C_B=median(differences),
                   leave_one_out_min=min(loo, key=lambda x:x["mean_delta"]),
                   leave_one_out_max=max(loo, key=lambda x:x["mean_delta"]),
                   primary_timing=delta_t, primary_joint_C_vs_A=dict(Counter(
                       direction(r["ndcg_C"] - r["ndcg_A"]) + "_quality__" +
                       direction(r["delta_e2e_C_A_ms"]) + "_latency" for r in primary_rows)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "query_eda.csv", queries)
    (output / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                        allow_nan=False) + "\n", encoding="utf-8")
    print(f"Rebuilt {len(queries)} test rows, including {len(primary_rows)} repeated end-to-end timings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    main(parser.parse_args().output)
