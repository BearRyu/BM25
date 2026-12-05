"""Audit a released reranker run from document IDs, judgments, scores and CPU-readable clocks."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
import statistics
import struct


ROOT = Path(__file__).resolve().parents[1]
ALPHAS = {0.0: "C0", 0.25: "C025", 0.5: "C05", 0.75: "C075", 1.0: "C1"}
QUALITY_TOL = 1e-10


def require(test, message):
    if not test:
        raise ValueError(message)


def near(found, expected, name, *, atol=QUALITY_TOL, rtol=1e-8):
    require(math.isclose(float(found), float(expected), abs_tol=atol, rel_tol=rtol),
            f"{name}: export {found}, independently computed {expected}")


def rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ordered_id(value):
    return (0, int(value), value) if value.isdecimal() else (1, 0, value)


def quantile(values, p):
    sorted_values = sorted(values)
    x = (len(sorted_values) - 1) * p
    lo, hi = math.floor(x), math.ceil(x)
    return sorted_values[lo] + (x - lo) * (sorted_values[hi] - sorted_values[lo])


def qrels_from(path):
    qrels = defaultdict(dict)
    for row in rows(path, "\t"):
        q, d, g = row["query-id"], row["corpus-id"], int(row["score"])
        require(d not in qrels[q], f"Duplicate judgment {q}/{d}")
        qrels[q][d] = g
    require(bool(qrels), f"Empty judgments {path}")
    return qrels


def evaluate(ranking, qrels, k=10):
    positive = {d: g for d, g in qrels.items() if g > 0}
    best = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(positive.values(), reverse=True)[:k]))
    gain = sum(positive.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(ranking[:k]))
    return (gain / best if best else 0.0,
            sum(doc in positive for doc in ranking[:k]) / len(positive) if positive else 0.0)


@dataclass
class ScoredDoc:
    identifier: str
    rank: int
    scores: dict[str, float]


def input_ids(data, qrels):
    candidate_map = {}
    with (data / "frozen_candidates.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            r = json.loads(line)
            q = str(r["qid"])
            ids = [str(d) for d in r["doc_ids"]]
            require(q not in candidate_map and ids and len(ids) == len(set(ids)), f"Invalid candidates {q}")
            candidate_map[q] = ids
    expected_queries = set(qrels["dev"]) | set(qrels["test"])
    require(not set(qrels["dev"]).intersection(qrels["test"]), "Development and test IDs overlap")
    require(set(candidate_map) == expected_queries, "Frozen candidates do not match the evaluated splits")
    bm25 = defaultdict(dict)
    for row in rows(data / "bm25_scores.tsv", "\t"):
        q, d, rank = row["qid"], row["doc_id"], int(row["rank"])
        require(q in candidate_map and d not in bm25[q], f"Unexpected BM25 row {q}/{d}")
        require(1 <= rank <= len(candidate_map[q]) and candidate_map[q][rank - 1] == d,
                f"Candidate ordering differs from original BM25: {q}/{d}")
        score = float(row["bm25_score"])
        require(math.isfinite(score), "Nonfinite BM25 score")
        bm25[q][d] = score
    for q, docs in candidate_map.items():
        require(set(bm25[q]) == set(docs), f"Incomplete BM25 raw scores: {q}")
        by_original_score = sorted(docs, key=lambda doc: (-bm25[q][doc], doc))
        require(by_original_score == docs, f"Original BM25 score or document-ID tie ordering differs: {q}")
    return candidate_map, bm25


def parse_scores(path, schema, qrels, candidates):
    grouped = defaultdict(list)
    seen = set()
    for row in rows(path):
        q, doc = row["qid"], row["docid"]
        rank = int(row["candidate_rank"])
        require(q in qrels and (q, doc) not in seen, f"Unknown/duplicate scored pair: {q}/{doc}")
        require(1 <= rank <= len(candidates[q]) and candidates[q][rank - 1] == doc,
                f"Score's original rank disagrees with frozen BM25: {q}/{doc}/{rank}")
        vals = {label: float(row[label]) for label in schema}
        require(all(math.isfinite(s) for s in vals.values()), f"Nonfinite document score: {q}/{doc}")
        grouped[q].append(ScoredDoc(doc, rank, vals))
        seen.add((q, doc))
    require(set(grouped) == set(qrels), f"Incomplete query coverage in {path.name}")
    for q, docs in grouped.items():
        require(len(docs) == len(candidates[q]), f"Missing scored candidates: {q}")
    return grouped


def rankings_for(docs, label):
    if label == "BM25":
        return [d.identifier for d in sorted(docs, key=lambda d: d.rank)]
    return [d.identifier for d in sorted(docs, key=lambda d: (-d.scores[label], d.rank))]


def all_quality(scored, qrels, labels):
    return {(q, label): evaluate(rankings_for(docs, label), qrels[q])
            for q, docs in scored.items() for label in labels}


def calculate_dev(scored, qrels):
    quality = all_quality(scored, qrels, list(ALPHAS.values()))
    values = {a: tuple(statistics.fmean(quality[q, label][i] for q in qrels) for i in (0, 1))
              for a, label in ALPHAS.items()}
    selected = min(values, key=lambda a: (-round(values[a][0], 12), a))
    return selected, values


def coverage(qrels, candidates):
    positives, inside_total, zero_ids, recalls = 0, 0, [], []
    judgments = 0
    for q, judged in qrels.items():
        keys = {d for d, grade in judged.items() if grade > 0}
        inside = len(keys.intersection(candidates[q]))
        judgments += len(judged)
        positives += len(keys)
        inside_total += inside
        if not inside:
            zero_ids.append(q)
        recalls.append(inside / len(keys) if keys else 0.0)
    return {"queries": len(qrels), "qrels": judgments, "positive_qrels": positives,
            "positive_qrels_in_candidates": inside_total, "queries_with_positive_candidate": len(qrels)-len(zero_ids),
            "queries_without_positive_candidate": len(zero_ids), "ids_without_positive_candidate": sorted(zero_ids, key=ordered_id),
            "query_document_candidates": sum(len(candidates[q]) for q in qrels),
            "mean_query_recall_at_20": statistics.fmean(recalls),
            "micro_fraction_positives_in_candidates": inside_total / positives if positives else 0.0}


def compare_heads(scored, dev=False, alpha=0.0):
    errors, mix_errors, max_displacement = [], [], 0
    swaps = pairs = same_full = same_head = same_top10 = same_set10 = same_top1 = 0
    for docs in scored.values():
        ra, rb = rankings_for(docs, "A"), rankings_for(docs, "B")
        offsets = {d: i for i, d in enumerate(rb)}
        same_full += ra == rb
        same_top1 += ra[:1] == rb[:1]
        same_top10 += ra[:10] == rb[:10]
        same_set10 += set(ra[:10]) == set(rb[:10])
        max_displacement = max(max_displacement, *(abs(i - offsets[d]) for i, d in enumerate(ra)))
        swaps += sum(offsets[left] > offsets[right] for left, right in itertools.combinations(ra, 2))
        pairs += math.comb(len(ra), 2)
        for record in docs:
            z = record.scores
            error = abs(z["A"] - z["B"])
            errors.append(error)
            same_head += error == 0
            upper = z["C1"] if dev else z["U"]
            for weight, name in (ALPHAS.items() if dev else [(alpha, "C")]):
                expected = (1 - weight) * z["B"] + weight * upper
                delta = abs(z[name] - expected)
                mix_errors.append(delta)
                tolerance = 0.0005 + 0.00002 * max(abs(z["B"]), abs(upper), abs(expected))
                require(delta <= tolerance, f"Fused score inconsistent with component margins: {record.identifier}/{name}")
    return {"queries": len(scored), "scored_documents": len(errors),
            "a_b_scores_exactly_equal_as_exported": same_head, "a_b_mean_absolute_score_error": statistics.fmean(errors),
            "a_b_p95_absolute_score_error": quantile(errors, .95), "a_b_max_absolute_score_error": max(errors),
            "linear_fusion_max_absolute_reconstruction_error": max(mix_errors), "same_top_1": same_top1,
            "same_ordered_top_10": same_top10, "same_set_top_10": same_set10, "same_full_order": same_full,
            "queries_with_a_b_order_change": len(scored) - same_full, "unordered_document_pairs_checked": pairs,
            "a_b_rank_inversions": swaps, "largest_a_b_rank_displacement": max_displacement}


def sign(value):
    return "up" if value > QUALITY_TOL else "down" if value < -QUALITY_TOL else "tie"


def case_details(q, docs, judgments, result, alpha):
    before, after = rankings_for(docs, "B"), rankings_for(docs, "C")
    old, new = ({doc: i for i, doc in enumerate(lst, 1)} for lst in (before, after))
    def discount(rank):
        return 1 / math.log2(rank + 1) if rank <= 10 else 0.0

    gains = {}
    for doc, grade in judgments.items():
        if grade > 0 and doc in old:
            gains[doc] = grade * (discount(new[doc]) - discount(old[doc]))
    delta = result[q, "C"][0] - result[q, "B"][0]
    info = {"query_id": q, "ndcg_b": result[q, "B"][0], "ndcg_c": result[q, "C"][0], "delta": delta}
    if abs(delta) <= QUALITY_TOL or not gains:
        info["top10_identical"] = before[:10] == after[:10]
        return info
    chosen = min(gains, key=lambda d: (-(1 if delta > 0 else -1) * gains[d], ordered_id(d)))
    crossed = [
        d for d in old if (old[d] - old[chosen]) * (new[d] - new[chosen]) < 0
        and ((new[d] > new[chosen]) == (delta > 0))
    ]
    rival = min(crossed, key=lambda d: (old[d] if delta > 0 else new[d], ordered_id(d))) if crossed else None
    values = {r.identifier: r for r in docs}
    for key, d in [("moving_relevant_document", chosen), ("crossing_document", rival)]:
        if d is None:
            continue
        r = values[d]
        info[key] = {"doc_id": d, "qrel": judgments.get(d), "candidate_rank": r.rank,
                     "rank_b": old[d], "rank_c": new[d], "lower_margin_b": r.scores["B"],
                     "uppercase_margin_u": r.scores["U"], "fused_margin_c": r.scores["C"],
                     "algebraic_expected_shift": alpha * (r.scores["U"] - r.scores["B"])}
    return info


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_hashes(directory, recorded, expected_names):
    require(set(recorded) == set(expected_names), f"Unexpected digest list: {sorted(recorded)}")
    for filename in expected_names:
        require(recorded[filename] == digest(directory / filename), f"Digest changed: {filename}")


def float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def raw_logit_agreement(scored):
    errors_b, errors_u = [], []
    for q, docs in scored.items():
        for doc in docs:
            z = doc.scores
            full_lower = float32(z["logit_yes"] - z["logit_no"])
            full_upper = float32(z["logit_Yes"] - z["logit_No"])
            require(z["A"] == full_lower, f"Full scorer differs from the two lowercase logits: {q}/{doc.identifier}")
            for expected, value, errors in [(full_lower, z["B"], errors_b), (full_upper, z["U"], errors_u)]:
                error = abs(expected - value)
                errors.append(error)
                require(error <= 0.0005 + 0.00002 * abs(expected),
                        f"Compact margin disagrees with full vocabulary logits: {q}/{doc.identifier}")
    return {"lowercase_full_margin_exact_on_all_documents": True, "max_b_vs_full_lower": max(errors_b),
            "max_u_vs_full_upper": max(errors_u), "count_per_comparison": len(errors_b)}


def review_qualities(outfile, quality, judgments, candidate_map):
    seen = set()
    for row in rows(outfile):
        q, name = row["qid"], row["condition"]
        key = q, name
        require(key in quality and key not in seen, f"Unexpected per-query record: {outfile.name}/{key}")
        seen.add(key)
        near(row["ndcg_at_10"], quality[key][0], f"nDCG@10/{key}")
        near(row["recall_at_10"], quality[key][1], f"Recall@10/{key}")
        positive = {doc for doc, grade in judgments[q].items() if grade > 0}
        require(int(row["positive_qrels"]) == len(positive), f"False recall denominator: {key}")
        require(int(row["positives_in_pool"]) == len(positive.intersection(candidate_map[q])),
                f"False pool coverage: {key}")
    require(seen == set(quality), f"Missing per-query rows: {outfile.name}")


def check_ranking_file(path, scored):
    by_doc = {q: {doc.identifier: doc for doc in docs} for q, docs in scored.items()}
    by_query = {(q, arm): rankings_for(docs, arm)
                for q, docs in scored.items() for arm in ("BM25", "A", "B", "C")}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for q, q0, d, r, raw, condition in csv.reader(stream, delimiter="\t"):
            rank = int(r)
            require(q0 == "Q0" and (q, condition) in by_query, "Unexpected exported ranking")
            ranking = by_query[q, condition]
            require(1 <= rank <= len(ranking) and ranking[rank - 1] == d and (q, condition, rank) not in seen,
                    f"Incorrect rank or repeated document: {q}/{condition}/{rank}/{d}")
            seen.add((q, condition, rank))
            doc = by_doc[q][d]
            expected = -doc.rank if condition == "BM25" else doc.scores[condition]
            require(float(raw) == expected, f"Exported score differs from raw score: {q}/{d}/{condition}")
    require(len(seen) == sum(len(r) for r in by_query.values()), "Incomplete exported rankings")
    return len(seen)


def quality_by_arm(quality, qids, labels):
    return {arm: {"ndcg_at_10": statistics.fmean(quality[q, arm][0] for q in qids),
                  "recall_at_10": statistics.fmean(quality[q, arm][1] for q in qids)} for arm in labels}


def token_coverage(path, qrels, candidates, limit):
    seen = set()
    totals = {}
    for r in rows(path):
        s, q = r["split"], r["qid"]
        require(s in qrels and q in qrels[s] and (s, q) not in seen, "Unexpected token-length row")
        seen.add((s, q))
        n, truncated = int(r["n_candidates"]), int(r["n_truncated"])
        lo, hi, count, padded = (int(r[f]) for f in ("min_tokens", "max_tokens", "sum_tokens", "padded_tokens"))
        require(n == len(candidates[q]) and 0 <= truncated <= n and 1 <= lo <= hi <= limit and
                n * lo <= count <= n * hi == padded and (not truncated or hi == limit),
                f"Inconsistent fixed-batch length statistics: {s}/{q}")
        t = totals.setdefault(s, {"candidate_pairs": 0, "truncated_document_inputs": 0, "effective_tokens": 0, "padded_tokens": 0})
        t["candidate_pairs"] += n
        t["truncated_document_inputs"] += truncated
        t["effective_tokens"] += count
        t["padded_tokens"] += padded
    require(len(seen) == sum(len(qs) for qs in qrels.values()), "Missing length rows")
    return totals


def verify_quality(root, data, out, cfg):
    qrels = {split: qrels_from(data / "reference_qrels" / f"{split}.tsv") for split in ("dev", "test")}
    require(all(g in {0, 1} for split in qrels.values() for labels in split.values() for g in labels.values()),
            "Unexpected grade in this frozen binary benchmark")
    candidates, bm25 = input_ids(data, qrels)
    manifest = read_json(data / "candidate_manifest.json")
    require(all(len(p) == cfg["candidates"] for p in candidates.values()), "Incorrect fixed list size")
    cov = {split: coverage(qrels[split], candidates) for split in qrels}
    for split, actual in cov.items():
        expected = manifest["split_coverage"][split]
        require(actual.keys() == expected.keys(), f"Coverage schema mismatch for {split}")
        for name, value in actual.items():
            if isinstance(value, list):
                require(value == expected[name], f"Candidate coverage IDs differ for {split}")
            else:
                near(expected[name], value, f"coverage/{split}/{name}")
        require(digest(data / "reference_qrels" / f"{split}.tsv") == manifest["sha256"][f"qrels/{split}.tsv"],
                f"Reference qrels do not match frozen source: {split}")
    require(digest(data / "frozen_candidates.jsonl") == manifest["sha256"]["candidates.jsonl"],
            "Archival candidate file does not match model input file")
    lock = read_json(out / "selection.json")
    meta = read_json(out / "quality_metadata.json")
    require((cfg["model_id"], cfg["revision"], cfg["allow_tf32"], cfg["max_tokens"], cfg["attention"]) ==
            (meta["model_id"], meta["revision"], meta["allow_tf32"], meta["max_tokens"], meta["attention_implementation"])
            and meta["dtype"] == "torch." + cfg["dtype"], "Runtime metadata differs from the frozen model configuration")
    require(meta["n_dev"] == len(qrels["dev"]) and meta["n_test"] == len(qrels["test"])
            and meta["candidate_count"] == cfg["candidates"], "Split or candidate denominators changed")
    require(lock["stage"] == "dev_only" and lock["dev_query_ids"] == sorted(qrels["dev"]), "Development lock IDs differ")
    require(set(lock["source_sha256"]) == {"corpus.jsonl", "queries.jsonl", "candidates.jsonl", "qrels/dev.tsv"},
            "Development lock unexpected inputs")
    require(meta["input_digests"] == manifest["sha256"] and
            all(manifest["sha256"].get(k) == v for k, v in lock["source_sha256"].items()), "Source digests disagree")
    require(meta["config_sha256"] == lock["config_sha256"] == digest(root / "configs" / "protocol.json"),
            "Quality configuration fingerprint differs from development lock")
    require(meta["selection_sha256"] == digest(out / "selection.json") and meta["token_ids"] == lock["token_ids"],
            "Test did not use the recorded development selection")
    check_hashes(out, lock["dev_output_sha256"], ["dev_scores.csv", "dev_per_query.csv", "dev_grid.csv"])
    check_hashes(out, meta["test_output_sha256"], ["test_scores.csv", "per_query.csv", "rankings.tsv", "token_lengths.csv"])
    check_hashes(root / "scripts", meta["source_hashes"], ["score_quality.py", "qwen_runtime.py", "study_io.py"])
    require(lock["runtime_sha256"] == meta["source_hashes"]["qwen_runtime.py"], "Scoring runtime changed after selection")
    fields = ["A", "B", "U", "logit_yes", "logit_no", "logit_Yes", "logit_No"]
    dev = parse_scores(out / "dev_scores.csv", fields + list(ALPHAS.values()), qrels["dev"], candidates)
    test = parse_scores(out / "test_scores.csv", fields + ["C"], qrels["test"], candidates)
    alpha, dev_values = calculate_dev(dev, qrels["dev"])
    require(cfg["alphas"] == list(ALPHAS) and lock["alpha"] == alpha == meta["alpha"], "Held-out weight disagrees with development")
    dev_labels, test_labels = ("BM25", "A", "B", *ALPHAS.values()), ("BM25", "A", "B", "C")
    dev_q = all_quality(dev, qrels["dev"], dev_labels)
    test_q = all_quality(test, qrels["test"], test_labels)
    review_qualities(out / "dev_per_query.csv", dev_q, qrels["dev"], candidates)
    review_qualities(out / "per_query.csv", test_q, qrels["test"], candidates)
    dev_quality = quality_by_arm(dev_q, qrels["dev"], dev_labels)
    grid = rows(out / "dev_grid.csv")
    require(len(grid) == len(dev_labels) and {g["condition"] for g in grid} == set(dev_labels), "Development grid arms missing")
    for row in grid:
        label = row["condition"]
        require(int(row["n_queries"]) == len(qrels["dev"]), "Unexpected number of development queries")
        for name, value in dev_quality[label].items():
            near(row[name], value, f"dev grid/{label}/{name}")
        if label in ALPHAS.values():
            require(ALPHAS[float(row["alpha"])] == label, "Incorrect development weight label")
        else:
            require(not row["alpha"], "Unexpected weight on a baseline")
    selected = lock["selected"]
    require(selected["condition"] == ALPHAS[alpha] and selected["alpha"] == alpha, "Incorrect selected grid row")
    for name, value in dev_quality[selected["condition"]].items():
        near(selected[name], value, f"frozen development winner/{name}")
    test_ab = compare_heads(test, alpha=alpha)
    near(meta["qa"]["max_test_abs_A_minus_B"], test_ab["a_b_max_absolute_score_error"], "A/B margin error")
    require(meta["qa"]["identical_A_B_full_orders"] == test_ab["same_full_order"], "A/B agreement count differs")
    report = {
        "development_alpha": alpha, "dev_ndcg_by_alpha": {str(a): values[0] for a, values in dev_values.items()},
        "macro_quality": {"dev": dev_quality, "test": quality_by_arm(test_q, qrels["test"], test_labels)},
        "pool_coverage": cov, "input_token_coverage": token_coverage(out / "token_lengths.csv", qrels, candidates, cfg["max_tokens"]),
        "bm25_raw_scores_checked": sum(len(records) for records in bm25.values()),
        "verified_trec_records": check_ranking_file(out / "rankings.tsv", test),
        "trec_bm25_encoding": "Minus frozen candidate rank. Original BM25 scores checked separately in data/bm25_scores.tsv.",
        "margin_and_rank_agreement": {"dev": compare_heads(dev, dev=True), "test": test_ab},
        "raw_logits": {"dev": raw_logit_agreement(dev), "test": raw_logit_agreement(test)}
    }
    return report, qrels["test"], test, test_q


def select_timed_queries(qids, salt, limit):
    return sorted(qids, key=lambda q: (sha256((salt + q).encode("utf-8")).hexdigest(), q))[:limit]


def read_clock(row, expected_inner):
    ns, inner = int(row["elapsed_ns"]), int(row["inner_calls"])
    require(ns > 0 and inner == expected_inner, f"Invalid block time: {row}")
    ms = ns / (inner * 1_000_000)
    near(row["per_call_ms"], ms, "clock normalization", atol=1e-12, rtol=1e-12)
    return ms


def check_balanced_schedule(info, repeats, qids):
    arms = ("A", "B", "C")
    permutations = set(itertools.permutations(arms))
    require(repeats > 0 and repeats % 6 == 0, "Three-arm schedule needs complete permutation blocks")
    for q in qids:
        for start in range(1, repeats + 1, 6):
            observed = set()
            for rep in range(start, start + 6):
                records = [info[q, rep, arm] for arm in arms]
                positions = sorted((pos, arm) for (pos, _, _), arm in zip(records, arms))
                require([p for p, _ in positions] == [1, 2, 3], f"Overlapping order positions: {q}/{rep}")
                serial = [info[q, rep, arm][1] for _, arm in positions]
                require(serial == list(range(serial[0], serial[0] + 3)), f"Noncontiguous crossover: {q}/{rep}")
                observed.add(tuple(arm for _, arm in positions))
            require(observed == permutations, f"Unbalanced condition orders: {q}/{start}")


def verify_clocks(out, cfg, qids, plan):
    primary = select_timed_queries(qids, cfg["e2e_sample_salt"], cfg["e2e_sample"])
    require(primary == plan["primary_e2e_qids"] and sorted(qids) == plan["head_qids"], "Timed query set differs")
    require(sorted(set(qids) - set(primary)) == plan["supplementary_ids"], "Unexpected supplementary query IDs")
    clock = rows(out / "timings.csv")
    scalars, timings = {}, {}
    arms = ("A", "B", "C")
    for scope, ids, repeats, inner in [("head", sorted(qids), cfg["head_repeats"], cfg["head_inner_calls"]),
                                       ("e2e", primary, cfg["e2e_repeats"], 1)]:
        schedule = {}
        sample = [c for c in clock if c["scope"] == scope]
        require([int(r["sequence"]) for r in sample] == list(range(1, len(sample) + 1)),
                f"Missing or unordered timing sequence: {scope}")
        for row in sample:
            q, rep, arm = row["qid"], int(row["repeat"]), row["condition"]
            require(q in ids and 1 <= rep <= repeats and arm in arms and (q, rep, arm) not in schedule,
                    f"Invalid or duplicate timed run: {scope}/{q}/{rep}/{arm}")
            schedule[q, rep, arm] = int(row["position"]), int(row["sequence"]), read_clock(row, inner)
        require(len(schedule) == len(ids) * repeats * len(arms), f"Incomplete timing coverage: {scope}")
        check_balanced_schedule(schedule, repeats, ids)
        timings[scope] = schedule
        for arm in arms:
            for q in ids:
                scalars[scope, arm, q] = statistics.median(schedule[q, rep, arm][2] for rep in range(1, repeats + 1))
    require(len(clock) == sum(map(len, timings.values())), "Unknown timing scope")
    reported = set()
    for row in rows(out / "per_query_timing.csv"):
        key = row["scope"], row["condition"], row["qid"]
        require(key in scalars and key not in reported and int(row["repeats"]) == cfg[f"{key[0]}_repeats"],
                f"Invalid per-query timing coverage: {key}")
        near(row["latency_median_ms"], scalars[key], f"per-query median/{key}")
        reported.add(key)
    require(reported == set(scalars), "Missing timing medians")
    extra = rows(out / "supplementary_timings.csv")
    once, new_orders = {}, defaultdict(list)
    for row in extra:
        q, arm = row["qid"], row["condition"]
        require(q in qids and arm in arms and (q, arm) not in once and int(row["repeat"]) == 1, "Invalid single-shot record")
        ms = read_clock(row, 1)
        once[q, arm] = ms
        pos, seq = int(row["position"]), int(row["sequence"])
        if q in primary:
            require(row["origin"] == "primary_repeat_one" and row["scope"] == "e2e", "Wrong primary timing reuse")
            require((pos, seq, ms) == timings["e2e"][q, 1, arm], "Primary single shot is not its original first repetition")
        else:
            require(row["origin"] == "additional_single_shot" and row["scope"] == "supplementary_extra",
                    "Incorrect additional single-shot scope")
            new_orders[q].append((pos, arm))
    require(len(once) == len(qids) * len(arms), "Missing single-shot timings")
    order_counts = Counter()
    for q, records in new_orders.items():
        records.sort()
        require([p for p, _ in records] == [1, 2, 3], f"Incomplete single-shot order: {q}")
        order_counts[tuple(a for _, a in records)] += 1
    counts = [order_counts[p] for p in itertools.permutations(arms)]
    require(max(counts) - min(counts) <= 1, "Unbalanced extra single-shot orders")
    summaries = rows(out / "supplementary_summary.csv")
    require(len(summaries) == 3 and {r["condition"] for r in summaries} == set(arms), "Incomplete single-shot summary")
    single = {}
    for row in summaries:
        arm = row["condition"]
        series = [once[q, arm] for q in qids]
        require(int(row["n_queries"]) == len(series) and int(row["repeated_queries"]) == 0, "Incorrect supplementary unit")
        single[arm] = {}
        for p in (50, 95):
            name = f"single_shot_p{p}_ms"
            single[arm][name] = quantile(series, p / 100)
            near(row[name], single[arm][name], f"supplement/{arm}/{name}")
    report = {
        "primary_e2e_qids": primary, "head_query_count": len(qids), "quality_query_count": len(qids),
        "e2e_repetitions_per_arm_query": cfg["e2e_repeats"], "head_repetitions_per_arm_query": cfg["head_repeats"],
        "head_inner_calls_per_observation": cfg["head_inner_calls"], "head_and_e2e_observation_counts": {
            scope: len(s) for scope, s in timings.items()}, "per_query_medians_checked": len(reported),
        "balanced_three_condition_order_in_every_six_repetitions": True,
        "supplementary_single_observation_per_arm_per_query": {
            "query_count": len(qids), "reused_first_primary_observations_per_arm": len(primary),
            "new_single_shots_per_arm": len(new_orders), "summary": single}}
    return scalars, report


def bootstrap_draws(n, cfg):
    import numpy as np
    return np.random.default_rng(cfg["bootstrap_seed"]).integers(0, n, size=(cfg["bootstrap_samples"], n))


def reduce_draws(values, draws, mode):
    import numpy as np
    observations = np.asarray(values, dtype="float64")[draws]
    if mode == "mean":
        return observations.sum(axis=1) / observations.shape[1]
    observations.sort(axis=1)
    x = mode * (observations.shape[1] - 1)
    lower, upper = math.floor(x), math.ceil(x)
    return observations[:, lower] + (x - lower) * (observations[:, upper] - observations[:, lower])


def paired_contrasts(out, cfg, test_quality, scalar_times, qids):
    arms, units = ("BM25", "A", "B", "C"), {}
    for c in arms:
        for i, field in enumerate(("ndcg_at_10", "recall_at_10")):
            units[c, field] = {q: test_quality[q, c][i] for q in qids}, "mean"
        for scope in ("head", "e2e"):
            timed = {q: val for (s, arm, q), val in scalar_times.items() if s == scope and arm == c}
            if timed:
                for p in (50, 95):
                    units[c, f"{scope}_p{p}_ms"] = timed, p / 100
    samples = {}
    estimates, boot_values = {}, {}
    for key, (mapped, mode) in units.items():
        ids = sorted(mapped)
        n = len(ids)
        if n not in samples:
            samples[n] = bootstrap_draws(n, cfg)
        series = [mapped[q] for q in ids]
        estimates[key] = statistics.fmean(series) if mode == "mean" else quantile(series, mode)
        boot_values[key] = reduce_draws(series, samples[n], mode)
    summaries = rows(out / "summary.csv")
    require(len(summaries) == len(arms) and {r["condition"] for r in summaries} == set(arms), "Incomplete test summary")
    for row in summaries:
        arm = row["condition"]
        require(int(row["n_queries"]) == len(qids), f"Missing quality queries: {arm}")
        for name in ["n_timed", "n_timed_e2e", "n_timed_head"]:
            expected = 0 if arm == "BM25" else cfg["e2e_sample"] if name != "n_timed_head" else len(qids)
            require(int(row[name]) == expected, f"Timing denominator mismatch: {arm}/{name}")
        for field in ("ndcg_at_10", "recall_at_10", "head_p50_ms", "head_p95_ms", "e2e_p50_ms", "e2e_p95_ms"):
            if (arm, field) in estimates:
                near(row[field], estimates[arm, field], f"test summary/{arm}/{field}")
            else:
                require(row[field] == "", "Missing BM25 timings must be empty")
    contrasts = {}
    for ref, arm in itertools.combinations(arms, 2):
        measures = sorted(metric for c, metric in units if c == arm and (ref, metric) in units)
        for m in measures:
            require(units[ref, m][0].keys() == units[arm, m][0].keys(), "Unpaired query sets")
            a, b = estimates[arm, m], estimates[ref, m]
            ba, bb = boot_values[arm, m], boot_values[ref, m]
            diffs = list(ba - bb)
            result = {"estimate": a - b, "ci_low": float(quantile(diffs, .025)), "ci_high": float(quantile(diffs, .975)),
                      "n_queries": len(units[arm, m][0])}
            if b > 0 and min(bb) > 0:
                relative = list(100 * (ba / bb - 1))
                result["percent_change_from_reference"] = {
                    "estimate": 100 * (a / b - 1), "ci_low": float(quantile(relative, .025)),
                    "ci_high": float(quantile(relative, .975))}
            contrasts[arm, ref, m] = result
    seen = set()
    for row in rows(out / "contrasts.csv"):
        key = row["condition"], row["reference"], row["metric"]
        require(key in contrasts and key not in seen, f"Unexpected contrast: {key}")
        seen.add(key)
        for name in ("estimate", "ci_low", "ci_high", "n_queries"):
            near(row[name], contrasts[key][name], f"paired contrast/{key}/{name}")
    require(seen == set(contrasts), "Missing release contrasts")
    nested = {arm: {m: value for (k, m), value in estimates.items() if k == arm} for arm in arms}
    by_pair = {}
    for (arm, ref, m), record in contrasts.items():
        by_pair.setdefault(f"{arm}_minus_{ref}", {})[m] = record
    return {"summary": nested, "contrasts": by_pair}, samples


def direction_rates(differences, draws):
    counts = Counter(sign(d) for d in differences)
    answer = {}
    for category in ("up", "tie", "down"):
        values = [float(sign(d) == category) * 100 for d in differences]
        boot = reduce_draws(values, draws, "mean")
        answer[category] = {"queries": counts[category], "percent": statistics.fmean(values),
                            "ci_low_percent": float(quantile(boot, .025)), "ci_high_percent": float(quantile(boot, .975))}
    return {"n_queries": len(differences), "direction": answer}


def inspect_queries(qrels, scored, quality, clock_medians, draws, alpha):
    qids = sorted(qrels)
    directional = {}
    for arm, ref in (("C", "B"), ("C", "A"), ("B", "A"), ("C", "BM25")):
        measures = {}
        for j, name in enumerate(("ndcg_at_10", "recall_at_10")):
            differences = [quality[q, arm][j] - quality[q, ref][j] for q in qids]
            measures[name] = direction_rates(differences, draws[len(qids)])
        if ref != "BM25":
            for scope in ("head", "e2e"):
                ids = sorted(q for s, c, q in clock_medians if s == scope and c == arm)
                diffs = [clock_medians[scope, arm, q] - clock_medians[scope, ref, q] for q in ids]
                measures[f"{scope}_per_query_median_ms"] = direction_rates(diffs, draws[len(ids)])
        directional[f"{arm}_minus_{ref}"] = measures
    deltas = {q: quality[q, "C"][0] - quality[q, "B"][0] for q in qids}
    examples = {}
    for category in ("up", "down", "tie"):
        eligible = [q for q in qids if sign(deltas[q]) == category]
        if not eligible:
            examples[category] = None
            continue
        q = min(eligible, key=lambda q: (-abs(deltas[q]) if category != "tie" else 0, ordered_id(q)))
        examples[category] = case_details(q, scored[q], qrels[q], quality, alpha)
    return {
        "direction_definition": "Raw metric increase, equality within absolute 1e-10, or decrease for the same query. Lower time is faster.",
        "direction_rates_and_paired_query_percentile_intervals": directional,
        "c_vs_b_examples": examples,
        "example_rule": "Largest absolute delta within each nDCG direction; smallest numeric query ID breaks ties. Tie example uses the smallest tied ID. Cases illustrate extremes and do not estimate an average.",
        "example_document_rule": "Relevant document with largest within-cutoff DCG contribution change in the query's direction. Rival is the best pre-change (up) or post-change (down) document crossing it. Null qrel means unjudged."}


def verify_release(root, data, out):
    cfg = read_json(root / "configs" / "protocol.json")
    report, qrels, scores, units = verify_quality(root, data, out, cfg)
    final = read_json(out / "metadata.json")
    quality_meta = read_json(out / "quality_metadata.json")
    require(all(final.get(k) == v for k, v in quality_meta.items()), "Final metadata differs from frozen quality stage")
    plan = read_json(out / "timing_plan.json")
    require(plan == final["timing_plan"], "Timing plan changed")
    require(plan["runner_sha256"] == digest(root / "scripts" / "benchmark_study.py") and
            plan["config_sha256"] == final["config_sha256"] and plan["selection_sha256"] == final["selection_sha256"],
            "Timing protocol, runner or selection changed")
    for plan_field, config_field in (("head_only_inner", "head_inner_calls"), ("e2e_repeats", "e2e_repeats"),
                                     ("head_repeats", "head_repeats")):
        require(plan[plan_field] == cfg[config_field], f"Timing plan changed: {plan_field}")
    output_digests = final["output_sha256"]
    required = {"dev_grid.csv", "dev_per_query.csv", "dev_scores.csv", "selection.json", "test_scores.csv",
                "quality_metadata.json", "per_query.csv", "token_lengths.csv", "rankings.tsv", "timing_plan.json",
                "timings.csv", "per_query_timing.csv", "supplementary_timings.csv", "supplementary_summary.csv",
                "summary.csv", "contrasts.csv"}
    require(required <= set(output_digests) and all(Path(n).name == n and n not in {".", ".."} for n in output_digests),
            "Incomplete or invalid release digest inventory")
    check_hashes(out, output_digests, output_digests.keys())
    timings, clock_checks = verify_clocks(out, cfg, qrels, plan)
    stats, draws = paired_contrasts(out, cfg, units, timings, qrels)
    queries = inspect_queries(qrels, scores, units, timings, draws, report["development_alpha"])
    return {
        "status": "passed", "model": final["model_id"], "revision": final["revision"],
        "scope": "Independent CPU audit from frozen candidate IDs and scores, qrels, four logits, benchmark clocks and manifests. A fresh model forward is outside this audit.",
        "uncertainty": "Paired query resampling with replacement; 95% percentile intervals; 1st-stage pools and the development-selected alpha are held fixed. Primary latency is an across-query quantile of within-query medians.",
        "bootstrap_samples": cfg["bootstrap_samples"], "bootstrap_seed": cfg["bootstrap_seed"],
        "release_metadata_sha256": digest(out / "metadata.json"),
        "verified_release_output_files": len(output_digests),
        "bm25_raw_scores_sha256": digest(data / "bm25_scores.tsv"),
        "quality_and_equivalence": report, "timing_checks": clock_checks,
        "independent_aggregates": stats, "per_query_analysis": queries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="Directory with frozen candidates and reference_qrels")
    parser.add_argument("--results", type=Path, default=ROOT / "results", help="Complete released run")
    parser.add_argument("--output", type=Path, default=None, help="Default: <results>/audit.json")
    args = parser.parse_args()
    report = verify_release(ROOT, args.data, args.results)
    target = args.output or args.results / "audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    temporary.replace(target)
    print(f"Audit passed. {target}")


if __name__ == "__main__":
    main()
