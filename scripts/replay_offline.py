"""Rebuild reranker rankings and quality metrics from released numerical observations.

The replay uses only Python's standard library. The snapshot contains IDs,
relevance labels and rounded-to-file-precision observations, never source texts
or model weights. A replay does not perform inference or measure latency.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import statistics
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "qwen-head-score-replay-v1"
LOGITS = ("logit_yes", "logit_no", "logit_Yes", "logit_No")
DEV_COLUMNS = ("A", "B", "C0", "C025", "C05", "C075", "C1", "U", *LOGITS)
TEST_COLUMNS = ("A", "B", "C", "U", *LOGITS)
ALPHAS = ((0.0, "C0"), (0.25, "C025"), (0.5, "C05"), (0.75, "C075"), (1.0, "C1"))
CONDITIONS = ("BM25", "A", "B", "C")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qid_key(value: str) -> tuple[int, int | str, str]:
    return (0, int(value), value) if value.isdigit() else (1, value, value)


def score_number(value) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite score {value!r}")
    return number


def f32(value: float) -> float:
    return struct.unpack("=f", struct.pack("=f", value))[0]


def graded_metrics(order: list[str], labels: dict[str, int], depth: int = 10) -> tuple[float, float]:
    """TREC linear gain; the ideal list includes all judged positives, also off-list ones."""
    positives = sorted((g for g in labels.values() if g > 0), reverse=True)
    if not positives:
        return 0.0, 0.0
    denom = sum(g / math.log2(i + 2) for i, g in enumerate(positives[:depth]))
    gains = [max(0, labels.get(doc, 0)) for doc in order[:depth]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    return dcg / denom, sum(g > 0 for g in gains) / len(positives)


def rank(records: list[list], column: int | None) -> list[list]:
    # The input order is the validated rank in the frozen lexical candidate list.
    # Python's stable sort preserves that order whenever floating-point scores tie.
    if column is None:
        return records.copy()
    return sorted(records, key=lambda row: -row[column])


def order_ids(records: list[list]) -> list[str]:
    return [row[0] for row in records]


def select_on_dev(snap: dict) -> tuple[float, list[dict]]:
    groups, labels = snap["scores"]["dev"], snap["qrels"]["dev"]
    rows = []
    for alpha, column in ALPHAS:
        offset = 1 + DEV_COLUMNS.index(column)
        scores = [graded_metrics(order_ids(rank(groups[qid], offset)), labels[qid])[0]
                  for qid in sorted(groups, key=qid_key)]
        rows.append({"alpha": alpha, "dev_ndcg_at_10": statistics.fmean(scores)})
    winner = max(rows, key=lambda row: (round(row["dev_ndcg_at_10"], 12), -row["alpha"]))
    return winner["alpha"], rows


def candidate_ids(path: Path) -> dict[str, list[str]]:
    result = {}
    with path.open(encoding="utf-8-sig") as src:
        for line in src:
            if not line.strip():
                continue
            rec = json.loads(line)
            qid, docs = str(rec["qid"]), [str(did) for did in rec["doc_ids"]]
            if qid in result or len(set(docs)) != len(docs) or not docs:
                raise ValueError(f"Inconsistent frozen candidate list for {qid}")
            result[qid] = docs
    return result


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    by_qid = {}
    with path.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src, delimiter="\t"):
            qid, did, grade = row["query-id"], row["corpus-id"], int(row["score"])
            if grade not in (0, 1):
                raise ValueError(f"This protocol uses binary qrels; invalid grade {grade} for {qid}/{did}")
            doc_labels = by_qid.setdefault(qid, {})
            if did in doc_labels:
                raise ValueError(f"{path.name} duplicates ({qid}, {did})")
            doc_labels[did] = grade
    return by_qid


def read_scores(path: Path, columns: tuple[str, ...], frozen: dict, valid_qids: set[str]) -> dict:
    by_qid = {}
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        required = {"qid", "docid", "candidate_rank", *columns}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing fields in {path.name}: {sorted(required-set(reader.fieldnames or ()))!r}")
        for row in reader:
            qid, did, position = row["qid"], row["docid"], int(row["candidate_rank"])
            if qid not in valid_qids:
                raise ValueError(f"Unexpected {path.name} query {qid}")
            positions = by_qid.setdefault(qid, {})
            if position in positions:
                raise ValueError(f"Repeated candidate position {position} for {qid}")
            positions[position] = [did, *(score_number(row[col]) for col in columns)]
    if set(by_qid) != valid_qids:
        raise ValueError(f"The scored queries in {path.name} do not match its relevance file")
    ordered = {}
    for qid in sorted(by_qid, key=qid_key):
        positions, expected = by_qid[qid], frozen[qid]
        if sorted(positions) != list(range(1, len(expected) + 1)):
            raise ValueError(f"Expected all candidate ranks for {qid}")
        ordered[qid] = [positions[i] for i in range(1, len(expected) + 1)]
        if order_ids(ordered[qid]) != expected:
            raise ValueError(f"Candidates changed for {qid}")
    return ordered


def validate(snap: dict) -> None:
    if snap.get("schema") != SCHEMA:
        raise ValueError("Unsupported or missing snapshot schema")
    labels, scores = snap.get("qrels", {}), snap.get("scores", {})
    if set(labels) != {"dev", "test"} or set(scores) != {"dev", "test"}:
        raise ValueError("A snapshot needs both data splits")
    if set(scores["dev"]).intersection(scores["test"]):
        raise ValueError("A query belongs to both data splits")
    for split, columns in (("dev", DEV_COLUMNS), ("test", TEST_COLUMNS)):
        if not scores[split] or set(labels[split]) != set(scores[split]):
            raise ValueError(f"Incomplete {split} judgments or scores")
        if list(snap["columns"][split]) != list(columns):
            raise ValueError(f"Unexpected {split} archival score schema")
        for qid, records in scores[split].items():
            if not records or len({row[0] for row in records}) != len(records):
                raise ValueError(f"Missing or repeated candidates for {split}/{qid}")
            if not all(isinstance(d, str) and type(g) is int and g in (0, 1)
                       for d, g in labels[split][qid].items()):
                raise ValueError(f"Invalid labels for {split}/{qid}")
            for row in records:
                if len(row) != len(columns) + 1 or not isinstance(row[0], str):
                    raise ValueError(f"Invalid {split} row for {qid}")
                for score in row[1:]:
                    if type(score) not in (float, int):
                        raise ValueError(f"Expected an archived numeric score for {split}/{qid}")
                    score_number(score)
    selected, _ = select_on_dev(snap)
    if float(snap.get("alpha", -1)) != selected:
        raise ValueError("Snapshot selection disagrees with its development observations")


def emit(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"{path} already holds a different result. Choose a fresh destination.")
    path.write_bytes(data)


def csv_bytes(header: tuple[str, ...], rows: list[dict]) -> bytes:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=header, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def archive(args) -> None:
    label_dir = args.data/"qrels" if args.data else (args.qrels_dir or ROOT/"data"/"reference_qrels")
    labels = {split: read_qrels(label_dir/f"{split}.tsv") for split in ("dev", "test")}
    frozen = candidate_ids(args.candidates)
    if set(frozen) != set(labels["dev"]).union(labels["test"]):
        raise ValueError("Frozen candidates and data split query IDs disagree")
    sources = {"candidates": args.candidates}
    scores = {}
    for split, cols in (("dev", DEV_COLUMNS), ("test", TEST_COLUMNS)):
        path = args.results/f"{split}_scores.csv"
        scores[split] = read_scores(path, cols, frozen, set(labels[split]))
        sources[f"{split}_scores"] = path
        sources[f"{split}_qrels"] = label_dir/f"{split}.tsv"
    snap = {"schema": SCHEMA, "columns": {"dev": DEV_COLUMNS, "test": TEST_COLUMNS},
            "qrels": labels, "scores": scores,
            "source_sha256": {key: file_hash(p) for key, p in sources.items()}}
    snap["alpha"], _ = select_on_dev(snap)
    if args.published_alpha is not None and args.published_alpha != snap["alpha"]:
        raise ValueError("Reported alpha differs from the independent development selection")
    validate(snap)
    raw = json.dumps(snap, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=0) as gz:
        gz.write(raw)
    emit(args.output, buf.getvalue())
    print(f"Archived {sum(len(split) for split in scores.values())} queries; selected alpha {snap['alpha']:g}.")


def replay(args) -> None:
    with gzip.open(args.archive, "rt", encoding="utf-8") as src:
        snap = json.load(src)
    validate(snap)
    alpha, selection = select_on_dev(snap)
    if args.output.resolve() == args.archive.resolve().parent:
        raise ValueError("Choose a separate output directory so the archived study is preserved")
    output_rows, per_query, summary, equivalence = [], [], [], {}
    n_queries = 0
    for split in (("dev", "test") if args.split == "all" else (args.split,)):
        groups = snap["scores"][split]
        qids = sorted((qid for qid in groups if args.qid is None or qid == args.qid), key=qid_key)
        if not qids:
            continue
        n_queries += len(qids)
        columns = DEV_COLUMNS if split == "dev" else TEST_COLUMNS
        c_name = dict(ALPHAS)[alpha] if split == "dev" else "C"
        lookup = {"BM25": None, "A": columns.index("A")+1,
                  "B": columns.index("B")+1, "C": columns.index(c_name)+1}
        diffs, score_identity, top1_identity, list_identity, inversions = [], 0, 0, 0, 0
        lower_logit_diffs, upper_logit_diffs, blend_diffs = [], [], []
        offset_for = {col: i for i, col in enumerate(columns, 1)}
        for qid in qids:
            original = groups[qid]
            lexical_rank = {row[0]: i for i,row in enumerate(original, 1)}
            qa = snap["qrels"][split][qid]
            ordered_ids = {}
            for cond, offset in lookup.items():
                ordered = rank(original, offset)
                ids = ordered_ids[cond] = order_ids(ordered)
                ndcg, recall = graded_metrics(ids, qa)
                per_query.append({"split": split, "qid": qid, "condition": cond,
                                  "ndcg_at_10": ndcg, "recall_at_10": recall})
                for pos, row in enumerate(ordered, 1):
                    did = row[0]
                    output_rows.append({"split":split,"qid":qid,"condition":cond,"rank":pos,
                                        "docid":did,"candidate_rank":lexical_rank[did],
                                        "score":"" if offset is None else row[offset],
                                        "grade":qa.get(did,0)})
            da, db = ordered_ids["A"], ordered_ids["B"]
            top1_identity += (da[0] == db[0])
            list_identity += (da == db)
            brank = {did: i for i,did in enumerate(db)}
            pos_b = [brank[did] for did in da]
            inversions += sum(b > d for i,b in enumerate(pos_b) for d in pos_b[i+1:])
            for row in original:
                ab_error = abs(row[lookup["A"]] - row[lookup["B"]])
                diffs.append(ab_error)
                score_identity += (ab_error == 0)
                low_margin = f32(row[offset_for["logit_yes"]] - row[offset_for["logit_no"]])
                high_margin = f32(row[offset_for["logit_Yes"]] - row[offset_for["logit_No"]])
                lower_logit_diffs.append(abs(low_margin - row[lookup["A"]]))
                upper_logit_diffs.append(abs(high_margin - row[offset_for["U"]]))
                prediction = (1-alpha)*row[lookup["B"]] + alpha*row[offset_for["U"]]
                blend_diffs.append(abs(prediction - row[lookup["C"]]))
        for cond in CONDITIONS:
            records = [r for r in per_query if r["split"]==split and r["condition"]==cond]
            summary.append({"split":split,"condition":cond,"n_queries":len(records),
                            "ndcg_at_10":statistics.fmean(r["ndcg_at_10"] for r in records),
                            "recall_at_10":statistics.fmean(r["recall_at_10"] for r in records)})
        equivalence[split] = {
            "n_queries":len(qids),"n_pairs":len(diffs),"pairs_numerically_equal":score_identity,
            "max_abs_A_minus_B":max(diffs),"mean_abs_A_minus_B":statistics.fmean(diffs),
            "same_top1_queries":top1_identity,"same_full_order_queries":list_identity,
            "AB_inverted_document_pairs":inversions,
            "max_abs_A_minus_f32_lowercase_full_logit_difference":max(lower_logit_diffs),
            "max_abs_U_minus_f32_uppercase_full_logit_difference":max(upper_logit_diffs),
            "max_abs_C_minus_linear_blend_of_logged_B_U":max(blend_diffs),
        }
    if n_queries == 0:
        raise ValueError(f"No selected query matches {args.qid!r} in {args.split}")
    outputs = {
        "rankings.csv":csv_bytes(("split","qid","condition","rank","docid","candidate_rank","score","grade"),output_rows),
        "per_query.csv":csv_bytes(("split","qid","condition","ndcg_at_10","recall_at_10"),per_query),
        "summary.csv":csv_bytes(("split","condition","n_queries","ndcg_at_10","recall_at_10"),summary),
        "dev_selection.csv":csv_bytes(("alpha","dev_ndcg_at_10"),selection),
        "score_comparison.json":(json.dumps({"alpha_selected_on_all_dev_queries":alpha,
            "snapshot_sha256":file_hash(args.archive),"splits":equivalence},
            indent=2,ensure_ascii=True)+"\n").encode("ascii"),
    }
    for name, data in outputs.items():
        dest = args.output/name
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError(f"{dest} already holds a different result. Choose a fresh destination.")
    for name, data in outputs.items():
        emit(args.output/name, data)
    print(f"Replayed {n_queries} queries to {args.output}. Frozen alpha {alpha:g}.")
    for row in summary:
        print(f"{row['split']:4} {row['condition']:4}  nDCG@10={row['ndcg_at_10']:.6f}  Recall@10={row['recall_at_10']:.6f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command",required=True)
    p = subs.add_parser("pack",help="Build the text-free snapshot from measured scores and official labels.")
    p.add_argument("--results",type=Path,default=ROOT/"results")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--data",type=Path,help="Use labels in this BEIR directory's qrels subfolder.")
    source.add_argument("--qrels-dir",type=Path,help="Directory containing dev.tsv and test.tsv; defaults to data/reference_qrels.")
    p.add_argument("--candidates",type=Path,default=ROOT/"data"/"frozen_candidates.jsonl")
    p.add_argument("--output",type=Path,default=ROOT/"results"/"offline_inputs.json.gz")
    p.add_argument("--published-alpha",type=float,help="Require equality with the model runner's selected alpha.")
    p.set_defaults(handler=archive)
    p = subs.add_parser("replay",help="Export rankings, quality, and A/B score differences without inference.")
    p.add_argument("--archive",type=Path,default=ROOT/"results"/"offline_inputs.json.gz")
    p.add_argument("--output",type=Path,default=ROOT/"replayed")
    p.add_argument("--split",choices=("all","dev","test"),default="all")
    p.add_argument("--qid",help="Export one query while retaining selection on the entire development set.")
    p.set_defaults(handler=replay)
    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError,ValueError,KeyError) as exc:
        parser.exit(2,f"Replay error: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
