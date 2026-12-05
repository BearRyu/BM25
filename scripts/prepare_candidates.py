"""Rebuild the frozen Cranfield BM25 candidates using only Python's standard library."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import prepare_cranfield as cranfield


ROOT = Path(__file__).resolve().parents[1]
WORD = re.compile(r"[^\W_]+")
TOP_K = 20
K1 = 1.2
B = 0.75
CANDIDATE_SHA256 = "404faaacb470f9beb0f860a893cf3b2b48ee54e21f36bb5405492e3ba347f0e3"


def tokenize(text: str) -> list[str]:
    return WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def postings(documents: list[dict]) -> dict[str, list[tuple[str, float]]]:
    """Full BM25 with one count per occurrence in the document title and body."""
    counts, lengths = {}, {}
    for doc in documents:
        did = doc["_id"]
        tf = Counter(tokenize(doc["title"]))
        tf.update(tokenize(doc["text"]))
        counts[did] = tf
        lengths[did] = sum(tf.values())
    n = len(documents)
    mean_length = sum(lengths.values()) / n
    document_frequency = Counter(term for tf in counts.values() for term in tf)
    inverted = defaultdict(list)
    for did, tf in counts.items():
        norm = K1 * (1 - B + B * lengths[did] / mean_length)
        for term, frequency in tf.items():
            df = document_frequency[term]
            idf = math.log1p((n - df + .5) / (df + .5))
            impact = idf * (K1 + 1) * frequency / (frequency + norm)
            inverted[term].append((did, impact))
    return inverted


def rank(query: str, inverted: dict[str, list[tuple[str, float]]]) -> list[tuple[str, float]]:
    scores = defaultdict(float)
    for term, frequency in Counter(tokenize(query)).items():
        for did, impact in inverted.get(term, ()):
            scores[did] += frequency * impact
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:TOP_K]


def assess(path: Path, candidates: dict[str, list[str]], document_ids: set[str]) -> tuple[set[str], dict]:
    """Compute coverage after ranking. Relevance labels never enter the retriever."""
    judged = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["query-id", "corpus-id", "score"]:
            raise ValueError(f"Unexpected qrels header in {path.name}")
        for row in reader:
            qid, did, grade = row["query-id"], row["corpus-id"], int(row["score"])
            if qid not in candidates or did not in document_ids or did in judged[qid] or grade not in (0, 1):
                raise ValueError(f"Invalid Cranfield judgment for {qid}, {did}")
            judged[qid][did] = grade
    positives = {qid: {d for d, value in pairs.items() if value} for qid, pairs in judged.items()}
    if any(not relevant for relevant in positives.values()):
        raise ValueError(f"Original eligible split contains a query without a positive judgment: {path}")
    hit_counts = {qid: len(relevant.intersection(candidates[qid])) for qid, relevant in positives.items()}
    positive_count = sum(map(len, positives.values()))
    zero = sorted((q for q in hit_counts if hit_counts[q] == 0), key=int)
    return set(judged), {
        "queries": len(judged), "query_document_candidates": TOP_K * len(judged),
        "qrels": sum(map(len, judged.values())), "positive_qrels": positive_count,
        "positive_qrels_in_candidates": sum(hit_counts.values()),
        "micro_fraction_positives_in_candidates": sum(hit_counts.values()) / positive_count,
        "mean_query_recall_at_20": mean(hit_counts[q] / len(positives[q]) for q in positives),
        "queries_with_positive_candidate": len(judged) - len(zero),
        "queries_without_positive_candidate": len(zero), "ids_without_positive_candidate": zero,
    }


def download_normalized(target: Path) -> None:
    texts = (
        cranfield.download(cranfield.CORPUS_MIRROR),
        cranfield.download(cranfield.MIRROR_BASE + "cran.qry.xml"),
        cranfield.download(cranfield.MIRROR_BASE + "cranqrel.trec.txt"),
    )
    cranfield.build(*cranfield.parse_mirror(*texts), target, "educational-mirror, complete source files")


def prepare(source: Path, output: Path) -> dict:
    files = {name: (source / name).read_bytes() for name in cranfield.REFERENCE_SHA256}
    hashes = {name: sha256(data) for name, data in files.items()}
    if hashes != cranfield.REFERENCE_SHA256:
        raise ValueError("The four Cranfield inputs differ from the frozen study; check the source and split")
    documents = [json.loads(row) for row in files["corpus.jsonl"].splitlines()]
    queries = [json.loads(row) for row in files["queries.jsonl"].splitlines()]
    queries.sort(key=lambda q: int(q["_id"]))
    inverted = postings(documents)
    ranked = {q["_id"]: rank(q["text"], inverted) for q in queries}
    candidates = {qid: [did for did, _ in hits] for qid, hits in ranked.items()}
    if len(candidates) != 93 or any(len(row) != TOP_K or len(set(row)) != TOP_K for row in candidates.values()):
        raise ValueError("Expected 93 unique queries with exactly 20 distinct positive-score documents each")
    candidate_bytes = b"".join((json.dumps({"qid": q, "doc_ids": d}, separators=(",", ":")) + "\n").encode("utf-8")
                               for q, d in candidates.items())
    if sha256(candidate_bytes) != CANDIDATE_SHA256:
        raise ValueError("BM25 ranking/order differs from the reference engine")
    frozen = ROOT / "data" / "frozen_candidates.jsonl"
    if frozen.is_file() and frozen.read_bytes() != candidate_bytes:
        raise ValueError("Packaged candidate IDs differ from the independently rebuilt BM25 rankings")
    files["candidates.jsonl"] = candidate_bytes
    hashes["candidates.jsonl"] = CANDIDATE_SHA256
    doc_ids = {d["_id"] for d in documents}
    split_ids, coverage = {}, {}
    for split in ("dev", "test"):
        split_ids[split], coverage[split] = assess(source / f"qrels/{split}.tsv", candidates, doc_ids)
    if (len(split_ids["dev"]) != 31 or len(split_ids["test"]) != 62 or split_ids["dev"] & split_ids["test"]
            or split_ids["dev"] | split_ids["test"] != set(candidates)):
        raise ValueError("The held-out development/test query sets are inconsistent")
    manifest = {
        "dataset": "Cranfield-500-126-binary", "source_documents": len(documents),
        "eligible_queries": len(candidates), "initial_queries": 126,
        "retriever": "Full BM25 over title plus body; original corpus statistics and positive scores only",
        "bm25": {"k1": K1, "b": B, "top_k": TOP_K, "repeated_query_terms_counted": True,
                 "tokenizer": "NFKC, casefold, Unicode alphanumeric tokens; no stemming or stopword filter",
                 "tie_break": "ascending string document ID"},
        "candidate_rows": len(candidates), "candidates_per_query": TOP_K,
        "total_query_document_candidates": len(candidates) * TOP_K,
        "split_coverage": coverage, "sha256": hashes,
        "coverage_denominator": "All positive qrels in the 500-document study corpus; all 31 dev and 62 test queries retained.",
        "provenance": "See scripts/prepare_cranfield.py and data/README.md for source URLs, selection and hashes.",
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    score_rows = ["qid\trank\tdoc_id\tbm25_score\n"]
    for qid, hits in ranked.items():
        score_rows.extend(f"{qid}\t{position}\t{did}\t{score:.12f}\n" for position, (did, score) in enumerate(hits, 1))
    files["bm25_scores.tsv"] = "".join(score_rows).encode("utf-8")
    for name, data in files.items():
        dest = output / name
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError(f"Existing output differs: {dest}; choose a fresh --out")
    for name, data in files.items():
        dest = output / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Prepared Cranfield-500 folder containing the four pinned JSONL/TSV files")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "generated")
    args = parser.parse_args()
    try:
        source = args.source
        if source is None:
            source = next((p for p in (args.out, ROOT / "data" / "cranfield")
                           if all((p / f).is_file() for f in cranfield.REFERENCE_SHA256)), None)
        if source is not None:
            report = prepare(source, args.out)
        else:
            with tempfile.TemporaryDirectory(prefix="cranfield-bm25-") as temp:
                raw = Path(temp) / "cranfield"
                download_normalized(raw)
                report = prepare(raw, args.out)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Candidate preparation failed: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
