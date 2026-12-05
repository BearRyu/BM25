"""Prepare the predeclared Cranfield subcollection for the local retrieval experiment.

The results use source documents 1..500 and the first 126 questions in file order.
The published .I question identifiers are NOT the qrel's sequential question numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

DOCS = 500
TOPICS = 126
SPLIT_SEED = "cranfield-first500-first126-v1"
ROOT = Path(__file__).resolve().parents[1]
GLASGOW = "https://ir.dcs.gla.ac.uk/resources/test_collections/cran/cran.tar.gz"
MIRROR_BASE = "https://raw.githubusercontent.com/oussbenk/cranfield-trec-dataset/main/"
CORPUS_MIRROR = (
    "https://gist.githubusercontent.com/rightisleft/6ca315741c6bf826e24e1d85817d9c49/"
    "raw/03923e5aac6dfede46eabe721cec61b72d125802/cranfield-data.json"
)
REFERENCE_SHA256 = {
    "corpus.jsonl": "997aa3f6fdb1180cbb14652123d529c65844689c5c59baba2b1315aa576cd38e",
    "queries.jsonl": "c5bcd1ca91833bb37c9c8dbb5c67318e13480c3ea87c89150178898f09f90a7c",
    "qrels/dev.tsv": "c08b659e82344775490f653fedbbe9d703d79948455c2603a45df965f2ae8317",
    "qrels/test.tsv": "d6807c582e81cdb3376c9dbb35c0661f5e1142564ca4f33039de37faf454309a",
}


def clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonlines(records: list[dict]) -> bytes:
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records).encode("utf-8")


def read_cache(folder: Path) -> tuple[list[dict], list[dict], list[tuple[int, int, int]]]:
    def load(name: str) -> list[dict]:
        return [json.loads(line) for line in (folder/name).read_text(encoding="utf-8-sig").splitlines()]
    docs = load("mirror-documents.jsonl")
    queries = load("mirror-queries.jsonl")
    pairs = [tuple(map(int, row.split())) for row in
             (folder/"mirror-qrels.tsv").read_text(encoding="utf-8-sig").splitlines()]
    return docs, queries, pairs


def parse_mirror(doc_text: str, query_text: str, qrel_text: str):
    # The Gist uses Solr's repeating "add" field. A plain json.loads into a dictionary
    # would silently retain only the last document.
    documents = json.loads(doc_text, object_pairs_hook=lambda items: items)
    docs = []
    for operation, payload in documents:
        if operation == "add":
            doc = dict(dict(payload)["doc"])
            if int(doc["id"]) <= DOCS:
                docs.append({"_id": str(doc["id"]), "title": doc["title"], "text": doc["body"]})
    pattern = r"<top>\s*<num>\s*(\d+)\s*</num>\s*<title>(.*?)</title>\s*</top>"
    rows = re.findall(pattern, query_text, flags=re.I | re.S)
    queries = [{"ordinal": i, "published_id": pub_id, "text": clean(text)}
               for i, (pub_id, text) in enumerate(rows, 1) if i <= TOPICS]
    pairs = []
    for row in qrel_text.splitlines():
        if row.strip():
            qid, iteration, docid, grade = row.split()
            if int(qid) <= TOPICS:
                pairs.append((int(qid), int(docid), int(grade)))
    return docs, queries, pairs


def smart(text: str) -> list[dict[str, str]]:
    records = []
    record: dict[str, list[str]] = {}
    field = ""
    for line in text.splitlines():
        header = re.match(r"^\.([A-Z])(?:\s+(.*))?$", line.strip())
        if header:
            field, inline = header.groups()
            if field == "I" and record:
                records.append({k: clean(" ".join(v)) for k, v in record.items()})
                record = {}
            record.setdefault(field, [])
            if inline:
                record[field].append(inline)
        elif field:
            record[field].append(line)
    if record:
        records.append({k: clean(" ".join(v)) for k, v in record.items()})
    return records


def from_glasgow(archive: Path):
    with tarfile.open(archive, "r:*") as tar:
        parts = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
        def read(name: str) -> str:
            handle = tar.extractfile(parts[name])
            if handle is None:
                raise ValueError(f"Missing member {name}")
            return handle.read().decode("latin-1")
        doc_rows = smart(read("cran.all.1400"))
        query_rows = smart(read("cran.qry"))
        rel = read("cranqrel").splitlines()
    docs = [{"_id": str(int(row["I"])), "title": row.get("T", ""), "text": row.get("W", "")}
            for row in doc_rows if int(row["I"]) <= DOCS]
    queries = [{"ordinal": pos, "published_id": row["I"], "text": row["W"]}
               for pos, row in enumerate(query_rows, 1) if pos <= TOPICS]
    pairs = [tuple(map(int, line.split())) for line in rel if line.strip()]
    return docs, queries, [row for row in pairs if row[0] <= TOPICS]


def download(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "cranfield-retrieval-reproduction/1.0"})
    with urllib.request.urlopen(request, timeout=90) as result:
        return result.read().decode("utf-8-sig")


def build(docs, queries, pairs, output: Path, source: str, allow_source_variant: bool = False):
    output.mkdir(parents=True, exist_ok=True)
    (output/"qrels").mkdir(exist_ok=True)
    ids = [int(d["_id"]) for d in docs]
    if sorted(ids) != list(range(1, DOCS+1)):
        raise ValueError("Expected every document ID from 1 to 500 exactly once")
    if [q["ordinal"] for q in queries] != list(range(1, TOPICS+1)):
        raise ValueError("Expected 126 original queries in file order")
    if set(q for q, _, _ in pairs) != set(range(1, TOPICS+1)):
        raise ValueError("Incomplete qrel topic range")
    cleaned, empty, deheaded = [], [], 0
    for d in sorted(docs, key=lambda item: int(item["_id"])):
        title, body = clean(d["title"]), clean(d["text"])
        if title and body.startswith(title):
            body = body[len(title):].lstrip()
            deheaded += 1
        if not title and not body:
            empty.append(d["_id"])
        cleaned.append({"_id": d["_id"], "title": title, "text": body})
    qrels: dict[tuple[int, int], int] = {}
    for qid, docid, grade in pairs:
        if not (1 <= docid <= DOCS):
            continue
        if (qid, docid) in qrels:
            raise ValueError(f"Duplicate judgment {qid}, {docid}")
        # This study uses the documented binary release. The canonical archive's
        # positive grades 1..4 and one retained grade 3 in the mirror all map to 1.
        qrels[qid,docid] = int(grade > 0)
    counts = Counter(qid for (qid, _), grade in qrels.items() if grade)
    if not counts:
        raise ValueError("No positive judgments in the corpus")
    eligible = sorted(counts, key=lambda qid: hashlib.sha256(f"{SPLIT_SEED}:{qid}".encode()).digest())
    ndev = len(eligible)//3
    splits = {"dev": sorted(eligible[:ndev]), "test": sorted(eligible[ndev:])}
    eligible_set = set(eligible)
    selected_queries = [{"_id": str(q["ordinal"]), "text": clean(q["text"])}
                        for q in queries if q["ordinal"] in eligible_set]
    payloads = {"corpus.jsonl": jsonlines(cleaned), "queries.jsonl": jsonlines(selected_queries)}
    for split, members in splits.items():
        members = set(members)
        rows = ["query-id\tcorpus-id\tscore\n"] + [
            f"{qid}\t{did}\t{score}\n" for (qid, did), score in sorted(qrels.items()) if qid in members]
        payloads[f"qrels/{split}.tsv"] = "".join(rows).encode("utf-8")
    actual_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()}
    mismatches = {name: digest for name, digest in actual_hashes.items()
                  if digest != REFERENCE_SHA256[name]}
    if mismatches and not allow_source_variant:
        raise ValueError(
            "Inputs differ from the recorded experiment after normalization: " + str(mismatches)
            + ". Use the named study mirror for an exact reproduction, or use a separate "
              "output directory with --allow-source-variant for a new run."
        )
    for name, data in payloads.items():
        path = output/name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"{path} already exists with different contents. Select a fresh directory.")
    for name, data in payloads.items():
        (output/name).write_bytes(data)
    manifest = {
        "dataset": "Cranfield-500-126-binary", "source_mode": source,
        "source_pages": [
            "https://ir.dcs.gla.ac.uk/resources/test_collections/cran/",
            "https://gist.github.com/rightisleft/6ca315741c6bf826e24e1d85817d9c49",
            "https://github.com/oussbenk/cranfield-trec-dataset",
            "https://ir-datasets.com/cranfield.html",
            "https://www.pragmalingu.de/docs/guides/data-comparison/"
        ],
        "canonical_total_documents": 1400, "canonical_total_queries": 225,
        "candidate_document_range": [1, DOCS], "candidate_query_ordinal_range": [1,TOPICS],
        "qrel_mapping": "ordinal query position; any grade >0 => 1; otherwise 0",
        "split_method": "Sort eligible numeric qids by SHA256(UTF8(seed + ':' + unpadded decimal qid)); initial floor(n/3) dev, others test.",
        "split_seed": SPLIT_SEED, "n_docs": len(docs), "n_queries": len(eligible),
        "n_qrels_before_document_filter": len(pairs), "n_judgments_in_pool": len(qrels),
        "n_positive_judgments_in_pool": sum(qrels.values()), "empty_documents": empty,
        "duplicate_title_prefixes_removed": deheaded,
        "excluded_no_positive_in_pool": sorted(set(range(1,TOPICS+1))-eligible_set),
        "query_counts": {name:len(vals) for name,vals in splits.items()}, "split_qids": splits,
        "sha256": actual_hashes, "matches_study_inputs": not mismatches,
    }
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--glasgow-archive", type=Path, help="Path to official cran.tar.gz")
    group.add_argument("--mirror-dir", type=Path, help="Directory with cranfield-data.json, cran.qry.xml and cranqrel.trec.txt")
    group.add_argument("--cached-extract", type=Path, help="Locally verified published mirror extracts")
    parser.add_argument("--out", type=Path, default=ROOT/"data"/"cranfield")
    parser.add_argument("--allow-source-variant", action="store_true",
                        help="Permit different normalized source hashes for a new experiment.")
    args = parser.parse_args()
    if args.cached_extract:
        records = read_cache(args.cached_extract)
        source = "educational-mirror, inspected public file text"
    elif args.glasgow_archive:
        records = from_glasgow(args.glasgow_archive)
        source = "Glasgow original archive, sha256=" + sha256(args.glasgow_archive)
    else:
        if args.mirror_dir:
            def get(name):
                return (args.mirror_dir/name).read_text(encoding="utf-8-sig")
        else:
            def get(name):
                return download(CORPUS_MIRROR if name=="cranfield-data.json" else MIRROR_BASE+name)
        records = parse_mirror(get("cranfield-data.json"),get("cran.qry.xml"),get("cranqrel.trec.txt"))
        source = "educational-mirror, complete source files"
    manifest = build(*records, args.out, source, args.allow_source_variant)
    print(json.dumps({k: manifest[k] for k in ("dataset","n_docs","n_queries","query_counts","sha256")}, indent=2))


if __name__ == "__main__":
    main()
