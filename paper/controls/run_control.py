"""Fresh-session comparison of full, two-row and difference-vector heads on Qwen."""
import argparse
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_study as benchmark
import study_io as io
from qwen_runtime import Scorer


class ControlScorer(Scorer):
    def __init__(self, model_path, max_tokens):
        super().__init__(model_path, max_tokens)
        self.full = self.model.get_output_embeddings()
        self.yes, self.no = self.ids["yes"], self.ids["no"]
        self.two_rows = self.full.weight.detach()[[self.yes, self.no]].contiguous()

    def head(self, h, kind, alpha=0.):
        if kind == "A":
            logits = self.full(h)
            return logits[:, self.yes] - logits[:, self.no]
        if kind == "D":
            logits = F.linear(h, self.two_rows)
            return logits[:, 0] - logits[:, 1]
        if kind == "B":
            return torch.mv(h, self.lower)
        raise ValueError(f"Unknown control condition {kind}")


def get_hidden(scorer, records, qids, cache, required_hash):
    docs, queries, candidates = records
    if cache:
        if io.digest(cache) != required_hash:
            raise ValueError("Hidden cache checksum does not match the frozen study")
        with np.load(cache, allow_pickle=False) as file:
            if set(file.files) != {"q" + q for q in qids}:
                raise ValueError("Hidden cache does not cover this split")
            return {q: torch.from_numpy(file["q" + q]).to("cuda") for q in qids}
    hidden = {}
    for q in qids:
        batch = scorer.batch(queries[q], [docs[d] for d in candidates[q]])[0]
        hidden[q] = scorer.hidden(batch)
    return hidden


def evaluate(scorer, candidates, hidden, results, out, stages):
    saved = io.read_csv(results / "test_scores.csv")
    reference = {(row["qid"], row["docid"]): row for row in saved}
    doc_rows, expected = [], {}
    stats = {k: {"full_ranking_equal_frozen_A": 0, "max_abs_score_delta_frozen_A": 0.0}
             for k in stages}
    pair_stats = {f"{k}-{ref}": {"max_abs_score_delta": 0.0, "full_ranking_equal": 0}
                  for ref, k in itertools.combinations(stages, 2)}
    for q, h in hidden.items():
        ids = candidates[q]
        if h.shape != (len(ids), scorer.model.config.hidden_size) or h.dtype != torch.float32:
            raise ValueError(f"Wrong hidden activation shape or type for query {q}")
        frozen = np.array([float(reference[q, d]["A"]) for d in ids])
        if any(int(reference[q, d]["candidate_rank"]) != i for i, d in enumerate(ids, 1)):
            raise ValueError(f"The frozen candidate order changed for {q}")
        frozen_order = tuple(ids[j] for j in io.ranks(ids, frozen))
        scores = {k: scorer.head(h, k).double().cpu().numpy() for k in stages}
        for k in stages:
            if not np.isfinite(scores[k]).all():
                raise ValueError(f"Nonfinite score for {q}/{k}")
            expected[q, k] = tuple(ids[j] for j in io.ranks(ids, scores[k]))
            stats[k]["full_ranking_equal_frozen_A"] += int(expected[q, k] == frozen_order)
            stats[k]["max_abs_score_delta_frozen_A"] = max(
                stats[k]["max_abs_score_delta_frozen_A"], float(np.max(np.abs(scores[k] - frozen))))
        for ref, k in itertools.combinations(stages, 2):
            pair = pair_stats[f"{k}-{ref}"]
            pair["full_ranking_equal"] += int(expected[q, k] == expected[q, ref])
            pair["max_abs_score_delta"] = max(
                pair["max_abs_score_delta"], float(np.max(np.abs(scores[k] - scores[ref]))))
        for i, d in enumerate(ids):
            doc_rows.append(dict(qid=q, docid=d, candidate_rank=i+1, frozen_A=float(frozen[i]),
                                 **{k: float(scores[k][i]) for k in stages}))
    if len(reference) != len(doc_rows):
        raise ValueError("Frozen and current test pair counts differ")
    io.write_csv(out / "scores.csv", doc_rows)
    return expected, dict(n_queries=len(hidden), n_pairs=len(doc_rows), by_condition=stats,
                          pairwise=pair_stats)


def summarize(rows, cfg):
    groups = benchmark.groups(rows, ("scope", "condition", "qid"), "per_call_ms")
    units = [{"scope": s, "condition": k, "qid": q, "median_ms": float(np.median(x)),
              "n_repeats": len(x)} for (s, k, q), x in sorted(groups.items())]
    levels, diffs = [], []
    for scope in ("head", "e2e"):
        qids = sorted({q for s, k, q in groups if s == scope})
        if not qids:
            continue
        arrays = {k: np.array([np.median(groups[scope, k, q]) for q in qids])
                  for k in cfg["stages"]}
        draws = np.random.default_rng(cfg["bootstrap_seed"]).integers(
            0, len(qids), size=(cfg["bootstrap_samples"], len(qids)))
        for k, x in arrays.items():
            levels.append(dict(scope=scope, condition=k, n_queries=len(qids),
                               p50_ms=float(np.median(x)), p95_ms=float(np.percentile(x, 95))))
        for ref, k in itertools.combinations(cfg["stages"], 2):
            a, b = arrays[k], arrays[ref]
            row = dict(scope=scope, condition=k, reference=ref, n_queries=len(qids),
                       faster=int(sum(a < b)), tied=int(sum(a == b)), slower=int(sum(a > b)),
                       median_query_delta_ms=float(np.median(a-b)))
            for pct in (50, 95):
                point = np.percentile(a, pct) - np.percentile(b, pct)
                resamples = np.percentile(a[draws], pct, axis=1) - np.percentile(b[draws], pct, axis=1)
                ci = np.percentile(resamples, (2.5, 97.5))
                row[f"delta_p{pct}_ms"] = float(point)
                row[f"delta_p{pct}_ci95_ms"] = ci.tolist()
            diffs.append(row)
    return units, levels, diffs


@torch.inference_mode()
def run(data, cache, out, model_path):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a fresh output directory; the frozen measurements are immutable")
    out.mkdir(parents=True, exist_ok=True)
    cfg = io.read(HERE / "protocol.json")
    base = io.read(io.CONFIG)
    frozen = io.read(io.OUT / "quality_metadata.json")
    original_plan = io.read(io.OUT / "timing_plan.json")
    stages = cfg["stages"]
    checks = {io.CONFIG: frozen["config_sha256"], io.OUT / "selection.json": frozen["selection_sha256"],
              io.OUT / "test_scores.csv": frozen["test_output_sha256"]["test_scores.csv"],
              **{io.ROOT / "scripts" / n: h for n, h in frozen["source_hashes"].items()},
              **{data / n: h for n, h in frozen["input_digests"].items()}}
    for pathname, sha in checks.items():
        if io.digest(pathname) != sha:
            raise ValueError(f"Frozen input changed: {pathname.name}")
    records = io.data_records(data)
    docs, queries, candidates = records
    qids = sorted(io.qrels(data / "qrels" / "test.tsv"))
    primary = io.selected_timing_ids(qids, base)
    if primary != original_plan["primary_e2e_qids"] or qids != original_plan["head_qids"]:
        raise ValueError("The fixed timing populations changed")
    plan = dict(started_utc=io.utc(), protocol=cfg, primary_e2e_qids=primary, head_qids=qids,
                code_sha256=io.digest(__file__), protocol_sha256=io.digest(HERE / "protocol.json"),
                original_plan_sha256=io.digest(io.OUT / "timing_plan.json"),
                original_metadata_sha256=io.digest(io.OUT / "quality_metadata.json"),
                benchmark_helper_sha256=io.digest(io.ROOT / "scripts" / "benchmark_study.py"),
                data_sha256=frozen["input_digests"], source="original SHA-256 verified hidden cache" if cache
                else "fresh activations regenerated from pinned data and model",
                input_hidden_sha256=io.digest(cache) if cache else None)
    io.write_json(out / "plan.json", plan)
    scorer = ControlScorer(str(io.model_path(model_path, base)), base["max_tokens"])
    hidden = get_hidden(scorer, records, qids, cache, frozen["hidden_cache_sha256"])
    batches = {q: scorer.batch(queries[q], [docs[d] for d in candidates[q]])[0] for q in primary}
    expected, equality = evaluate(scorer, candidates, hidden, io.OUT, out, stages)
    print("Equality", equality, flush=True)
    warm = io.read(io.OUT / "selection.json")["dev_query_ids"][:cfg["warmup_queries"]]
    for q in warm:
        batch = scorer.batch(queries[q], [docs[d] for d in candidates[q]])[0]
        for k in stages:
            h = scorer.hidden(batch)
            scorer.ranked(h, candidates[q], k, 0.)
            for _ in range(cfg["warmup_head_calls_per_warmup_query_per_arm"]):
                scorer.head(h, k)
    torch.cuda.synchronize()
    remap = dict(zip(io.STAGES, stages))
    def job_order(ids, repeats, seed):
        for rep, q, slot, pos in benchmark.orders(ids, repeats, seed):
            yield rep, q, remap[slot], pos
    # The shared clock synchronizes outside each block. For a head-only call it
    # accepts an unused batch argument, so leave that dictionary empty per query.
    head = benchmark.time_jobs(job_order(qids, cfg["head_repeats"], cfg["timing_seed"]+1),
                               "head", scorer, dict.fromkeys(qids), hidden, candidates, 0.,
                               cfg["head_inner_calls"], expected, out / "head_timings.csv")
    _, head_levels, head_diffs = summarize(head, cfg)
    print("Head estimates", head_levels, head_diffs, flush=True)
    e2e = benchmark.time_jobs(job_order(primary, cfg["e2e_repeats"], cfg["timing_seed"]),
                              "e2e", scorer, batches, hidden, candidates, 0., 1, expected,
                              out / "e2e_timings.csv")
    units, levels, diffs = summarize(head + e2e, cfg)
    io.write_csv(out / "per_query.csv", units)
    try:
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                    "--format=csv,noheader"], text=True, timeout=10).splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        driver = None
    summary = dict(completed_utc=io.utc(), plan_sha256=io.digest(out / "plan.json"),
                   model_id=base["model_id"], revision=base["revision"],
                   python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__,
                   transformers=transformers.__version__, cuda_version=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(), driver=driver, dtype=str(scorer.two_rows.dtype),
                   tf32=bool(torch.backends.cuda.matmul.allow_tf32), label_token_ids=scorer.ids,
                   warmup_dev_qids=warm, quality=equality,
                   raw_counts={"head": len(head), "e2e": len(e2e)},
                   all_timed_e2e_orders_equal_to_current_control_ranking=True,
                   timings=levels, contrasts=diffs,
                   file_sha256={f.name: io.digest(f) for f in sorted(out.glob("*.csv"))})
    io.write_json(out / "summary.json", summary)
    print("Completed", levels, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=io.DATA)
    parser.add_argument("--hidden", type=Path, help="Optional original heldout_hidden.npz with verified SHA-256")
    parser.add_argument("--out", type=Path, default=io.ROOT / "runs" / "two_row_control")
    parser.add_argument("--model-path", type=Path, help="Local snapshot for the pinned Qwen revision")
    args = parser.parse_args()
    run(args.data, args.hidden, args.out, args.model_path)
