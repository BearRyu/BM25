"""Measure end-to-end reranking separately from the output projection."""
import csv
import itertools
import os
import random
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import study_io as io
from qwen_runtime import Scorer


def orders(ids, repeats, seed):
    """One of all six treatment orders per repetition and query in each block."""
    if repeats%6: raise ValueError("Use all 3! orders")
    rng=random.Random(seed)
    ids=sorted(ids)
    for block in range(repeats//6):
        schedules={}
        for q in ids:
            schedule=list(itertools.permutations(io.STAGES))
            rng.shuffle(schedule)
            schedules[q]=schedule
        for rep in range(6):
            queries=ids.copy()
            rng.shuffle(queries)
            for q in queries:
                for pos,k in enumerate(schedules[q][rep],1):
                    yield 6*block+rep+1,q,k,pos


def extra_order(ids,seed):
    rng=random.Random(seed)
    ids=sorted(ids)
    rng.shuffle(ids)
    perms=list(itertools.permutations(io.STAGES))
    rng.shuffle(perms)
    for index,q in enumerate(ids):
        for pos,k in enumerate(perms[index%6],1):
            yield 1,q,k,pos


def ranks_from_scores(rows):
    result={}
    by_q={}
    for r in rows: by_q.setdefault(r["qid"],[]).append(r)
    for q,records in by_q.items():
        records.sort(key=lambda r:int(r["candidate_rank"]))
        ids=[r["docid"] for r in records]
        for k in io.STAGES:
            result[q,k]=tuple(ids[j] for j in io.ranks(ids,[float(r[k]) for r in records]))
    return result


def clock(scorer, kind, batch, hidden, docids, alpha, scope, inner):
    torch.cuda.synchronize()
    start=perf_counter_ns()
    if scope=="head":
        for _ in range(inner):
            output=scorer.head(hidden,kind,alpha)
    else:
        h=scorer.hidden(batch)
        output=scorer.ranked(h,docids,kind,alpha)
    torch.cuda.synchronize()
    elapsed=perf_counter_ns()-start
    return elapsed,output


TIME_FIELDS=("scope","condition","qid","repeat","position","sequence","inner_calls","elapsed_ns","per_call_ms")


def time_jobs(schedule,scope,scorer,batches,hiddens,candidates,alpha,inner,expected,checkpoint):
    records=[]
    last=None
    with checkpoint.open("w",newline="",encoding="utf-8") as log:
        writer=csv.DictWriter(log,fieldnames=TIME_FIELDS,lineterminator="\n")
        writer.writeheader()
        for seq,(rep,q,k,pos) in enumerate(schedule,1):
            if rep!=last:
                log.flush()
                print(f"{scope} timed round {rep} started",flush=True)
                last=rep
            ns,output=clock(scorer,k,batches[q],hiddens[q],candidates[q],alpha,scope,inner)
            if scope!="head" and output!=expected[q,k]:
                raise ValueError(f"Timed ranking changed for {scope}/{q}/{k}")
            row=dict(scope=scope,condition=k,qid=q,repeat=rep,position=pos,sequence=seq,
                     inner_calls=inner,elapsed_ns=ns,per_call_ms=ns/(inner*1e6))
            records.append(row)
            writer.writerow(row)
        log.flush()
    return records


def groups(rows,keys,field):
    out={}
    for r in rows:
        key=tuple(r[k] for k in keys)
        out.setdefault(key,[]).append(float(r[field]))
    return out


def produce_summary(out,qualities,runs,extra,cfg):
    by=groups(runs,("scope","condition","qid"),"per_call_ms")
    per=[dict(scope=s,condition=k,qid=q,latency_median_ms=float(np.median(vals)),repeats=len(vals))
         for (s,k,q),vals in by.items()]
    io.write_csv(out/"per_query_timing.csv",per)
    units={}
    for k in ("BM25",*io.STAGES):
        rs=sorted((r for r in qualities if r["condition"]==k),key=lambda r:r["qid"])
        ids=tuple(r["qid"] for r in rs)
        for m in ("ndcg_at_10","recall_at_10"):
            units[k,m]=(ids,np.array([float(r[m]) for r in rs]),"mean")
    for k in io.STAGES:
        for scope in ("head","e2e"):
            records=sorted((r for r in per if r["scope"]==scope and r["condition"]==k),key=lambda r:r["qid"])
            ids=tuple(r["qid"] for r in records)
            values=np.array([r["latency_median_ms"] for r in records])
            for p in (50,95):units[k,f"{scope}_p{p}_ms"]=(ids,values,p)

    def reduce(x,how,axis):
        return np.mean(x,axis=axis) if how=="mean" else np.percentile(x,how,axis=axis)

    metrics=("ndcg_at_10","recall_at_10","e2e_p50_ms","e2e_p95_ms","head_p50_ms","head_p95_ms")
    summary=[]
    for k in ("BM25",*io.STAGES):
        row=dict(condition=k,n_queries=len(units[k,"ndcg_at_10"][0]),n_timed=0 if k=="BM25" else cfg["e2e_sample"],
                 n_timed_e2e=0 if k=="BM25" else cfg["e2e_sample"],n_timed_head=0 if k=="BM25" else len(units[k,"head_p50_ms"][0]))
        for m in metrics:
            if (k,m) not in units:
                row[m]=""
                continue
            _,v,mode=units[k,m]
            row[m]=float(reduce(v,mode,None))
        summary.append(row)
    io.write_csv(out/"summary.csv",summary)

    contrasts=[]
    for ref,k in itertools.combinations(("BM25",*io.STAGES),2):
        for m in metrics:
            if (ref,m) not in units: continue
            ids,a,mode=units[k,m]
            other,b,_=units[ref,m]
            if ids!=other:raise ValueError("Unpaired bootstrap query IDs")
            draws=np.random.default_rng(cfg["bootstrap_seed"]).integers(0,len(ids),size=(cfg["bootstrap_samples"],len(ids)))
            point=float(reduce(a,mode,None)-reduce(b,mode,None))
            lo,hi=np.percentile(reduce(a[draws],mode,1)-reduce(b[draws],mode,1),(2.5,97.5))
            contrasts.append(dict(condition=k,reference=ref,metric=m,n_queries=len(ids),
                                  estimate=point,ci_low=float(lo),ci_high=float(hi)))
    io.write_csv(out/"contrasts.csv",contrasts)
    sup=[]
    for k in io.STAGES:
        vals=[r["per_call_ms"] for r in extra if r["condition"]==k]
        p50,p95=np.percentile(vals,(50,95))
        sup.append(dict(condition=k,n_queries=len(vals),repeated_queries=0,single_shot_p50_ms=float(p50),single_shot_p95_ms=float(p95)))
    io.write_csv(out/"supplementary_summary.csv",sup)
    return summary


@torch.inference_mode()
def benchmark(data,out,work,override):
    if (out/"metadata.json").exists():
        raise ValueError("A complete benchmark already exists; use a distinct output directory for another run")
    cfg=io.read(io.CONFIG)
    lock=io.read(out/"selection.json")
    pre=io.read(out/"quality_metadata.json")
    if io.digest(io.CONFIG)!=pre["config_sha256"] or io.digest(out/"selection.json")!=pre["selection_sha256"]:
        raise ValueError("Quality lock or protocol changed")
    for name,sha in pre["test_output_sha256"].items():
        if io.digest(out/name)!=sha:raise ValueError(f"Frozen quality output changed: {name}")
    for name,sha in pre["input_digests"].items():
        if io.digest(data/name)!=sha:raise ValueError(f"Data changed: {name}")
    if io.digest(work/"heldout_hidden.npz")!=pre["hidden_cache_sha256"]:
        raise ValueError("Hidden cache differs from quality scoring; rebuild a fresh study")
    alpha=lock["alpha"]
    scorer=Scorer(str(io.model_path(override,cfg)),cfg["max_tokens"])
    docs,queries,candidates=io.data_records(data)
    heldout=io.qrels(data/"qrels"/"test.tsv")
    primary=io.selected_timing_ids(heldout,cfg)
    batches={q:scorer.batch(queries[q],[docs[d] for d in candidates[q]])[0] for q in heldout}
    with np.load(work/"heldout_hidden.npz",allow_pickle=False) as cache:
        hidden={q:torch.from_numpy(cache["q"+q]).to("cuda") for q in heldout}
    warm_ids=lock["dev_query_ids"][:cfg["warmup_e2e_queries"]]
    for q in warm_ids:
        batch,_,_=scorer.batch(queries[q],[docs[d] for d in candidates[q]])
        for k in io.STAGES:
            h=scorer.hidden(batch)
            scorer.ranked(h,candidates[q],k,alpha)
            for _ in range(cfg["warmup_head_blocks"]*cfg["head_inner_calls"]):
                scorer.head(h,k,alpha)
    torch.cuda.synchronize()
    exp=ranks_from_scores(io.read_csv(out/"test_scores.csv"))
    plan=dict(started_utc=io.utc(),primary_e2e_qids=primary,head_qids=sorted(heldout),head_only_inner=cfg["head_inner_calls"],
              e2e_repeats=cfg["e2e_repeats"],head_repeats=cfg["head_repeats"],
              supplementary_ids=sorted(set(heldout)-set(primary)),selection_sha256=pre["selection_sha256"],
              config_sha256=io.digest(io.CONFIG),runner_sha256=io.digest(Path(__file__)))
    io.write_json(out/"timing_plan.json",plan)
    head=time_jobs(orders(heldout,cfg["head_repeats"],cfg["timing_seed"]+1),"head",
                   scorer,batches,hidden,candidates,alpha,cfg["head_inner_calls"],exp,work/"head_progress.csv")
    e2e=time_jobs(orders(primary,cfg["e2e_repeats"],cfg["timing_seed"]),"e2e",
                  scorer,batches,hidden,candidates,alpha,1,exp,work/"e2e_progress.csv")
    extra=time_jobs(extra_order(plan["supplementary_ids"],cfg["timing_seed"]+2),"supplementary_extra",
                   scorer,batches,hidden,candidates,alpha,1,exp,work/"supplementary_progress.csv")
    runs=head+e2e
    io.write_csv(out/"timings.csv",runs,TIME_FIELDS)
    all_once=[dict(**r,origin="primary_repeat_one") for r in e2e if r["repeat"]==1]+[dict(**r,origin="additional_single_shot") for r in extra]
    io.write_csv(out/"supplementary_timings.csv",all_once)
    summary=produce_summary(out,io.read_csv(out/"per_query.csv"),runs,all_once,cfg)
    try:
        drv=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],
                                    text=True,timeout=10).strip().splitlines()[0]
    except (OSError,subprocess.SubprocessError,IndexError):
        drv="unavailable"
    metadata={**pre,"benchmark_completed_utc":io.utc(),"nvidia_driver":drv,"timing_plan":plan,
      "timing_scope_e2e":"Single query with 20 documents in one pretokenized GPU-resident batch, recompute backbone independently for every condition/call. Through stable sorting and materialization of ranked IDs on CPU. Excludes BM25 first-stage retrieval, text tokenization, disk I/O and initial transfer.",
      "timing_scope_head":"Same hidden activations from quality stage. Clock synchronized CPU wall time for 8 consecutive output-head operations divided by 8. Includes selected-logit subtraction or dot product, excludes ranking/backbone.",
      "supplement":"One call per query and arm across all 62. First repetitions from primary 16, plus single-shot runs on remaining 46. Separate descriptive result.",
      "bootstrap":"5,000 paired query bootstrap draws with replacement; per-query median repeat then p50/p95 across queries for primary timing; percentile 95% interval; each contrast and metric resets the same seed.",
      "timed_outputs":"All timed end-to-end runs' ranked IDs checked against frozen inference output.",
      "output_sha256":{p.name:io.digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="metadata.json"}}
    io.write_json(out/"metadata.json",metadata)
    for row in summary:
        print(row,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--data",type=Path,default=io.DATA);p.add_argument("--out",type=Path,default=io.OUT)
    p.add_argument("--work",type=Path,default=io.WORK);p.add_argument("--model-path",type=Path)
    a=p.parse_args();benchmark(a.data,a.out,a.work,a.model_path)
