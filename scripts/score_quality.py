"""Fit alpha on development data, freeze it, and score all held-out candidates."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import time
import torch
import numpy as np
import transformers

import study_io as io
from qwen_runtime import Scorer, MODEL, REV, ALPHAS


def source_digests(data, stage):
    names=["corpus.jsonl","queries.jsonl","candidates.jsonl",f"qrels/{stage}.tsv"]
    return {n:io.digest(data/n) for n in names}


def do_scores(scorer, docs, queries, candidates, judgments, stage, alpha, work):
    output, units, query_stats, hdata=[],[],[],{}
    for i,qid in enumerate(sorted(judgments)):
        ids=candidates[qid]
        batch,lengths,ncuts=scorer.batch(queries[qid],[docs[d] for d in ids])
        h=scorer.hidden(batch)
        logits=scorer.model.get_output_embeddings()(h)
        token_logits={t:logits[:,j] for t,j in scorer.ids.items()}
        columns={"A":token_logits["yes"]-token_logits["no"],"B":scorer.head(h,"B")}
        if stage=="dev":
            columns.update({tag:scorer.head(h,"C",a) for tag,a in zip(io.ALABELS,ALPHAS)})
        else:
            columns["C"]=scorer.head(h,"C",alpha)
        columns["U"]=torch.mv(h,scorer.upper)
        columns.update({"logit_"+t:v for t,v in token_logits.items()})
        values={k:v.float().cpu().tolist() for k,v in columns.items()}
        if any(not np.isfinite(v).all() for v in values.values()):
            raise ValueError(f"Nonfinite score in {stage}/{qid}")
        if stage=="test":
            hdata["q"+qid]=h.float().cpu().numpy()
        for j,d in enumerate(ids):
            output.append(dict(qid=qid,docid=d,candidate_rank=j+1,**{k:v[j] for k,v in values.items()}))
        eval_names=("BM25","A","B",*(io.ALABELS if stage=="dev" else ("C",)))
        for k in eval_names:
            order=list(range(len(ids))) if k=="BM25" else io.ranks(ids,values[k])
            ranked=[ids[j] for j in order]
            nd,rc=io.metrics(ranked,judgments[qid])
            units.append(dict(qid=qid,condition=k,ndcg_at_10=nd,recall_at_10=rc,
                              positive_qrels=sum(l>0 for l in judgments[qid].values()),
                              positives_in_pool=sum(judgments[qid].get(d,0)>0 for d in ids)))
        query_stats.append(dict(split=stage,qid=qid,n_candidates=len(ids),n_truncated=ncuts,
                min_tokens=min(lengths),max_tokens=max(lengths),sum_tokens=sum(lengths),
                padded_tokens=len(lengths)*max(lengths)))
        if (i+1)%10==0 or i+1==len(judgments):
            print(f"{stage} quality {i+1}/{len(judgments)}",flush=True)
    if stage=="test":
        work.mkdir(parents=True,exist_ok=True)
        np.savez(work/"heldout_hidden.npz",**hdata)
    return output,units,query_stats


def choose(dev_metrics):
    grid=[]
    for condition in ("BM25","A","B",*io.ALABELS):
        records=[r for r in dev_metrics if r["condition"]==condition]
        a=ALPHAS[io.ALABELS.index(condition)] if condition in io.ALABELS else None
        grid.append(dict(condition=condition,alpha=a if a is not None else "",
                         ndcg_at_10=float(np.mean([r["ndcg_at_10"] for r in records])),
                         recall_at_10=float(np.mean([r["recall_at_10"] for r in records])),
                         n_queries=len(records)))
    best=min([r for r in grid if r["condition"] in io.ALABELS],
             key=lambda r:(-round(r["ndcg_at_10"],12),r["alpha"]))
    return grid,best


@torch.inference_mode()
def quality(data,out,work,override):
    cfg=io.read(io.CONFIG)
    if (out/"selection.json").exists() or (out/"test_scores.csv").exists():
        raise ValueError("Use a fresh result directory for a new quality run")
    if (cfg["revision"],cfg["model_id"])!=(REV,MODEL) or tuple(cfg["alphas"])!=ALPHAS:
        raise ValueError("Protocol runtime mismatch")
    out.mkdir(exist_ok=True,parents=True)
    checkpoint=io.model_path(override,cfg)
    scorer=Scorer(str(checkpoint),cfg["max_tokens"])
    docs,queries,candidates=io.data_records(data)
    dev=io.qrels(data/"qrels"/"dev.tsv")
    if len(dev)!=31: raise ValueError("Expected 31 development queries")
    start=io.utc()
    drows,dev_units,stats=do_scores(scorer,docs,queries,candidates,dev,"dev",0.,work)
    io.write_csv(out/"dev_scores.csv",drows)
    io.write_csv(out/"dev_per_query.csv",dev_units)
    grid,best=choose(dev_units)
    io.write_csv(out/"dev_grid.csv",grid)
    lock=dict(protocol=cfg["protocol"],stage="dev_only",started_utc=start,frozen_utc=io.utc(),
              alpha=best["alpha"],selected=best,alpha_selection=cfg["alpha_selection"],
              token_ids=scorer.ids,source_sha256=source_digests(data,"dev"),config_sha256=io.digest(io.CONFIG),
              runtime_sha256=io.digest(io.ROOT/"scripts"/"qwen_runtime.py"),
              dev_query_ids=sorted(dev),dev_output_sha256={s:io.digest(out/s) for s in
              ("dev_scores.csv","dev_per_query.csv","dev_grid.csv")})
    io.write_json(out/"selection.json",lock)
    print(f"Frozen dev alpha={best['alpha']:.2f} dev nDCG@10={best['ndcg_at_10']:.6f}",flush=True)
    heldout=io.qrels(data/"qrels"/"test.tsv")
    if set(dev).intersection(heldout) or len(heldout)!=62:
        raise ValueError("Expected 62 disjoint held-out queries")
    rows,units,test_stats=do_scores(scorer,docs,queries,candidates,heldout,"test",lock["alpha"],work)
    io.write_csv(out/"test_scores.csv",rows)
    io.write_csv(out/"per_query.csv",units)
    io.write_csv(out/"token_lengths.csv",stats+test_stats)
    by_q={}
    for row in rows: by_q.setdefault(row["qid"],[]).append(row)
    rank_agree=0
    with (out/"rankings.tsv").open("w",encoding="utf-8",newline="") as f:
        for qid,records in by_q.items():
            ids=candidates[qid]
            a_order=io.ranks(ids,[r["A"] for r in records])
            b_order=io.ranks(ids,[r["B"] for r in records])
            rank_agree+=int(a_order==b_order)
            for k in ("BM25",*io.STAGES):
                scores=[float(-r["candidate_rank"]) if k=="BM25" else r[k] for r in records]
                for rank,j in enumerate(io.ranks(ids,scores),1):
                    f.write(f"{qid}\tQ0\t{ids[j]}\t{rank}\t{scores[j]:.17g}\t{k}\n")
    props=torch.cuda.get_device_properties(0)
    meta=dict(protocol=cfg["protocol"],started_utc=start,quality_completed_utc=io.utc(),model_id=MODEL,
        revision=REV,token_ids=scorer.ids,hidden_size=scorer.model.config.hidden_size,
        vocab_size=scorer.model.config.vocab_size,n_dev=len(dev),n_test=len(heldout),candidate_count=20,
        alpha=lock["alpha"],selection_sha256=io.digest(out/"selection.json"),config_sha256=io.digest(io.CONFIG),
        python=sys.version.split()[0],numpy=np.__version__,torch=torch.__version__,transformers=transformers.__version__,
        cuda_version=torch.version.cuda,gpu=props.name,gpu_memory_bytes=props.total_memory,
        gpu_compute_capability=list(torch.cuda.get_device_capability()),dtype=str(next(scorer.model.parameters()).dtype),
        attention_implementation=scorer.model.config._attn_implementation,allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        use_cache=False,last_valid_gather=True,right_padding=True,pad_token_id=scorer.tok.pad_token_id,
        max_tokens=cfg["max_tokens"],input_digests={**lock["source_sha256"],"qrels/test.tsv":io.digest(data/"qrels"/"test.tsv")},
        qa=dict(max_test_abs_A_minus_B=max(abs(r["A"]-r["B"]) for r in rows),
                identical_A_B_full_orders=int(rank_agree),n_test_pairs=len(rows)),
        hidden_cache_sha256=io.digest(work/"heldout_hidden.npz"),offline_weights=False,
        source_hashes={n:io.digest(io.ROOT/"scripts"/n) for n in ("score_quality.py","qwen_runtime.py","study_io.py")},
        test_output_sha256={n:io.digest(out/n) for n in ("test_scores.csv","per_query.csv","rankings.tsv","token_lengths.csv")})
    io.write_json(out/"quality_metadata.json",meta)
    print(f"Quality complete on {len(rows)} test pairs; max |A-B| {meta['qa']['max_test_abs_A_minus_B']:.8g}",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--data",type=Path,default=io.DATA)
    p.add_argument("--out",type=Path,default=io.OUT)
    p.add_argument("--work",type=Path,default=io.WORK)
    p.add_argument("--model-path",type=Path)
    args=p.parse_args()
    quality(args.data,args.out,args.work,args.model_path)
