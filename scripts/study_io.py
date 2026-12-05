"""Data, model and evaluation primitives shared by the two study stages."""
import csv
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"/"generated"
CONFIG = ROOT/"configs"/"protocol.json"
OUT = ROOT/"results"
WORK = ROOT/"runs"/"hidden"
STAGES = ("A","B","C")
ALABELS = ("C0","C025","C05","C075","C1")


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_csv(path,data,columns=None):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=columns or list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def data_records(data):
    d={str(r["_id"]):r for r in rows(data/"corpus.jsonl")}
    q={str(r["_id"]):r["text"] for r in rows(data/"queries.jsonl")}
    c={str(r["qid"]):list(map(str,r["doc_ids"])) for r in rows(data/"candidates.jsonl")}
    if any(len(ids)!=20 or len(set(ids))!=20 or set(ids)-d.keys() for ids in c.values()):
        raise ValueError("Invalid fixed 20-document pool")
    return d,q,c


def qrels(path):
    result={}
    with path.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            dst=result.setdefault(r["query-id"],{})
            if r["corpus-id"] in dst: raise ValueError("Duplicate qrel")
            dst[r["corpus-id"]]=int(r["score"])
    return result


def metrics(docs,labels):
    relevant={d for d,g in labels.items() if g>0}
    gains=[int(d in relevant) for d in docs[:10]]
    denom=sum(1/math.log2(i+2) for i in range(min(10,len(relevant))))
    return ((sum(v/math.log2(i+2) for i,v in enumerate(gains))/denom if denom else 0.),
            (sum(gains)/len(relevant) if relevant else 0.))


def ranks(docids,scores):
    return sorted(range(len(docids)),key=lambda i:(-float(scores[i]),i))


def model_path(explicit, cfg):
    if explicit is not None: return explicit
    local=os.environ.get("HF_HUB_CACHE")
    hub=Path(local) if local else Path(os.environ.get("HF_HOME",Path.home()/".cache"/"huggingface"))/"hub"
    folder=hub/("models--"+cfg["model_id"].replace("/","--"))/"snapshots"/cfg["revision"]
    if not folder.is_dir(): raise FileNotFoundError("Provide --model-path for this pinned local checkpoint")
    return folder


def selected_timing_ids(ids,cfg):
    return sorted(ids,key=lambda q:(hashlib.sha256((cfg["e2e_sample_salt"]+q).encode()).hexdigest(),q))[:cfg["e2e_sample"]]
