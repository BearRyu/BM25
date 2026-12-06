"""Build the self-contained Korean query explorer from the published measurements."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).with_name("query_explorer.html")
CONDITIONS = ("BM25", "A", "B", "C")
VISIBLE = ("BM25", "B", "C")
NEURAL = ("A", "B", "C")
EPS = 1e-12
INPUTS = (
    "results/per_query.csv",
    "results/rankings.tsv",
    "results/test_scores.csv",
    "data/reference_qrels/test.tsv",
    "data/bm25_scores.tsv",
    "results/per_query_timing.csv",
    "results/supplementary_timings.csv",
    "results/summary.csv",
    "results/selection.json",
    "results/timing_plan.json",
)


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t" if name.endswith(".tsv") else ",")


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def require(test, message):
    if not test:
        raise ValueError(message)


def index_rows(name, keys):
    result = {}
    for row in rows(name):
        key = tuple(row[field] for field in keys)
        require(key not in result, f"{name}: duplicate {key}")
        result[key] = row
    return result


def scores_at_10(order, judgments):
    relevant = sum(value > 0 for value in judgments.values())
    hits = [int(judgments.get(doc, 0) > 0) for doc in order[:10]]
    discounts = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(discounts[:min(relevant, 10)])
    dcg = sum(hit * discount for hit, discount in zip(hits, discounts))
    return (dcg / ideal if ideal else 0.0, sum(hits) / relevant if relevant else 0.0)


def match(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=EPS)


def build_data():
    quality = index_rows("results/per_query.csv", ["qid", "condition"])
    scores = index_rows("results/test_scores.csv", ["qid", "docid"])
    lexical = index_rows("data/bm25_scores.tsv", ["qid", "doc_id"])
    qids = sorted({q for q, _ in quality}, key=int)
    require(all(q.isascii() and q.isdecimal() for q in qids), "Non-numeric query ID")
    require(len(quality) == len(qids) * len(CONDITIONS), "Incomplete query metrics")
    require(len(scores) == len(qids) * 20, "Expected 20 scored candidates per query")
    judgments = defaultdict(dict)
    for (qid, doc), row in index_rows("data/reference_qrels/test.tsv", ["query-id", "corpus-id"]).items():
        grade = int(row["score"])
        require(grade in (0, 1), "This binary-relevance explorer requires qrels of 0 or 1")
        judgments[qid][doc] = grade
    require(set(qids) == set(judgments), "Judgment and metric query sets differ")

    ranks = defaultdict(dict)
    with (ROOT / "results/rankings.tsv").open(encoding="utf-8-sig", newline="") as stream:
        for qid, _, doc, rank_text, score_text, condition in csv.reader(stream, delimiter="\t"):
            rank = int(rank_text)
            entry = ranks[qid, condition]
            require(rank not in entry and 1 <= rank <= 20, "Invalid or duplicated rank")
            require(doc.isascii() and doc.isdecimal(), f"Unexpected document ID {doc}")
            entry[rank] = doc
            if condition in NEURAL:
                require(match(float(score_text), float(scores[qid, doc][condition])),
                        f"TREC and raw scores disagree for {(qid, doc, condition)}")
    require(set(ranks) == set(quality), "Ranking and quality conditions differ")

    selection = read_json("results/selection.json")
    require(selection["stage"] == "dev_only" and selection["alpha"] == 1,
            "The C label refers specifically to the dev-selected capitalized verbalizer")
    require(not (set(selection["dev_query_ids"]) & set(qids)), "Development/test overlap")
    plan = read_json("results/timing_plan.json")
    timed = index_rows("results/per_query_timing.csv", ["scope", "qid", "condition"])
    once = index_rows("results/supplementary_timings.csv", ["qid", "condition"])
    primary = set(plan["primary_e2e_qids"])
    require(set(plan["head_qids"]) == set(qids), "Head timing query set differs")
    require(set(qids) - primary == set(plan["supplementary_ids"]), "Unexpected timing split")
    scopes = {"head": set(qids), "e2e": primary}
    expected_time = {(scope, q, c) for scope, ids in scopes.items() for q in ids for c in NEURAL}
    require(set(timed) == expected_time, "Missing or extra repeated timing")
    require(set(once) == {(q, c) for q in qids for c in NEURAL}, "Incomplete single-shot timings")

    data = []
    counts = Counter()
    max_score_difference = 0.0
    for q in qids:
        orders = {}
        metrics = {}
        for c in CONDITIONS:
            entry = ranks[q, c]
            require(set(entry) == set(range(1, 21)), f"Incomplete rank list: {(q, c)}")
            orders[c] = [entry[i] for i in range(1, 21)]
            require(len(set(orders[c])) == 20, f"Duplicate document in {(q, c)}")
            require(set(orders[c]) == set(orders["BM25"]), f"Candidate pool changed for {(q, c)}")
            y = quality[q, c]
            metrics[c] = [float(y["ndcg_at_10"]), float(y["recall_at_10"])]
            recalculated = scores_at_10(orders[c], judgments[q])
            require(all(match(x, z) for x, z in zip(metrics[c], recalculated)), f"Metric mismatch {(q, c)}")
            if c in NEURAL:
                by_score = sorted(orders["BM25"], key=lambda doc: -float(scores[q, doc][c]))
                require(by_score == orders[c], f"Score sorting mismatch in {(q, c)}")
        require(orders["A"] == orders["B"] and metrics["A"] == metrics["B"], f"A/B differ for {q}")
        total = sum(judgments[q].values())
        in_pool = sum(judgments[q].get(doc, 0) for doc in orders["BM25"])
        for c in CONDITIONS:
            y = quality[q, c]
            require(int(y["positive_qrels"]) == total and int(y["positives_in_pool"]) == in_pool,
                    f"Judgment totals disagree for {(q, c)}")
        docs = []
        rank_for = {c: {doc: rank for rank, doc in enumerate(orders[c], 1)} for c in VISIBLE}
        for k, doc in enumerate(orders["BM25"], 1):
            raw = scores[q, doc]
            bm = lexical[q, doc]
            require(k == int(raw["candidate_rank"]) == int(bm["rank"]), f"BM25 rank differs for {(q, doc)}")
            require(match(float(raw["U"]), float(raw["C"])), f"Unexpected C margin for {(q, doc)}")
            max_score_difference = max(max_score_difference, abs(float(raw["A"]) - float(raw["B"])))
            docs.append({"id": doc, "rel": judgments[q].get(doc), "r": [rank_for[c][doc] for c in VISIBLE],
                         "s": [float(bm["bm25_score"]), float(raw["B"]), float(raw["C"])]})
        delta = metrics["C"][0] - metrics["B"][0]
        group = "up" if delta > EPS else "down" if delta < -EPS else "same"
        counts[group] += 1
        times = {"head": [], "e2e": [], "once": []}
        for c in NEURAL:
            for scope, ids in scopes.items():
                if q in ids:
                    t = timed[scope, q, c]
                    require(int(t["repeats"]) == plan[scope + "_repeats"], "Repetition count differs")
                    value = float(t["latency_median_ms"])
                    require(math.isfinite(value) and value > 0, "Invalid repeated latency")
                    times[scope].append(value)
            extra = once[q, c]
            origin = "primary_repeat_one" if q in primary else "additional_single_shot"
            require(extra["origin"] == origin and int(extra["inner_calls"]) == 1, "Bad single-shot origin")
            value = float(extra["per_call_ms"])
            require(math.isfinite(value) and value > 0, "Invalid single-shot latency")
            times["once"].append(value)
        data.append({"id": q, "delta": delta, "group": group, "total": total, "inPool": in_pool,
                     "m": [metrics[c] for c in VISIBLE], "docs": docs, "times": times})

    averages = index_rows("results/summary.csv", ["condition"])
    means = []
    for i, c in enumerate(VISIBLE):
        mean = [fmean(q["m"][i][k] for q in data) for k in (0, 1)]
        reported = averages[c,]
        require(int(reported["n_queries"]) == len(data), "Unexpected number of queries")
        require(all(match(x, float(reported[f])) for x, f in zip(mean, ("ndcg_at_10", "recall_at_10"))),
                f"Aggregate mismatch for {c}")
        means.append(mean)
    return {"queries": data, "counts": dict(counts), "means": means, "maxAB": max_score_difference,
            "timing": {"primary": len(primary), "headRepeats": plan["head_repeats"],
                       "inner": plan["head_only_inner"], "e2eRepeats": plan["e2e_repeats"]},
            "sources": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in INPUTS}}


PAGE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>질의별 순위 비교 · Qwen 재순위화 실험</title>
<style>
:root{color-scheme:light;--ink:#172f36;--muted:#4c6266;--line:#cbd7d6;--bg:#f3f6f4;--teal:#075d65;--blue:#174c77;--up:#07614d;--down:#9a3c24;--navy:#173e48}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif;word-break:keep-all;overflow-wrap:break-word}
h1,h2,h3,p{margin:0}button,select,input{font:inherit;color:inherit}button,input,select{border-radius:5px}
button{cursor:pointer}button:disabled{opacity:.45;cursor:default}button,input,select{accent-color:var(--teal)}
:focus-visible{outline:3px solid #c16b20;outline-offset:2px}button:focus:not(:focus-visible){outline:none}
.wrap{width:min(1240px,calc(100% - 64px));margin:auto}.mast{background:var(--navy);color:#fff;padding:32px 0 30px;border-bottom:4px solid #77cfc3}
.mast small{letter-spacing:.08em;color:#aee0d8;font-size:13px;font-weight:700}.mast h1{font-size:clamp(28px,3.1vw,43px);line-height:1.24;letter-spacing:-.055em;margin:7px 0 9px}
.mast p{color:#e1eeeb;font-size:15px}.overview{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}.overview span{padding:3px 11px;border:1px solid #66888c;border-radius:4px;color:#e6f7f2;font-size:13px}
.layout{display:grid;grid-template-columns:260px minmax(0,1fr);align-items:start;gap:22px;margin:24px auto 40px}
.card,.sidebar{min-width:0;background:#fff;border:1px solid var(--line);border-radius:9px}
.sidebar{padding:18px}.sideTitle{font-weight:750;font-size:19px;letter-spacing:-.03em}.control{display:block;font-size:13px;font-weight:700;margin:14px 0 5px}
.filters{display:grid;grid-template-columns:1fr 1fr;gap:5px}.filter,.plain{background:#fff;border:1px solid #aebfc0;padding:6px 9px;font-size:13px;min-height:33px}
.filter[aria-pressed=true]{background:var(--teal);color:#fff;border-color:var(--teal)}.filter:hover:not([aria-pressed=true]),.plain:hover:enabled{background:#edf6f2}
.input,select{width:100%;min-width:0;border:1px solid #a5b6b7;background:#fff;padding:7px 8px}
.bounds{display:grid;grid-template-columns:1fr 1fr;column-gap:8px}.bounds label{font-size:12px;color:var(--muted);margin-top:11px}.bounds input{display:block;margin-top:3px}
.row{display:flex;align-items:center;justify-content:space-between;gap:8px}.sideFoot{font-size:12px;color:var(--muted);margin-top:15px}
#queryList{margin:8px 0 0;max-height:300px;overflow:auto;border-block:1px solid var(--line);scrollbar-width:thin}
.queryButton{display:flex;justify-content:space-between;width:100%;border:0;border-bottom:1px solid #e2e8e6;background:#fff;border-radius:0;padding:7px 8px;text-align:left;font-size:13px}
.queryButton[aria-current=true]{background:#e2f1ed;color:#114e4e;font-weight:750;box-shadow:inset 3px 0 var(--teal)}
.queryButton:hover{background:#eff6f3}.nums,td:not(:first-child),.mark{font-variant-numeric:tabular-nums}.up{color:var(--up)}.down{color:var(--down)}.same{color:var(--muted)}
.workspace{display:grid;gap:14px;min-width:0}.card{padding:18px 21px 20px}.card h2{font-size:23px;letter-spacing:-.045em}.card h3{font-size:18px;letter-spacing:-.035em}
.small,.note{font-size:13px;color:var(--muted);line-height:1.6}.intro{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;margin-bottom:12px}
.tiny{font-size:12px;color:var(--muted)}.pill{font-size:13px;font-weight:700;white-space:nowrap;padding:4px 9px;border-radius:4px;background:#edf1ef}
.pill.up{background:#daf0e7}.pill.down{background:#fae9e1}.pill.same{background:#edf1ef}
.metrics,.rankTable,.timingTable{border-collapse:collapse;width:100%;margin:9px 0 8px;font-size:14px}
th,td{text-align:right;padding:6px 9px;border-bottom:1px solid #dee7e3}.metrics th:first-child,.rankTable th:first-child,.timingTable th:first-child{text-align:left}
thead th{font-size:12px;color:var(--muted);font-weight:700;background:#f0f5f2;border-block:1px solid #d6e1dc}
.metrics tr:last-child th,.metrics tr:last-child td{border-bottom:0}.metrics td:last-child{font-weight:700}
.metrics tbody th,.timingTable tbody th{font-size:13px}.docsHead{display:flex;align-items:flex-start;justify-content:space-between;gap:10px}
.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:10px 16px;margin:13px 0}.toolbar label{display:inline-flex;align-items:center;gap:5px;font-size:13px}
.toolbar select{width:auto;padding:4px 6px;font-size:13px}.toolbar input{width:15px;height:15px;margin:0}.rankTable td,.rankTable tbody th{height:34px;padding:5px 9px}
.rankTable .judgment{text-align:left}.tag{font-size:12px;white-space:nowrap;padding:2px 5px;border-radius:3px;color:#506568;background:#eef1f0}
.tag.rel{color:#105945;background:#dcf2e6}.tag.zero{color:#8c482b;background:#faeee5}.top{font-weight:700;color:#1c454b}
.rankTable .scores td{height:auto;text-align:left;color:var(--muted);font-size:12px;background:#f5f8f6;padding:4px 9px}.scores div{display:flex;flex-wrap:wrap;gap:3px 20px}.scores span{white-space:nowrap}
.empty{padding:32px;text-align:center}.empty .plain{margin-top:14px}
summary{cursor:pointer;font-weight:700;font-size:16px}.timingTable{margin-top:12px}.timingTable thead th{white-space:nowrap}
.foot{font-size:13px}.foot p{margin-top:9px}.files{margin:10px 0 0;padding-left:18px;font-size:12px}.files code{overflow-wrap:anywhere;word-break:break-all}
.skip{position:absolute;left:-120vw;top:4px;padding:9px;background:white;color:var(--ink)}.skip:focus{left:9px;z-index:2}
[hidden]{display:none!important}.sr{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap;border:0}
@media(max-width:850px){.wrap{width:calc(100% - 32px)}.layout{grid-template-columns:210px minmax(0,1fr);gap:10px}.sidebar,.card{padding:14px}th,td,.rankTable td,.rankTable tbody th{padding-inline:6px}}
@media(max-width:660px){.wrap{width:calc(100% - 24px)}.mast{padding:20px 0}.mast p{font-size:14px}.overview{margin-top:12px}.layout{display:block;margin-top:12px}.sidebar{margin-bottom:12px}
.sideFields{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:0 10px}.filterBox{grid-column:1/-1}.filters{grid-template-columns:repeat(4,1fr)}.bounds{margin-top:0}
.jump{align-self:end}.sideFoot{margin-top:9px}#queryList{max-height:98px}.workspace{gap:10px}.card{padding:13px 11px}
.toolbar{gap:8px 12px}.metrics,.rankTable,.timingTable{font-size:12px}.metrics tbody th,.timingTable tbody th{font-size:12px}
th,td,.rankTable td,.rankTable tbody th{padding-inline:4px}.tag{font-size:11px}.card h2{font-size:21px}.card h3{font-size:17px}.docsHead{display:block}.pill{font-size:12px}.note{font-size:12px}}
@media(max-width:370px){.wrap{width:calc(100% - 14px)}.sidebar,.card{padding:10px 7px}.filter{padding:5px 2px}.metrics th,.metrics td,.rankTable th,.rankTable td,.timingTable th,.timingTable td{padding-inline:2px}
.toolbar{gap:7px}.mast p{font-size:13px}.pill{padding-inline:4px}}
@media print{.sidebar,.skip,.toolbar,button{display:none}.layout{display:block}.wrap{width:100%}.card{break-inside:avoid}.mast{color:var(--ink);background:#fff}.mast small,.mast p,.overview span{color:var(--ink)}}
</style>
</head>
<body>
<a class="skip" href="#detailTitle">선택한 질의로 이동</a>
<header class="mast"><div class="wrap">
<small>CRANFIELD · QWEN2.5-1.5B-INSTRUCT</small>
<h1>질의별 순위 비교</h1>
<p>같은 BM25 후보 20개에서 Qwen의 출력층을 바꿨을 때 관련 문서가 몇 위로 이동했는지 살펴본다.</p>
<div class="overview" id="overview" aria-label="테스트 전체 요약"></div>
</div></header>
<noscript><p class="wrap">질의를 선택하려면 브라우저의 자바스크립트를 켜 주세요. 모든 실험 데이터가 이 파일에 들어 있습니다.</p></noscript>
<main class="wrap layout">
<aside aria-labelledby="searchTitle" class="sidebar">
<h2 class="sideTitle" id="searchTitle">질의 찾기</h2>
<div class="sideFields">
<div class="filterBox"><div class="control" id="deltaLabel">nDCG@10 변화 · C − B</div><div class="filters" id="filters" role="group" aria-labelledby="deltaLabel"></div></div>
<div><label class="control" for="qidSearch">질의 ID 검색</label><input class="input" id="qidSearch" type="search" placeholder="ID 숫자" inputmode="numeric" autocomplete="off"></div>
<div><label class="control" for="querySort">질의 정렬</label><select id="querySort"><option value="id">ID 오름차순</option><option value="desc">Δ 큰 순</option><option value="asc">Δ 작은 순</option><option value="abs">|Δ| 큰 순</option></select></div>
<div class="bounds"><label for="deltaMin">최소 Δ<input class="input" id="deltaMin" type="number" min="-1" max="1" step="any" placeholder="−1"></label><label for="deltaMax">최대 Δ<input class="input" id="deltaMax" type="number" min="-1" max="1" step="any" placeholder="+1"></label></div>
<div class="jump"><label class="control" for="querySelect">질의 선택</label><select id="querySelect"></select></div>
</div>
<div class="sideFoot row"><span id="matchCount" aria-live="polite"></span><button id="reset" type="button" class="plain">검색 초기화</button></div>
<div id="queryList" role="group" aria-label="필터에 맞는 질의 목록"></div>
</aside>
<div class="workspace">
<div class="card empty" id="empty" hidden><h2>조건에 맞는 질의가 없습니다.</h2><p class="small">ID 또는 Δ 범위를 확인해 주세요.</p><button type="button" class="plain" id="resetEmpty">전체 질의 보기</button></div>
<section id="detail" class="workspace" aria-labelledby="detailTitle">
<div class="card">
<div class="intro"><div><h2 id="detailTitle" tabindex="-1"></h2><p id="poolInfo" class="small"></p></div><div id="deltaPill" class="pill"></div></div>
<table class="metrics" aria-label="선택한 질의의 품질 지표"><thead><tr><th scope="col">품질 지표</th><th scope="col">BM25</th><th scope="col">B</th><th scope="col">C</th><th scope="col">Δ (C − B)</th></tr></thead><tbody id="metricRows"></tbody></table>
<p class="note">nDCG@10은 상위 10위에서 관련 문서가 앞설수록 높다. Recall@10은 이 평가 질의의 전체 관련 문서 중 10위 안에서 찾은 비율이다. 두 지표 모두 0~1이다.</p>
</div>
<div class="card">
<div class="docsHead"><div><h3>후보 문서의 순위 이동</h3><p class="small">BM25는 검색 순서, B는 <code>yes/no</code>, C는 <code>Yes/No</code> 점수로 정한 순위다.</p></div><span class="tiny" id="docCount"></span></div>
<div class="toolbar"><label for="docSort">문서 정렬 <select id="docSort"><option value="C">C 순위</option><option value="B">B 순위</option><option value="BM25">BM25 순위</option><option value="rise">많이 오른 순</option><option value="fall">많이 내린 순</option></select></label>
<label><input type="checkbox" id="onlyRelevant">관련 문서만</label><label><input type="checkbox" id="showScores">점수 표시</label></div>
<table class="rankTable" aria-label="문서 ID별 BM25, B, C 순위와 관련성"><thead><tr><th scope="col">문서 ID</th><th scope="col" class="judgment">판정</th><th scope="col">BM25</th><th scope="col">B</th><th scope="col">C</th><th scope="col">B → C</th></tr></thead><tbody id="docRows"></tbody></table>
<p class="note">순위 1위가 가장 높다. B → C의 양수는 올라간 순위 수다. ‘비관련’은 명시된 0점, ‘미판정’은 관련성 기록이 없는 문서다. 둘 다 이 평가의 지표에서는 0점이다.</p>
<p id="scoreNote" class="note" hidden>BM25는 어휘 검색 점수, B와 C는 각각 긍정 토큰 로짓에서 부정 토큰 로짓을 뺀 값이다. 각 열 안에서 높은 점수가 더 높은 순위다.</p>
</div>
<details class="card" id="timing"><summary>이 질의의 실행 시간</summary>
<p class="small">단위는 후보 20개를 처리한 질의당 밀리초(ms)다. 숫자가 작을수록 빠르다.</p>
<table class="timingTable" aria-label="선택 질의 실행 시간, 밀리초"><thead><tr><th scope="col">측정 구간</th><th scope="col">A</th><th scope="col">B</th><th scope="col">C</th></tr></thead><tbody id="timeRows"></tbody></table>
<p class="note" id="timeNote"></p></details>
</section>
<details class="card foot"><summary>실험 조건과 원본 파일</summary>
<p id="methodInfo"></p>
<p>BM25 상위 20개는 세 조건에서 같다. 출력층 A는 전체 어휘 로짓 중 소문자 점수 차를 취하고, B는 같은 차를 하나의 벡터로 계산한다. C의 대소문자 혼합 계수는 개발 질의에서 고른 α = 1이다. 테스트에서는 첫 글자를 대문자로 쓴 토큰만 사용했다.</p>
<p>질의와 문서는 실험 원본의 숫자 ID로 표시한다. Δ 그룹은 반올림 전 nDCG@10 차이로 정하며, 절댓값 10⁻¹² 이하는 동일로 처리한다. 표에서 품질은 소수 넷째 자리, 점수는 넷째 자리까지 표시한다.</p>
<p>이 파일 안에 포함된 원본 표의 SHA-256</p><ul id="sourceFiles" class="files"></ul></details>
</div></main>
<script id="experiment" type="application/json">__PAYLOAD__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("experiment").textContent);
const el = id => document.getElementById(id);
const labels = { all: "전체", up: "개선", same: "동일", down: "하락" };
const byId = new Map(data.queries.map(q => [q.id, q]));
const modes = ["all", "up", "same", "down"];
const fmt = (x, digits = 4) => x.toFixed(digits);
function signed(x, digits = 4) {
  if (Math.abs(x) <= 1e-12) return (0).toFixed(digits);
  return (x > 0 ? "+" : "−") + Math.abs(x).toFixed(digits);
}
const color = x => x > 1e-12 ? "up" : x < -1e-12 ? "down" : "same";
let selected = data.queries[0].id;
let mode = "all";
let currentList = [];

function htmlNode(tag, text, cls) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (cls) element.className = cls;
  return element;
}
function overview() {
  const n = data.queries.length;
  const headline = [
    "테스트 " + n + "개 질의",
    "평균 nDCG@10  B " + fmt(data.means[1][0]) + " → C " + fmt(data.means[2][0]),
    "A·B 후보 순위 일치  " + n + "/" + n
  ];
  el("overview").replaceChildren(...headline.map(s => htmlNode("span", s)));
  el("methodInfo").textContent = "A와 B는 " + n + "개 테스트 질의 모두에서 후보 20개의 전체 순위와 품질 지표가 같아 위 표에서는 B로 함께 표시한다. 부동소수점 연산에 따른 후보 점수의 최대 절댓값 차이는 " + data.maxAB.toFixed(8) + "이었다.";
  modes.forEach(key => {
    const count = key === "all" ? n : (data.counts[key] || 0);
    const button = htmlNode("button", labels[key] + " " + count, "filter");
    button.type = "button";
    button.dataset.key = key;
    button.addEventListener("click", () => { mode = key; refresh(); });
    el("filters").append(button);
  });
  for (const [name, digest] of Object.entries(data.sources)) {
    const item = htmlNode("li");
    item.append(htmlNode("code", name + " · " + digest));
    el("sourceFiles").append(item);
  }
}
function selectQuery(id) {
  if (!byId.has(id)) return;
  selected = id;
  el("querySelect").value = id;
  for (const button of el("queryList").children) {
    if (button.dataset.id === id) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  }
  renderDetail(byId.get(id));
}
function refresh() {
  const term = el("qidSearch").value.trim();
  const minimum = el("deltaMin").valueAsNumber;
  const maximum = el("deltaMax").valueAsNumber;
  const ordering = el("querySort").value;
  currentList = data.queries.filter(q =>
    (mode === "all" || q.group === mode) && q.id.includes(term) &&
    (Number.isNaN(minimum) || q.delta >= minimum) &&
    (Number.isNaN(maximum) || q.delta <= maximum)
  );
  currentList.sort((a, b) => {
    let d = 0;
    if (ordering === "desc") d = b.delta - a.delta;
    if (ordering === "asc") d = a.delta - b.delta;
    if (ordering === "abs") d = Math.abs(b.delta) - Math.abs(a.delta);
    return d || Number(a.id) - Number(b.id);
  });
  for (const button of el("filters").children) {
    button.setAttribute("aria-pressed", String(button.dataset.key === mode));
  }
  el("matchCount").textContent = "일치 " + currentList.length + " / " + data.queries.length + "개";
  el("querySelect").replaceChildren();
  el("queryList").replaceChildren();
  for (const q of currentList) {
    const option = htmlNode("option", "ID " + q.id + "  ·  " + signed(q.delta));
    option.value = q.id;
    el("querySelect").append(option);
    const button = htmlNode("button", undefined, "queryButton");
    button.type = "button";
    button.dataset.id = q.id;
    button.setAttribute("aria-label", "질의 " + q.id + ", " + labels[q.group] + ", Δ " + signed(q.delta));
    button.append(htmlNode("span", "ID " + q.id), htmlNode("span", signed(q.delta), "mark " + q.group));
    button.addEventListener("click", () => selectQuery(q.id));
    el("queryList").append(button);
  }
  const hasMatches = currentList.length > 0;
  el("detail").hidden = !hasMatches;
  el("empty").hidden = hasMatches;
  el("querySelect").disabled = !hasMatches;
  if (hasMatches) {
    if (!currentList.some(q => q.id === selected)) selected = currentList[0].id;
    selectQuery(selected);
  } else {
    selected = null;
  }
}
function appendDataRow(body, text, values) {
  const row = htmlNode("tr");
  const name = htmlNode("th", text);
  name.scope = "row";
  row.append(name, ...values);
  body.append(row);
}
function renderDetail(q) {
  el("detailTitle").textContent = "질의 ID " + q.id;
  el("deltaPill").className = "pill " + q.group;
  el("deltaPill").textContent = labels[q.group] + "  Δ " + signed(q.delta);
  el("poolInfo").textContent = "전체 관련 문서 " + q.total + "개 중 BM25 후보 20개에 " + q.inPool + "개 포함";
  el("metricRows").replaceChildren();
  ["nDCG@10", "Recall@10"].forEach((name, k) => {
    const diff = q.m[2][k] - q.m[1][k];
    const cells = q.m.map(pair => htmlNode("td", fmt(pair[k])));
    cells.push(htmlNode("td", signed(diff), color(diff)));
    appendDataRow(el("metricRows"), name, cells);
  });
  renderDocs(q);
  const time = q.times;
  el("timeRows").replaceChildren();
  [["출력층 중앙값", "head"], ["전체 중앙값", "e2e"], ["전체 1회", "once"]].forEach(([label, key]) => {
    const digits = key === "head" ? 5 : 3;
    const cells = time[key].length ? time[key].map(v => htmlNode("td", fmt(v, digits))) :
      ["A", "B", "C"].map(() => htmlNode("td", "표본 외", "tiny"));
    appendDataRow(el("timeRows"), label, cells);
  });
  const t = data.timing;
  const repeated = time.e2e.length > 0;
  const modelTiming = "전체는 토큰화한 후보 20개를 GPU에 올린 뒤 Qwen 순전파부터 정렬·CPU 순위 반환까지다. 출력층은 마지막 은닉 상태를 미리 구한 뒤의 점수 연산이다.";
  const repeats = "출력층은 회당 " + t.inner + "번을 평균해 " + t.headRepeats + "회 중앙값을 구했다. 전체 중앙값은 사전에 정한 " + t.primary + "개 질의에서만 " + t.e2eRepeats + "회 측정했다.";
  const once = repeated ? "이 질의의 ‘전체 1회’는 위 반복 측정의 첫 회를 다시 표시한다." : "이 질의는 전체 반복 측정의 표본 밖이며, ‘전체 1회’는 별도로 한 번 측정한 값이다.";
  el("timeNote").textContent = [modelTiming, repeats, once].join(" ");
}
function renderDocs(q) {
  if (!q) return;
  const orderBy = el("docSort").value;
  const docs = q.docs.filter(doc => !el("onlyRelevant").checked || doc.rel === 1);
  const move = d => d.r[1] - d.r[2];
  docs.sort((a, b) => {
    if (orderBy === "rise") return move(b) - move(a) || a.r[2] - b.r[2];
    if (orderBy === "fall") return move(a) - move(b) || a.r[2] - b.r[2];
    const i = ["BM25", "B", "C"].indexOf(orderBy);
    return a.r[i] - b.r[i];
  });
  const showScores = el("showScores").checked;
  const tbody = el("docRows");
  tbody.replaceChildren();
  el("docCount").textContent = docs.length + " / " + q.docs.length + "개 문서";
  el("scoreNote").hidden = !showScores;
  for (const doc of docs) {
    const relation = doc.rel === 1 ? ["관련", "rel"] : doc.rel === 0 ? ["비관련", "zero"] : ["미판정", ""];
    const tag = htmlNode("td", undefined, "judgment");
    tag.append(htmlNode("span", relation[0], "tag " + relation[1]));
    const r = doc.r.map(n => htmlNode("td", String(n), n <= 10 ? "top" : ""));
    appendDataRow(tbody, doc.id, [tag, ...r, htmlNode("td", signed(move(doc), 0), color(move(doc)))]);
    if (showScores) {
      const row = htmlNode("tr", undefined, "scores");
      const cell = htmlNode("td");
      cell.colSpan = 6;
      const list = htmlNode("div");
      doc.s.forEach((value, i) => list.append(htmlNode("span", ["BM25", "B", "C"][i] + " " + fmt(value))));
      cell.append(list);
      row.append(cell);
      tbody.append(row);
    }
  }
  if (!docs.length) {
    const row = htmlNode("tr");
    const cell = htmlNode("td", "후보 20개 안에 관련 판정을 받은 문서가 없습니다.", "note");
    cell.colSpan = 6;
    row.append(cell);
    tbody.append(row);
  }
}
function resetSearch() {
  mode = "all";
  el("qidSearch").value = "";
  el("deltaMin").value = "";
  el("deltaMax").value = "";
  el("querySort").value = "id";
  selected = data.queries[0].id;
  refresh();
}
for (const key of ["qidSearch", "deltaMin", "deltaMax"]) el(key).addEventListener("input", refresh);
el("querySort").addEventListener("change", refresh);
el("querySelect").addEventListener("change", () => selectQuery(el("querySelect").value));
for (const key of ["docSort", "onlyRelevant", "showScores"]) {
  el(key).addEventListener("change", () => renderDocs(byId.get(selected)));
}
el("reset").addEventListener("click", resetSearch);
el("resetEmpty").addEventListener("click", resetSearch);
overview();
refresh();
</script>
</body></html>"""


def main():
    data = build_data()
    serialized = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for char, escaped in (("&", r"\u0026"), ("<", r"\u003c"), (">", r"\u003e")):
        serialized = serialized.replace(char, escaped)
    html = PAGE.replace("__PAYLOAD__", serialized)
    OUTPUT.write_bytes(html.encode("utf-8"))
    counts = data["counts"]
    print(f"{OUTPUT.name}: {len(data['queries'])} queries, up={counts['up']}, "
          f"same={counts['same']}, down={counts['down']}; {OUTPUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
