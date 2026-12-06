# Qwen 문서 재순위화를 위한 단일 점수 출력층

BM25가 질의마다 찾아 놓은 20개 문서를 Qwen2.5-1.5B-Instruct로 다시 정렬한다. 같은 프롬프트를 읽은 Qwen이 문서마다 마지막 은닉 벡터 하나를 만든 뒤, **관련성을 뜻하는 `yes`와 `no`의 점수 차이를 얼마나 적은 연산으로 구할 수 있는지** 시험했다. 세 조건은 같은 인코딩 결과를 계산하도록 설계했고, 변경한 부분은 언어모델의 마지막 출력층이다.

[한국어 논문 PDF · A4 2쪽](paper/latex/main.pdf) · [LaTeX 원고와 컴파일 안내](paper/latex/README.md) · [두 행 출력층 보완 실험](paper/controls/README.md) · [주 실험 결과 CSV](results/summary.csv) · [대응 95% 구간](results/contrasts.csv)

[질의별 탐색적 데이터 분석(EDA)](eda/README.md) · [발표용 그림 PDF](eda/qwen_eda.pdf) · [질의별 비교 뷰어](eda/query_explorer.html)

같은 RTX 3090에서 두 행만 계산하는 D를 추가해 A와 B를 다시 측정했다. 두 세션 모두에서 B는 원본의 문서 순위를 보존하고 출력층 시간을 단축했다. 전체 재정렬 시간의 B−A 차이는 첫 세션 −2.533 ms, 두 번째 세션 +0.317 ms(대응 95% 구간 −2.277~+1.845 ms)였다. 전체 시간 절감은 두 번째 세션에서 재현되지 않았다. [보완 세션 원자료](paper/controls/measured/summary.json)

## 첫 세션 결과

| 조건 | nDCG@10 ↑ | Recall@10 ↑ | 출력층 p50 (ms) ↓ | 후보 20개 전체 재순위 p50 (ms) ↓ |
|---|---:|---:|---:|---:|
| BM25 후보 순서 | 0.37148 | 0.42333 | — | — |
| A · 원본 Qwen 출력층 | 0.38560 | 0.43442 | 1.45897 | 913.078 |
| B · 소문자 단일 점수 | 0.38560 | 0.43442 | 0.03907 | 910.545 |
| C · 개발에서 선택한 대문자 단일 점수 | 0.39156 | 0.44249 | 0.03927 | 912.094 |

**순위를 그대로 보존하면서 시간이 가장 짧았던 구성은 B였다.** 테스트 62개 질의 모두에서 20개 문서의 순서가 A와 B 사이에 일치했다. FP32 점수의 최대 절대 차이는 0.00003290이었다. 출력층은 약 37.3배 빨라졌고, 전체 재순위 시간은 2.533ms(0.28%) 줄었다. 전체 시간 차이의 질의 단위 대응 95% 구간은 −4.340~−1.210ms였다. 후보 20개의 트랜스포머 계산은 그대로 수행하므로 출력층 단축률이 그대로 전체 시간에 적용되지는 않는다.

C는 개발 질의에서 `α=1`을 선택해 대문자 `Yes/No`만 사용했다. A와 비교해 전체 p50은 0.984ms 짧고 nDCG@10은 0.00596 높았다. B와 비교하면 상위 순위 품질이 오른 질의는 9개, 같은 질의는 46개, 내려간 질의는 7개였다. C−B의 nDCG 차이의 95% 구간은 −0.00829~+0.02183으로 다른 질의에서의 품질 향상은 불확실하다. 예를 들어 질의 30에서 관련 문서 466은 11위에서 10위로 올랐고, 질의 12의 관련 문서 86은 2위에서 3위로 내려갔다.

품질과 출력층 단독 시간은 테스트 질의 전부인 62개에서 비교했다. 위 표의 **전체 재순위 시간**은 고정 해시로 미리 골라 둔 16개 질의에서 각 조건을 6번씩 측정한 결과다. 표의 p50은 각 질의의 반복 중앙값을 구한 뒤 질의 사이에서 계산한 중앙값이다. 62개 질의에 대해 각 조건을 한 번씩 측정한 보조 결과는 별도 CSV에 담았다. 모든 단계에서 판정 문서가 없는 후보 목록도 평가 분모에 유지했다.

![테스트 검색 품질과 RTX 3090에서 측정한 전체 재순위 시간 및 출력층 시간](figures/time_quality.png)

## 어떤 연산을 바꿨는가

| 조건 | 마지막 토큰의 은닉 벡터 `h`로 하는 계산 | 검증 목적 |
|---|---|---|
| A · 전체 어휘 | 151,936개 출력 점수를 계산하고 `yes` 점수에서 `no` 점수를 뺀다. | Qwen 원본 출력층 기준 |
| B · 단일 점수 | `w_lower = W[yes] − W[no]`를 한 번 만들고 문서마다 `h · w_lower`를 계산한다. | 같은 순위를 더 빠르게 구하는지 확인 |
| C · 두 표기 반영 | `w_upper = W[Yes] − W[No]`를 구하고 `(1−α) w_lower + α w_upper`를 미리 합친다. 문서당 내적은 한 번이다. | B의 출력 연산량에서 대소문자 표현을 함께 쓰면 검색 품질이 달라지는지 확인 |

`W`는 사전학습된 LM Head의 가중치이고 은닉 벡터는 1,536차원이다. A와 B의 수식은 실수 연산에서 같다. GPU에서 덧셈 순서가 달라 생기는 반올림 차이는 실제 점수와 문서 순위를 대조해 검산한다. C의 혼합 비율은 개발 질의에서만 선택한다. 이 출력층은 `yes/no`로 관련성을 판별하는 과제에 사용한다. 배경이 되는 수업 내용은 트랜스포머가 마지막 은닉 벡터에 선형층을 적용하여 다음 토큰 점수를 구하는 과정이다.

![원본 출력층과 두 수정 출력층의 흐름](figures/head_logic.png)

## 평가 자료

Cranfield 항공공학 문서 중 원래 ID 1–500과 파일 순서상 처음 126개 질의를 대상으로 삼았다. 해당 문서들에 관련 문서가 있는 93개 질의를 개발 31개와 테스트 62개로 나눈 기존 분할을 유지했다. 질의별 BM25 상위 20개를 모든 조건에서 같은 순서로 공급한다. 총 1,860개 질의–문서 쌍이다. 사람의 관련성 판정은 이진 지표로 사용했다. 테스트 질의 중 14개는 BM25가 가져온 20개에 양성 판정 문서가 없어 재정렬해도 nDCG@10이 0이다. 이 14개도 모든 조건의 분모에 포함한다. 이 후보 집합에서 가능한 테스트 평균 nDCG@10의 상한은 0.57546이다. [후보 생성과 데이터 출처](data/README.md)

## 선행 구현과 비교 범위

Qwen3-Reranker의 공식 예제는 마지막 위치의 `yes/no` 점수로 문서 관련성을 구한다. vLLM은 두 출력 가중치 행의 차이를 단일 분류 벡터로 변환하는 예제를 제공한다. 이 실험은 해당 계산을 일반 지시 모델인 Qwen2.5에 적용해 전체 재순위 시간을 측정하고, 두 가지 표기에서 얻은 점수를 결합하는 조건을 함께 비교한다. [Qwen2.5 모델 카드](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Qwen3 재순위 모델](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) · [vLLM 단일 점수 변환](https://docs.vllm.ai/en/v0.14.0/examples/pooling/score/)

## 실험 재현

**원문·모델·GPU 없이 결과를 검산하려면** Python 표준 라이브러리로 다음을 실행한다. 압축된 숫자 자료에는 실제 GPU에서 얻은 후보 점수, 후보 순서, 관련성 판정이 들어 있다. 각 질의의 순위를 다시 계산하고, 개발 단계에서 선택한 가중치와 테스트 지표를 복원한다.

```bash
python scripts/replay_offline.py replay --output runs/offline
```

**GPU에서 모델 추론까지 다시 실행하려면** CUDA를 지원하는 PyTorch 환경을 사용한다. 기록된 조합은 RTX 3090 24 GiB, PyTorch 2.7.1+cu118, Transformers 5.20.2다. 아래 설치 예는 CUDA 11.8용 PyTorch 빌드를 먼저 설치한다. 그 뒤 같은 가상환경에서 나머지 패키지를 설치한다.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
hf download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
python scripts/prepare_candidates.py
```

체크포인트 다운로드와 데이터 준비에는 인터넷 또는 원문 사본이 필요하다. 준비가 끝나면 추론은 로컬에서 실행한다. 모델 리비전, 평가 후보, 가중치 선택 규칙, 무작위화 시드, 측정 반복 수는 [프로토콜](configs/protocol.json)에 있다. `data/README.md`는 공개 미러에서 입력을 재생성하는 방법과 검증용 SHA-256을 제공한다.

```bash
python scripts/run_study.py all --out runs/my-run/results
python scripts/audit_results.py --results runs/my-run/results --output runs/my-run/audit.json
```

`run_study.py`는 개발 평가·설정 고정·테스트 채점·시간 측정을 순차 실행한다. 기록된 결과는 `results/`, 새 실행은 `runs/`에 둔다. 체크포인트가 Hugging Face 기본 캐시 외부에 있으면 `--model-path`로 고정 버전의 로컬 폴더를 지정한다. 시간을 비교할 때에는 토큰화한 후보 20개를 GPU에 미리 올린 뒤, 매 조건에서 28개 트랜스포머 층의 순전파부터 출력 계산·안정 정렬·CPU로 순위 반환까지 실행한다. 첫 단계 BM25 검색, 디스크 입출력과 CPU 토큰화는 이 범위에서 제외한다. 출력층 단독 시간은 같은 은닉 벡터에서 점수 계산만 계측한 값이다.

## 결과 파일 읽기

| 파일 | 기록한 내용 |
|---|---|
| `results/dev_grid.csv`, `results/selection.json` | 개발 질의 31개의 α별 성능과 테스트 전 선택값 |
| `results/test_scores.csv`, `results/rankings.tsv`, `results/per_query.csv` | 실제 GPU 점수 1,240쌍, 네 조건의 전체 후보 순위와 질의별 품질 |
| `results/summary.csv`, `results/contrasts.csv` | 조건별 nDCG@10, Recall@10, p50·p95와 질의 단위 대응 부트스트랩 95% 구간 |
| `results/timings.csv`, `results/per_query_timing.csv`, `results/supplementary_timings.csv` | 시험 순서·원시 시간, 질의별 중앙값, 별도로 측정한 전 62개 질의의 단발 시간 |
| `results/metadata.json`, `results/token_lengths.csv`, `logs/` | 환경, 입력·출력 SHA-256, 절단 문서 수와 단계별 실제 실행 기록 |
| `results/audit.json`, `results/replay_verification.json` | 공개된 수치의 독립 검산과 원문 없는 순위 재현 검증 |

시간–품질 그림은 `python -m pip install -r figures/requirements.txt` 후 `python scripts/plot_results.py`로 다시 그린다. 전체 자동 검사는 NumPy가 설치된 환경에서 `python -m unittest discover -s tests -v`로 실행한다. 최종 제출 원고는 [LaTeX 원본](paper/latex/main.tex)이며, [초판 원고](paper/report.md)와 [초판 PDF](paper/paper.pdf)에는 최초 세 조건의 실험이 담겨 있다.
