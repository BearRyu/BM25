# Cranfield 고정 후보

Qwen 비교에서는 같은 질의에 같은 문서 20개를 같은 초기 순서로 전달한다. 1차 검색기는 제목과 본문을 함께 사용하는 전체 BM25이며, 후보를 정할 때 Qwen 점수와 정답 라벨은 사용하지 않는다. `frozen_candidates.jsonl`은 질의 ID와 BM25 점수순 문서 ID만 담은 93행 파일이다. `candidate_manifest.json`에는 분할, 후보 범위, 파일별 SHA-256이 있다. `reference_qrels/dev.tsv`와 `reference_qrels/test.tsv`에는 모든 판정의 ID와 이진 등급이, `bm25_scores.tsv`에는 1차 검색의 1,860개 후보쌍 순위와 소수점 아래 12자리까지의 BM25 점수가 담겨 있다. 이 파일들만으로도 질의·문서 원문 없이 후보 순위와 관련성 포함률을 검산할 수 있다.

## 재현

저장소 루트에서 표준 Python 3으로 다음 명령을 실행한다. 정규화한 입력이 이미 있으면 해시를 검사해 재사용한다. 없으면 스크립트가 지정한 공개 교육용 미러에서 원문을 받아 동일한 실험 입력을 재구성한다.

```bash
python scripts/prepare_candidates.py
```

이전 BM25 실험의 정규화된 `corpus.jsonl`, `queries.jsonl`, `qrels/dev.tsv`, `qrels/test.tsv`를 보유하고 있다면 해당 폴더를 지정한다. 이 경로는 인터넷에 연결하지 않고도 사용할 수 있다.

```bash
python scripts/prepare_candidates.py --source /path/to/bm25-title-experiment/data/cranfield
```

원시 미러 파일 `cranfield-data.json`, `cran.qry.xml`, `cranqrel.trec.txt`가 있다면 `python scripts/prepare_cranfield.py --mirror-dir /path/to/mirror`를 먼저 실행한다. 이때 생성한 `data/cranfield/`를 `prepare_candidates.py`가 해시 검증 후 읽는다. 공식 Glasgow 보관 파일을 쓰는 옵션은 `prepare_cranfield.py --glasgow-archive /path/to/cran.tar.gz`이다. 배포처의 변환 차이가 있는 경우 고정된 파일 해시가 일치하는 교육용 미러 버전을 사용해야 이 실험과 같은 순위가 나온다.

### 생성 파일

| `data/generated/` 파일 | 데이터 |
|---|---|
| `corpus.jsonl` | 500개 문서의 `_id`, `title`, `text` |
| `queries.jsonl` | 개발·테스트 질의 93개의 `_id`, `text` |
| `candidates.jsonl` | `qid`, BM25 점수 내림차순의 `doc_ids` 20개 |
| `bm25_scores.tsv` | `qid`, 1부터 시작하는 `rank`, `doc_id`, `bm25_score` |
| `qrels/dev.tsv`, `qrels/test.tsv` | `query-id`, `corpus-id`, 0 또는 1의 `score` |
| `manifest.json` | 입력·후보 해시와 후보 정답 포함률 |

## 부분집합과 후보 생성 규칙

원 컬렉션 1,400개 문서와 225개 질의 중 문서 ID 1–500 및 원 질의 파일 순서의 첫 126개를 사용했다. 판정표의 질의 번호는 질의 파일의 **등장 순번**에 대응한다. 본문 시작에 제목이 반복된 499개 문서에서는 이 중복을 1회 제거했다. ID 471의 빈 문서도 코퍼스 통계에 포함한다. 원 자료의 양수 등급을 1, 나머지 판정을 0으로 변환했다. 문서 범위 제한 후 양성이 없는 질의 33개를 제외하고, 적격 질의 93개를 이전 BM25 실험과 동일한 고정 해시 분할로 개발 31개, 테스트 62개에 배정했다. 이후 **상위 20개 후보에 정답이 없는 질의도 모두 평가**한다.

BM25는 문서 제목과 본문에 같은 가중치를 적용한다. NFKC·casefold 정규화 후 유니코드 문자와 숫자를 토큰으로 만들며 불용어 제거와 어간 추출은 적용하지 않는다. `k1=1.2`, `b=0.75`, 문서 빈도수 기반 `log(1+(N-df+0.5)/(df+0.5))`를 사용하고 반복된 질의어의 기여는 횟수만큼 합산한다. 양수 점수 문서를 내림차순으로 정렬하고 동점은 문자열 문서 ID 오름차순으로 해결한다. 표준 라이브러리로 독립 재구성한 전 질의의 상위 20개는 원 BM25 실험 엔진과 순서까지 일치한다.

| 분할 | 질의 수 | 후보 쌍 | 500개 문서에 대한 판정 수 | 양성 판정 수 | 후보에 포함된 양성 | 양성 후보가 없는 질의 | 질의별 평균 Recall@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 개발 | 31 | 620 | 123 | 116 | 69 | 4 | 0.6159 |
| 테스트 | 62 | 1,240 | 283 | 266 | 128 | 14 | 0.5013 |

테스트에서 128/266(48.12%)은 모든 양성 판정을 합쳐 계산한 비율이다. 표 마지막 열은 각 질의에서 구한 비율을 동일 가중으로 평균한다. 고정 후보의 재정렬은 후보 밖 문서를 복구할 수 없으므로 500개 전체의 양성 판정을 기준으로 결과를 해석한다. 후보 파일 SHA-256은 `404faaacb470f9beb0f860a893cf3b2b48ee54e21f36bb5405492e3ba347f0e3`이다.

- [Glasgow Cranfield 원 컬렉션](https://ir.dcs.gla.ac.uk/resources/test_collections/cran/)
- [실험에 사용한 문서 미러](https://gist.github.com/rightisleft/6ca315741c6bf826e24e1d85817d9c49)
- [질의와 판정 미러](https://github.com/oussbenk/cranfield-trec-dataset)
