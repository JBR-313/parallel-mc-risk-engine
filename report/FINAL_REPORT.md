# 기말 프로젝트 보고서 — Parallel Monte Carlo를 이용한 주식 포트폴리오 VaR 추정

**수강 과목:** 빅데이터분산처리시스템 (DCCS 410)

**담당 교수:** 강신후 교수님

**제출 일자:** 2026년 12월 16일

**학번/이름:** 2021270646 전재형

**코드와 결과:** <https://github.com/JBR-313/parallel-mc-risk-engine>

## 1. 프로젝트 목표

시가총액 상위 200종목에 1억 원을 나눠 넣으면 2주 동안 최대 얼마를 잃을 수 있는지를 실제 시장 데이터로 계산하는 것이 목표였다. 질문 자체는 간단하지만 실데이터로 답하려면 전 종목 데이터를 모으고 처리하는 일과, 계산량이 큰 시뮬레이션을 빨리 돌리는 일이 둘 다 필요하다. 수업에서 다룬 빅데이터 처리와 병렬 계산을 한 문제에 같이 써 볼 수 있다고 생각해서 이 주제를 골랐다.

세부 목표는 다음과 같다.

1. data.go.kr OpenAPI로 한국거래소 전 종목(KOSPI, KOSDAQ, KONEX)의 일별 시세를 약 4년치 수집하고, 같은 요청이면 같은 데이터가 나오도록 재현 가능하게 만든다.
2. Spark로 log return, 종목별 통계, 상위 200종목의 covariance를 계산한다.
3. 이 covariance로 Monte Carlo 시뮬레이션(correlated GBM)을 돌려 10거래일 VaR와 CVaR를 구하고, 같은 모형으로 European call option 가격도 계산한다.
4. simulator를 serial C, OpenMP, MPI, JAX로 구현해서 결과가 일치하는지 확인하고, speedup과 strong/weak scaling을 측정한다.

## 2. 프로젝트 요약

### 2.1 데이터와 pipeline

| 단계 | 도구 | 내용 | 규모 |
| --- | --- | --- | --- |
| 1. 수집 | Python, data.go.kr OpenAPI (금융위원회 주식시세정보 V2) | 거래일마다 요청 1번으로 전 종목 시세를 받음. thread 4개, gzip cache와 SHA-256 manifest, 연도별 Parquet로 저장 | 2,646,624행, 3,176종목, 937거래일 (2023-01-02 ~ 2026-11-05) |
| 2. 통계 | Spark (PySpark, `local[*]`) | window function(`lag`)으로 log return 계산, 기업행위가 섞인 수익률 제외, 종목별 평균과 변동성 | 수익률 2,643,448개, 2,876종목 |
| 3. Covariance | Spark | 시가총액 상위 200종목을 날짜 기준으로 self-join한 뒤 `groupBy(i, j)`로 합산 | 17,386,500행 → 200×200, 865일 |
| 4. 시뮬레이션 | C (serial, OpenMP, MPI), JAX | correlated GBM, 10 step, 1억 원 동일 비중 | path 1,000,000개, 1회에 곱셈·덧셈 약 2×10¹¹번 |

2·3단계는 노트북에서 22초 걸렸다. API 응답은 날짜별로 gzip cache하고 SHA-256 manifest에 기록해 두었기 때문에, cache로 다시 돌리면 네트워크 요청 없이 31초 만에 같은 데이터가 만들어진다. 사용한 endpoint는 `apis.data.go.kr/1160100/GetStockSecuritiesInfoService_V2/getStockPriceInfo_V2`이다.

API가 주는 가격은 수정주가가 아니라서, 액면분할이 있으면 주가가 폭락한 것처럼 보인다. 그래서 그날 상장주식수가 10% 넘게 바뀌었거나 수익률이 하루 가격제한폭(±30%)을 벗어나면 그 수익률을 뺐다. 각각 2,000건, 597건이 빠졌다.

covariance는 데이터를 한 곳에 모으지 않고 Spark에서 self-join으로 계산했다. (date, i, rᵢ)와 (date, j, rⱼ)를 날짜로 join하고 (i, j)마다 rᵢ·rⱼ를 더하는 방식이다. 200종목이 모두 거래된 865일만 써서 정상적인 sample covariance(positive definite, condition number 약 4,600)가 나오도록 했고, 매번 NumPy로 계산한 값과 비교해 확인했다(상대 오차 10⁻⁸ 이내).

### 2.2 병렬화

path p는 항상 (seed, p)로 정해진 자기 난수열을 쓴다. 어느 thread나 process가 계산하든 path p의 난수가 같으니, 병렬로 돌린 결과는 serial 결과와 정확히 같아야 한다. 이 점을 병렬 구현의 검증에 그대로 이용했다.

- OpenMP: path를 thread에 static으로 나누고, thread마다 accumulator를 따로 두었다가 마지막에 한 번만 합친다.
- MPI: rank 0이 모델을 읽어 `MPI_Bcast`로 보내고, rank마다 path 구간을 나눠 계산한다. 합계는 `MPI_Reduce`로 모은다. VaR는 분위수라서 전체 분포가 필요하므로, path별 손실은 `MPI_Gatherv`로 rank 0에 모은다.
- JAX: path 묶음(chunk)을 `jit`으로 계산한다. 한 step이 (chunk × 200) @ (200 × 200) 행렬곱 하나가 되도록 짰고, XLA가 CPU thread로 나눠 실행한다.

검증은 `sim/validate.py`의 18개 항목으로 했고 실데이터에서 모두 통과했다. option 가격은 Black–Scholes 공식과 1.4 standard error 안에서 맞았고, 1종목 VaR는 닫힌 해와 0.1% 안에서 맞았다. OpenMP(2, 7, 16 thread)와 MPI(2, 3, 8 rank)는 serial과 bit 단위로 같았고, 따로 짠 NumPy·JAX 구현과는 VaR99가 0.7% 안에서 일치했다.

### 2.3 결과

**VaR.** 2026-11-05 기준으로 1억 원을 상위 200종목에 같은 비중으로 넣었을 때의 결과이다(path 100만 개, OpenMP 16 thread로 13.4초).

| 기간: 10거래일 | VaR 95% | CVaR 95% | VaR 99% | CVaR 99% |
| --- | --- | --- | --- | --- |
| 손실 | 650만 원 | 842만 원 | 964만 원 | 1,113만 원 |
| 포트폴리오 대비 | 6.50% | 8.42% | 9.64% | 11.13% |

10거래일 동안 99% 확률로 손실은 964만 원을 넘지 않고, 최악 1% 경우만 보면 평균 1,113만 원을 잃는다.

**Option.** 같은 simulator를 risk-neutral drift(r = 3%로 가정)로 바꿔서 1년 만기 등가격 European call 가격도 계산했다(path 20만 개 × 52 step, 14.4초). 개별 종목 call 200개는 모두 Black–Scholes 값과 3 SE 안에서 맞았고(97%는 2 SE 안), 가격은 평균 주가의 21.8%였다. 200종목 동일 비중 basket call은 11.5%로 개별 종목의 절반 정도였다. 종목 간 평균 상관계수가 0.23 정도라서 basket의 변동성이 훨씬 작기 때문이다.

**Speedup.** 측정 환경은 AMD Ryzen 7 7840HS(8 core / 16 thread), RAM 7.5GB, WSL2이다. strong scaling은 path 10만 개 × 10 step, weak scaling은 worker당 path 1만 개로 쟀고, 각 값은 3번 돌린 중앙값이다. serial C는 11.38초였다.

![구현별 speedup과 scaling efficiency](../results/compare.png)

| 구현 | 1 worker | 8 workers | 16 workers | serial C 대비 speedup (8 / 16) | strong efficiency (8 / 16) | weak efficiency (8 / 16) |
| --- | --- | --- | --- | --- | --- | --- |
| OpenMP (C) | 11.44초 | 1.88초 | 1.37초 | 6.1× / 8.3× | 0.76 / 0.52 | 0.78 / 0.58 |
| MPI (C) | 11.39초 | 1.86초 | 1.31초 | 6.1× / 8.7× | 0.76 / 0.54 | 0.78 / 0.56 |
| JAX, threefry | 6.43초 | 2.89초 | 2.78초 | 3.9× / 4.1× | 0.28 / 0.14 | 0.29 / 0.16 |
| JAX, rbg | 11.25초 | 2.34초 | 1.71초 | 4.9× / 6.6× | 0.60 / 0.41 | 0.61 / 0.43 |

- OpenMP와 MPI는 거의 같은 speedup을 보였다. MPI 통신 시간은 전체의 1%도 안 됐다. path끼리 주고받을 데이터가 없고 마지막에 손실값만 모으기 때문이다.
- worker끼리 기다릴 일이 없는 weak scaling에서도 efficiency가 떨어졌다. 8 worker를 넘으면 physical core 하나를 thread 두 개가 나눠 쓰고(SMT), 16 rank에서는 가장 느린 rank가 가장 빠른 rank보다 16% 정도 오래 걸렸다. 그래서 동기화보다는 하드웨어 쪽 원인으로 보고 있다. 부하가 걸릴 때 노트북 클럭이 내려가는 영향도 있을 수 있는데, 이건 따로 측정하지 못했다.
- 1 core에서는 JAX가 6.4초로 가장 빨랐다. path마다 따로 하던 행렬-벡터 곱을 행렬곱 하나로 바꾼 덕분이다.
- 반대로 JAX는 core를 늘려도 4배 근처에서 멈췄다. 한 step을 profiling해 보니 JAX의 기본 난수 생성기인 threefry가 시간의 80% 정도를 차지했는데, 이 부분은 16 core에서도 1.8배밖에 빨라지지 않았다(행렬곱은 5.6배). Amdahl's law가 그대로 드러난 경우다. 생성기를 rbg로 바꾸면 1 core에서는 1.6배 느려지지만 난수 생성이 7배 가까이 빨라져서, 16 core에서 6.6배까지 올라갔다.

### 2.4 어려웠던 점과 해결

| 문제 | 원인 | 해결 | 결과 |
| --- | --- | --- | --- |
| 승인된 API key가 하루 넘게 SERVICE_KEY_IS_NOT_REGISTERED 에러를 냄 | API가 V2 endpoint로 바뀌어 있었고, 예전 주소는 V2 key를 거부함 | 포털 명세의 요청 주소와 비교해서 V2 주소로 바꿈 | 실데이터 수집 |
| 메모리 부족으로 VSCode가 강제 종료됨 | 자산을 8개에서 200개로 늘린 뒤 NumPy 검증 코드가 7.5GB 노트북에서 8GB 배열을 만듦 | path를 64MB 단위 chunk로 나누고 step도 하나씩 처리 | 최대 메모리 142MB |
| 수집 중 메모리를 4.6GB까지 씀 | 끝난 thread pool future가 하루치 원본 JSON을 끝까지 들고 있었음 | worker 안에서 작은 표로 바꾸고, 끝난 future는 바로 버림 | 1.3GB |
| covariance에 쓸 수 있는 날짜가 937일 중 371일뿐 | 전환사채 전환 같은 작은 주식수 변화까지 액면분할로 처리해서, 한 종목만 걸려도 그날 전체가 빠짐 | 주식수가 10% 넘게 바뀐 날만 기업행위로 판단 | 865일 |
| Spark가 Parquet 파일을 읽지 못함 | pandas가 날짜를 nanosecond timestamp로 저장함 | 날짜를 `date` 타입으로 저장 | 해결 |
| JAX speedup이 4배 근처에서 정체 | 기본 난수 생성기 threefry가 step의 80%를 차지하는데 병렬화가 잘 안 됨 | profiling 후 생성기를 rbg로 바꿈(옵션으로 남김) | 16 core에서 4.1× → 6.6× |

### 2.5 재현 방법

```bash
pip install -r requirements.txt
sudo apt install libopenmpi-dev openmpi-bin
cp .env.example .env                 # data.go.kr 주식시세정보 API key 입력
python ingest/fetch_prices.py        # key 없이 시험할 때는 --synthetic
python spark/stats.py
make -C sim
python sim/validate.py               # 검증 18개
python bench/scaling.py --impl omp   # mpi, jax, jax_rbg도 같은 방식
python bench/compare.py              # results/compare.png, results/summary.md
# option 가격
./build/mc_omp --mode option --paths 200000 --steps 52 --T 1 --r 0.03 --K 1.0
```

benchmark 표와 그래프는 모두 저장소의 `results/` 폴더에 있다.

## 3. 실제 진행 일정

| 날짜 | 계획 | 실제 진행 |
| --- | --- | --- |
| 10/21 | 제안서 제출 | 1쪽 제안서. 이 표의 "계획" 열이 제안서에 적은 일정이다 |
| 11/4 | — | 저장소 구조와 계획 정리 |
| 11/7 | OpenAPI 수집, Spark 통계, Black–Scholes로 검증한 serial simulator | 하루 늦은 11/8에 완료. API key가 아직 안 돼서 같은 형식의 합성 데이터로 먼저 진행 |
| 11/8 | — | Spark를 쓸 만한 규모가 되도록 범위를 8종목에서 전 종목(상위 200종목 포트폴리오)으로 넓힘. OpenMP, MPI 구현과 검증 |
| 11/14 | OpenMP 구현과 benchmark | 11/8에 앞당겨 끝냄 |
| 11/21 | MPI 구현과 benchmark | 11/8에 앞당겨 끝냄 |
| 11/8 | — | JAX 구현과 검증 (계획은 12/5) |
| 11/9 | — | API 문제의 원인이 V2 endpoint 변경임을 찾음. 실데이터(265만 행)로 전체 실행, 모든 구현 benchmark, JAX profiling 후 rbg 옵션 추가 |
| 11/18 | — | GitHub main에 병합 |
| 11/22 | 발표 자료 (계획은 12/5) | 발표 슬라이드 초안 |
| 11/30 | — | 처음 계획과 비교하다가 option 가격 결과가 빠진 것을 발견해 실데이터로 돌려서 추가. 코드 점검 후 수정(API key 노출 방지, 잘못된 key일 때 빨리 실패하도록) |
| 12/8 | 발표 | 10시 세션에서 발표. 한국어 3–4분, 표지와 슬라이드 5장(주제 선정 배경, 핵심 아이디어, 수업 내용 활용, Speedup과 병목 개선, 결론) |
| 12/16 | 최종 보고서 | 이 보고서 |

계획과 비교하면 병렬 구현은 2주 정도 일찍 끝났다. 가장 늦어진 건 실데이터 수집으로, API 문제 때문에 하루를 기다렸다. 그동안은 같은 형식의 합성 데이터로 pipeline을 만들고 테스트했다.

## 4. 결론

OpenAPI로 받은 265만 행의 실제 시세를 Spark로 처리하고, 그 결과로 Monte Carlo VaR를 계산했다. 노트북 한 대에서 OpenMP와 MPI로 8.3~8.7배 빨라졌다.

해 보면서 느낀 점이 몇 가지 있다. Spark의 join과 aggregation을 쓰니 시장 전체 covariance를 22초 안에 구할 수 있었다. path마다 난수열을 고정해 둔 덕분에 병렬 결과를 serial 결과와 그대로 비교해서 확인할 수 있었다. 그리고 core를 더 쓰는 것보다 profiling으로 병목을 찾는 쪽이 효과가 컸다. JAX는 행렬곱으로 바꾸면서 1 core에서는 빨라졌지만, 병렬화가 잘 안 되는 난수 생성 하나가 전체 속도를 막고 있었다.

아쉬운 점은 GBM이 실제 주가의 두꺼운 꼬리나 변동성이 몰리는 현상을 반영하지 못한다는 것이다. historical simulation이나 GARCH 같은 모형으로 바꿔 보는 것, 그리고 노트북 한 대가 아니라 여러 노드에서 MPI scaling을 재 보는 것이 다음에 해 볼 만한 일이다.
