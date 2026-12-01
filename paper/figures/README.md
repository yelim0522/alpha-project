# 실험 그림

## Q-MAC 기능별 50시드 — 컴팩트 그림 (2026-10-15)

한 그림의 가로 3개 패널: **주요 사용자 평균 대기 / 선행 복구 2명 평균 대기 / KV 전송량**.
4·8·12·16·24명, 8192 모델 MB, 50시드의 1,250회 결과를 사용함. CPU·개인별/최대 대기는 이 그림에서만 생략하며 [분석 보고서](../qmac_ablation_experiment_results.md)에 남김.

- [PNG](qmac_ablation_compact.png) · [PDF](qmac_ablation_compact.pdf) · [SVG](qmac_ablation_compact.svg)
- [그림 데이터](qmac_ablation_compact_data.csv) · [입력/코드 해시](qmac_ablation_compact_manifest.json)
- 순서: Pallas-approx → 1초 조기 시작 → 대기열 기반 시점 조율 → 메모리 대기 예측 추가 → 복구 비율 조정 추가(Q-MAC).
- 점: 50시드 평균, 오차 막대: 조건별 95% t 신뢰구간(df=49, 다중 비교 미보정). 평균/구간 75개를 시드 원자료와 대조함. 색·선·기호를 함께 구분함.
- 전송량은 주요/선행 작업을 포함한 실행당 네트워크 전송 바이트이며 상주 메모리 크기가 아님. 모든 패널은 낮을수록 좋음.
- 8×3.05인치 벡터 원본. 2단 논문에는 양단 폭 삽입 권장; 한 단 폭으로 과도하게 줄이면 5개 범례가 작아질 수 있음.

권장 캡션: **Q-MAC의 단계별 기능 비교. 동일 목적지 몰림 인원을 변화시키며 주요 사용자 및 선행 복구의 평균 대기와 KV 전송량을 측정하였다. 점은 50시드 평균, 오차 막대는 95% 신뢰구간이다.**

재생성(저장 결과만 읽음, matplotlib 필요):

```sh
python3 scripts/plot_qmac_ablation.py
```

## Q-MAC 최종 평가 (CPU 최적화 버전, 2026-10-14)

동일 목적지 몰림 4·8·12·16·24·36명, 선행 복구 2명, 이전용 8192 모델 MB, 시드 10001~10050의 900회 결과. Reactive-hybrid / Pallas-approx / Q-MAC 비교이며 16,800건이 모두 완료됨. 결과 원본은 `sim/results/final_policy_evaluation_v2/fcd96ebf6ff8b985ff63713d69bd338de744cc77dfadbd6d717bb72314a22723/`.

| 그림 | 내용 | 파일 |
|---|---|---|
| 평균 대기 | 주요 사용자·선행 복구 2명의 평균, Pallas와 Q-MAC의 시드별 짝 차이 | [PNG](qmac_final_wait.png) · [PDF](qmac_final_wait.pdf) · [SVG](qmac_final_wait.svg) |
| 최대 대기 | 각 시드의 관측 최대 대기 평균과 정책 간 차이 | [PNG](qmac_final_maximum.png) · [PDF](qmac_final_maximum.pdf) · [SVG](qmac_final_maximum.svg) |
| 통신·메모리 | 백홀 전송량, 메모리 승인 보류 시도, 목적지 실제 메모리 최대치 차이 | [PNG](qmac_final_resources.png) · [PDF](qmac_final_resources.pdf) · [SVG](qmac_final_resources.svg) |
| CPU 비용 | 최적화 후 3정책 계산시간과 기존 Q-MAC 대비 절감 시간 | [PNG](qmac_final_cpu.png) · [PDF](qmac_final_cpu.pdf) · [SVG](qmac_final_cpu.svg) |
| 16명 대표 조건 | 주요·선행 복구 대기, 백홀 전송량, CPU 비용을 4칸 막대그래프로 비교 | [PNG](qmac_final_16_users.png) · [PDF](qmac_final_16_users.pdf) · [SVG](qmac_final_16_users.svg) |
| 24명 대표 조건 | 위와 동일한 지표와 축의 4칸 막대그래프 | [PNG](qmac_final_24_users.png) · [PDF](qmac_final_24_users.pdf) · [SVG](qmac_final_24_users.svg) |

36명 조건을 제외해 4·8·12·16·24명만 표시한 **별도 그림 4개**도 있다. 원본 6조건 그림과 900회 실험 결과는 그대로 보존했다. 새 그림은 해당 5조건의 750회 결과만 시각화하며, 36명에서의 성능까지 대표하는 그림으로 사용하지 않는다.

| 36명 제외 그림 | 파일 |
|---|---|
| 주요·선행 복구 평균 대기 | [PNG](qmac_final_wait_u4_24.png) · [PDF](qmac_final_wait_u4_24.pdf) · [SVG](qmac_final_wait_u4_24.svg) |
| 주요·선행 복구 관측 최대 대기 | [PNG](qmac_final_maximum_u4_24.png) · [PDF](qmac_final_maximum_u4_24.pdf) · [SVG](qmac_final_maximum_u4_24.svg) |
| 전송량·메모리 승인 | [PNG](qmac_final_resources_u4_24.png) · [PDF](qmac_final_resources_u4_24.pdf) · [SVG](qmac_final_resources_u4_24.svg) |
| 시뮬레이터 CPU 시간 | [PNG](qmac_final_cpu_u4_24.png) · [PDF](qmac_final_cpu_u4_24.pdf) · [SVG](qmac_final_cpu_u4_24.svg) |

전체 정책을 같은 축에서 보여주고, 옆 패널에 **Q-MAC − Pallas**의 대응 시드 차이를 따로 표시했다. 대기·전송량 차이가 음수이면 Q-MAC이 작다. 점은 시드 50개의 평균, 막대는 조건별 95% t 신뢰구간이며 다중 비교 보정은 하지 않았다. 최대 대기는 시드별 관측 최대의 평균으로 p99나 보장된 최악 지연이 아니다. 메모리 보류 시도는 고유 사용자 수가 아니며 해당 패널은 대칭 로그 축을 쓴다. 메모리 최대치 패널은 두 정책의 시드 평균 차이만 보여주며 별도 신뢰구간은 표시하지 않는다. 전송량 감소를 최종 KV 크기나 GPU 메모리 용량 절감으로 해석하지 않는다. CPU는 시뮬레이터 프로세스 시간이며 실제 제어기 응답 지연·에너지 비용이 아니다.

16명·24명 막대그래프는 요청한 두 조건의 상세 보기이며 전체 여섯 조건의 대체가 아니다. 막대는 50시드 평균, 검은 막대는 조건별 95% t 구간, 위 숫자는 평균이다. 파란 글씨는 Q-MAC의 Pallas 대비 변화율이며 모든 패널에서 낮을수록 좋다. 50개 시드를 점으로 전부 표시하면 겹쳐 보이므로 각 시드 점 대신 신뢰구간을 썼다. 계산 비용 증가도 함께 제시한다.

[그림 생성 기록](qmac_final_plot_manifest.json)에 입력 파일·그림 코드의 해시를 저장했다. 다음 명령은 저장된 결과만 읽어 그림을 다시 만든다.

```sh
figure_env=$(mktemp -d /private/tmp/alpha-qmac-figures.XXXXXX)
python3 -m venv "$figure_env/venv"
"$figure_env/venv/bin/python" -m pip install -r sim/requirements-figures.txt
MPLCONFIGDIR="$figure_env/mpl" XDG_CACHE_HOME="$figure_env/cache" \
  "$figure_env/venv/bin/python" scripts/plot_final_qmac_evaluation.py
MPLCONFIGDIR="$figure_env/mpl" XDG_CACHE_HOME="$figure_env/cache" \
  "$figure_env/venv/bin/python" scripts/plot_final_qmac_evaluation.py --exclude-36
```

36명 제외 그림의 입력 해시와 표시 조건은 [별도 생성 기록](qmac_final_plot_u4_24_manifest.json)에 저장했다.

## 조율형 정책 30시드 검증 (2026-10-12)

8192 모델 MB의 이전용 공간, 동일 목적지로 1초 안에 이동하는 4/8/12/16/24/36명, 선행 복구 2명, 시드 5001~5030 × 3에피소드의 완료된 720회 결과다. 모든 40,320건이 완료됐고 취소·미완료·메모리 위반은 0이다.

| 그림 | 용도 | 파일 |
|---|---|---|
| 주 정책 비교 | Pallas 근사·1초 조기 시작·기존 Full의 주요 평균, 회차 최대, 선행 복구 평균, 메모리 보류 | [PNG](coordination_policy_validation.png) · [PDF](coordination_policy_validation.pdf) · [SVG](coordination_policy_validation.svg) |
| 재계획 진단 | 재계획−기존 Full의 주요 평균 차이와 실험 계산시간 증가 | [PNG](coordination_replan_diagnostic.png) · [PDF](coordination_replan_diagnostic.pdf) · [SVG](coordination_replan_diagnostic.svg) |

메인 그림에서는 최종 채택 대상이 아닌 재계획 후보를 제외했다. 재계획 실험을 숨기지 않기 위해 별도 진단 그림에 30시드 짝 비교와 계산 비용을 모두 보존했다. 모든 주요 평균 차이의 조건별 95% 구간이 0을 포함하고 계산 시간은 증가하므로, 기존 Full을 제안 정책으로 유지한다.

- 점: 30개 시드의 평균. 오차 막대: 시드 간 95% t 신뢰구간(df=29, 다중 비교 미보정).
- 시드당 60초 회차 3개를 먼저 집계했다. 회차 3개를 독립 표본으로 세지 않았다.
- 회차 최대 평균은 회차마다 가장 큰 대기를 구한 뒤 평균한 값이며 p99·전체 절대 최대와 다르다.
- 패널 (d)는 값 범위가 커 로그 축을 사용한다.
- 재계획 그림의 계산 시간은 실험 측 계획 계산 비용이며 시뮬레이션 대기에는 가산되지 않았다.
- 그림 대응 자료: [주 정책 CSV](coordination_policy_validation_data.csv), [재계획 CSV](coordination_replan_diagnostic_data.csv), [검증 기록](coordination_policy_validation_manifest.json).
- 상세 결과와 채택 판단: [30시드 결과 보고서](../burst_policy_validation_results.md).

재생성은 저장소 루트에서 아래처럼 수행한다. 시뮬레이션은 다시 실행하지 않는다.

```sh
figure_env=$(mktemp -d /private/tmp/alpha-policy-figures.XXXXXX)
python3 -m venv "$figure_env/venv"
"$figure_env/venv/bin/python" -m pip install -r sim/requirements-figures.txt
MPLCONFIGDIR="$figure_env/mpl" XDG_CACHE_HOME="$figure_env/cache" \
  "$figure_env/venv/bin/python" scripts/plot_burst_policy_validation.py
python3 -m unittest discover -s scripts -p 'test_plot_burst_policy_validation.py'
```

## 턴 경계 검증 그림

**2026-10-07 상태: 두 그림 모두 수정 전 모델의 기록이며, 최종 우위 주장·제출 근거로 사용 보류.** GPU 복구 인원 누락뿐 아니라 지속 복구/준비의 공통 예산 부재와 턴 경계의 메모리 처리 차이를 작은 입력에서 확인했음. 단순 재그리기로 해결되지 않으며 공통 실행기 검증 후 재실험 필요. [공통 자원 점검](../common_resource_audit.md). 기존 이미지와 원자료는 변경하지 않음.

초안 v0.11 §5-9에 사용한 그림이다. 새 실험을 실행하거나 원자료를 수정하지 않고, 저장된 84회 결과를 다시 집계했다.

2026-09-27 예약 모드 구현 이후의 작업본은 원본 코드 해시와 다르다. 아래 재생성 명령은 **과거 실험 스냅샷에서** 실행해야 한다. 저장된 그림·원자료는 그대로 유지하며 새 예약 모드의 결과로 해석하지 않는다.

| 그림 | 확인할 내용 | 파일 |
|---|---|---|
| 1. 주요 조건 | 네 정책의 응답 대기 평균·p99, 추가 완료 시간 p99, 완료 응답 수 | [PNG](turn_boundary_main.png) · [PDF](turn_boundary_main.pdf) · [SVG](turn_boundary_main.svg) |
| 2. 민감도 | 7조건의 조율형/턴 경계 p99와 대응 시드별 완료량 비율 | [PNG](turn_boundary_robustness.png) · [PDF](turn_boundary_robustness.pdf) · [SVG](turn_boundary_robustness.svg) |

PNG는 문서 미리보기, PDF/SVG는 논문·발표용 벡터 그림이다. 그림 1과 2의 한국어 설명은 [초안](../draft.md)의 캡션을 따른다. 축과 범례는 글꼴 호환성을 위해 영어로 작성했다.

## 자료와 통계

- 입력: `sim/turn_validation_v09_seeds.csv`, `_summary.csv`, `_manifest.json`. 사용자 192명, 600초, 시드 0·1·2, 4정책 × 7조건이다.
- 막대/큰 점은 **시드별 통계의 평균**, 작은 점은 개별 시드이다. 그림 2의 오차 막대는 **표본 표준편차**이며 신뢰구간이 아니다. p99도 시드별 p99의 평균이며 응답을 합친 p99나 최악 사용자 지표가 아니다.
- 그림 2의 비율은 같은 시드의 `턴 경계 완료량 / 조율형 완료량`을 구한 뒤 평균한다. 본문의 11.02%는 `1 − 두 정책의 시드 평균 완료량 비율`이다. 두 계산을 구분한다. 대응 값은 [CSV](turn_boundary_paired.csv)에 저장했다.
- 지연 통계는 완전히 관측한 완료 응답만 포함한다. 작업 완료 수와 검열 표본이 정책별로 달라 동일 작업 집합의 지연 비교가 아니다. [상세 보고서](../turn_boundary_validation.md)의 미완료·관측 대기를 함께 본다.
- 추가 완료 시간은 `요청부터 마지막 토큰까지 시간 − 출력 토큰 수 / 기본 생성 속도`다. 첫 토큰 지연과 다르다.
- 실측은 Azure **응답 길이 주변 분포**에 한정된다. 생각 시간은 합성이며 실제 대화 재생이 아니다. 생성 예산 240 token/s는 미보정이고, 0.25초 조건은 이동·예측 격자도 바뀐다.

## 재현

저장소 루트에서 실행한다. 시뮬레이터의 표준 라이브러리 환경과 분리한 임시 가상환경을 쓴다.

```sh
figure_env=$(mktemp -d /private/tmp/alpha-figures.XXXXXX)
python3 -m venv "$figure_env/venv"
"$figure_env/venv/bin/python" -m pip install -r sim/requirements-figures.txt
MPLCONFIGDIR="$figure_env/mpl" XDG_CACHE_HOME="$figure_env/cache" \
  "$figure_env/venv/bin/python" sim/plot_turn_validation.py
python3 -m unittest discover -s sim -v
```

출력은 이 디렉터리의 생성 파일들을 갱신한다. 다른 곳에 저장하려면 `--output-dir /원하는/경로`를 사용한다. 시뮬레이션 재실행은 필요 없다. Python 3.9 이상과 matplotlib 3.9.4를 사용했다.

그리기 전에 전체 조건·시드 조합, 중복/누락, 유한한 비음수 지표, 대기 회계, **모든 요약 열의 평균·표준편차**, 실험 당시 코드·작업 자료 해시를 검사한다. 코드 해시가 달라지면 과거 결과를 현재 코드의 결과처럼 그리지 않도록 중단한다. 이 경우 과거 실험 버전에서 재현하거나 변경된 코드로 별도 실험을 수행해야 한다. 검증 기록·입력 해시·그림 코드 해시는 [그림 생성 기록](turn_boundary_plot_manifest.json)에 있다.

## 제출 전 남은 점검

이 그림은 시뮬레이션 결과 정리이며 실제 시스템 우월성의 증거가 아니다. 생각 시간·GPU 실행·전체 VRAM의 검증, 이전 경로별 자원 모델 차이, 제출처 형식과 참고문헌 원문 대조는 여전히 남아 있다. 기존 §5-3–5-8 수치를 이번에 모두 재실행한 것은 아니다.
