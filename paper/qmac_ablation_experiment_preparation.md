# Q-MAC 기능별 50시드 본 실험 준비

2026-10-15 · **사용자 1,250회 실행 및 원자료 검산 완료.** [50시드 결과 분석](qmac_ablation_experiment_results.md).
[75회 예비 결과](qmac_ablation_pilot_results.md) 이후 정책·계수를 변경하지 않고 시드 수를 늘림.

## 고정 구성

| 항목 | 값 |
|---|---|
| 몰림 사용자 | 4·8·12·16·24명 |
| 선행 복구 | 각 조건 별도 2명 |
| 이전용 메모리 | 8192 모델 MB 고정 |
| 정책 | Pallas / 1초 조기 시작 / 대기열 조율 / 대기열+메모리 예측 / 최종 Q-MAC |
| 시드 | 10001~10050, 각 정책·인원당 50개 |
| 총 실행 | 5인원 × 5정책 × 50시드 = **1,250회** |
| 입력 | 시드당 1회 몰림, 900초 모의 관찰, dt=0.0625초 |
| 공통 실행 | 기존 Qwen3-32B 비용 계수, FCFS GPU·공유 링크, 동일 실제 메모리 승인/예약·활성화 |

기능 차이는 [예비 실험의 비교군 정의](qmac_ablation_pilot_preparation.md)와 동일함.
메모리 예측 제외는 계획의 사적 예측에서만 적용하며 실제 메모리 제한은 모든 방식에 적용함.
최종 Q-MAC은 기존 `FastRecoveryFull`을 그대로 사용함. 36명과 재계획 후보는 이번 행렬에 포함하지 않음.

시드 번호는 정책별 최종 평가와 동일하며, 예비 실험의 10001~10003도 포함함.
예비 실험 이후 튜닝하지 않았으므로 동일 입력에서 기능별 비교를 연결할 수 있음.
겹치는 입력을 독립적인 새 재현 표본으로 합산하지 않음.

## 실행 명령

`alpha-project` 루트에서 설정 확인:

```bash
python3 scripts/qmac_ablation_experiment.py
```

정상이면 `1250/1250 runs; 50 paired seeds 10001..10050`과 5개 정책이 표시되고 종료됨.
이 명령만으로는 시뮬레이션·결과 파일이 생성되지 않음.

본 실험 실행:

```bash
caffeinate -i python3 -u scripts/qmac_ablation_experiment.py --execute --resume
```

인원별로 나누려면 아래처럼 실행 가능함. 인원 하나당 250회이며 같은 결과 폴더로 합쳐짐.

```bash
caffeinate -i python3 -u scripts/qmac_ablation_experiment.py --users 24 --execute --resume
```

- 실행 중 약 30초마다 진행 메시지를 출력함.
- 중단하면 코드와 Python 환경을 유지한 상태에서 같은 명령으로 재개함. 저장된 완료 실행은 검증 후 재사용하고 진행 중이던 1회만 다시 실행함.
- 같은 실험을 두 터미널에서 동시에 실행하면 잠금으로 차단함. CPU 비교를 위해 직렬 실행함.
- 정책 순서는 시드마다 순환하며 각 인원에서 각 정책이 각 순번에 10회씩 배치됨.
- Mac은 전원 연결·덮개 열림 상태를 유지함. `caffeinate -i`는 유휴 절전을 방지하지만 덮개 닫힘까지 막지는 않음.
- 900초는 시뮬레이션 관찰 길이이며 실행 1회에 걸리는 실제 시간이 아님.

## 결과 위치

시작 시 `Results:`와 `Combined CSV:`에 전체 경로를 출력함.

```text
sim/results/qmac_ablation_evaluation_v1/<소스·설정 해시>/
  manifest.json
  source_snapshots/
  runs/
  reports/users_4.csv                   해당 인원 250회 완료 시 생성
  reports/users_8.csv
  reports/users_12.csv
  reports/users_16.csv
  reports/users_24.csv
  reports/users_all.csv                 전체 1,250회 완료 후 25행 요약
  reports/users_all_seeds.csv           실행별 지표 1,250행
  reports/users_all_paired.csv          단계별·최종 정책의 짝 차이와 신뢰구간
  reports/users_all_individual_paired.csv  동일 시드·동일 사용자별 대기 차이
  reports/users_all.json                완료·검사 상태
```

준비 환경에서 확인한 해시: `dbfbfda187b8c947bf2624b2d1889d4db0548b0fcb93fdf982b0eabf0c8ac2e8`.
코드·Python 환경에 따라 해시가 바뀔 수 있으므로 실제 실행 로그의 경로를 기준으로 함.

이전 75회나 정책별 평가의 실행을 자동으로 가져오지 않고 이번 본 실험에서 새로 측정함.
이는 CPU 측정을 같은 프로토콜로 모으기 위함이며, 이전 결과 파일은 보존함.
`--resume`은 이 본 실험의 동일한 소스·설정으로 저장한 완료 기록만 재사용함.

## 지표 및 통계

- 주요 사용자·선행 복구·전체: 평균 대기, 시드별 관측 최대의 평균, 전체 관측 최대, 완료/취소/미완료 수.
- 전송량, 서비스된 GPU 작업 토큰, 메모리 승인 보류·예약/실사용 최대·위반, 관찰/검열 대기.
- 시뮬레이터 CPU·벽시계 시간, 계획 예측·캐시·스냅샷 및 복구 조정 판단/채택 횟수.
- 시드별 평균과 표본 표준편차·최소·최대에 **50시드 기준 95% t 신뢰구간(df=49)**을 추가함.
- `early−pallas`, `queue-work−early`, `queue-memory−queue-work`, `full−queue-memory`, `full−pallas`, `full−early`의 동일 시드 짝 차이와 95% t 구간.
- 완료 검사를 통과하지 못한 비교는 짝 추정치·구간을 비워 둠. 신뢰구간은 조건별이며 다중 비교 보정하지 않음.
- 개인별 대기 차이는 상세 진단용이고, 사용자를 서로 독립적인 시드 표본처럼 세지 않음. p99는 출력하지 않음.

완료 및 공통 자원 검사를 먼저 확인하고, 주요 대기·선행 복구 대기·최대/개인 대기·전송/GPU·CPU를 함께 평가함.
`early → queue-work`는 공동 시점 계획 전체의 차이이고, 개별 비용항의 순수 효과로 해석하지 않음.
GPU 작업 증가를 허용해 전송을 줄이는 기능이 있으므로 모든 자원 지표에서 감소를 기대하지 않음.

## 준비 검증

- [x] 1,250개 고유 실행, 5조건, 50시드 및 인원별 균형 순서 확인.
- [x] 예비 실험과 동일한 정책/비용/자원 설정·실행 어댑터 재사용.
- [x] 50시드·짝 차이 신뢰구간, 누락/중복/입력 불일치 거부, 미완료 구간 차단 검사.
- [x] 모의 자료로 인원별 실행/재개·중단 복구·파일 보존·개인별 보고서·소스 변경 차단 검사.
- [x] 본 실험 준비 검사 9개 및 예비 비교군 회귀 검사 12개 통과. 성능 실험은 실행하지 않음.
- [x] 사용자 본 실험 1,250회 실행. 18,500건 완료, 취소/미완료/메모리 위반 0.
- [x] 원자료 및 24개 CSV/6개 JSON 재검산·기능별 분석 완료. 분석 중 새 시뮬레이션은 실행하지 않음.
- [x] 50시드 기능별 컴팩트 그림 작성. [그림 안내](figures/README.md).
- [ ] 50시드 기능별 초안 반영.

```bash
python3 -m unittest discover -s scripts -p 'test_qmac_ablation_experiment.py' -v
```
