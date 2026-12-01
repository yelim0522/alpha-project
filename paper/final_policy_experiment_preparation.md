# Q-MAC 논문용 3개 정책 · 50시드 최종 평가 준비

2026-10-14 갱신 · **사용자 900회 실행·원자료/보고서 검산 완료.** 16,800건 완료, 취소/미완료/메모리 위반 0.
결과 해시 `6f50f0c12092c515965a5f3c32959b5811e4bec765f2c1ba6fb5315a49f12a50`의 자료는 보존.
아래 표는 이 실험 당시 고정한 구현. 이후 CPU-only `FastRecoveryFull`을 별도로 검증하므로
새 명령 실행은 다른 소스 해시를 사용함. 기존 900회 CPU 측정값은 수정하지 않음.
[후속 CPU 최적화](qmac_cpu_optimization.md).

정식 명칭은 **Q-MAC (Queue- and Memory-Aware Migration Coordination)**,
국문 **대기열·메모리 인지형 마이그레이션 조율**. 내부 실행 키 `full`, 구현 클래스 `RecoveryFull`,
이전 원자료 호환용 `policy_name=queue-memory-v1`은 유지하며 결과 표시명은 Q-MAC을 사용함.
이는 현재 연구에서 정한 이름이며 기존 논문의 이름이나 독창성 검증을 뜻하지 않음.
[채택·CPU 동등성 검증](recovery_full_adoption.md).

이번에는 CPU-only 변경이 아니라 복구 비율 변경을 포함하므로 **별도 최종 정책 평가**를 진행함.
기존 결과는 `sim/results/final_policy_evaluation_v1/52a12ffcc31cdd1dfa16fde3d28ff07e2a1de1b7f465c3ce5dca9250e953cae1/`에 유지.
새 결과는 `final_policy_evaluation_v2`에 저장하며 과거 실행과 재사용·합산하지 않음.

준비 당시 이력: ctHO [재검토](ctho_recheck.md) 이후 기존 반응형 혼합 복구를 **Reactive-hybrid**로 명확히 표시하고 실행 보류를 해제함. 원본 ctHO와 ctHO-inspired 공동 최적화는 이번 실험에 포함하지 않음. 당시에는 정책 실행 로직을 변경하지 않고 표시명·명세만 정정했음. 새 소스/명세 해시로 결과가 분리되어 과거 기록을 덮어쓰거나 합산하지 않음.

## 1. 고정한 구성

| 항목 | 설정 |
|---|---|
| 정책 | Reactive-hybrid / Pallas-approx / Q-MAC |
| 구현 | `ReactiveHybrid` / `PallasAligned` / `RecoveryFull` |
| Q-MAC 버전 | `queue-recovery-split-shared-snapshot-v1`; 복구 비율 보완·CPU 최적화 포함, 재계획/TrafficFull 제외 |
| 몰림 인원 | 4·8·12·16·24·36명, 같은 목적지로 1초 내 이동 |
| 선행 복구 | 별도 2명. 전체 인원은 몰림 인원 + 2 |
| 이전용 메모리 | 8192 모델 MB 고정; GPU 전체 메모리·실세계 표준 예산을 뜻하지 않음 |
| 새 평가 시드 | 10001~10050, 50개. 기존 9101~9150 대신 미사용 번호로 교체; 같은 인원·시드 입력 공통 적용 |
| 모델·비용 | 기존 Qwen3-32B 비용 계약 유지; GPU FCFS·공유 통신·공통 활성화·공통 메모리 승인 |
| 시간 간격 | 0.0625초 |
| 관찰 | 시드당 몰림 1회, 공통 900초 모의 시간, 중간 강제 초기화 없음 |
| 실행 수 | 6개 인원 × 50시드 × 3정책 = **900회**, 인원별 150회 |
| 실행 순서 | 시드별 정책 순서 교대. 인원별 각 정책 선두 17/17/16회, 직렬 실행 |

Q-MAC 규칙 고정: 기존 대기열·메모리 기반 준비 시점 선택 + 복구 시 미전송 KV의 10/25/50%를
재계산으로 대체하는 후보 평가. 현재 알려진 작업의 예상 완료를 늦추지 않고 예상 전송량을
1 모델 MB 이상 줄이는 후보를 선택. 미관측 미래 입력에 대한 비악화 보장은 아님.
공통 GPU/통신 예산·메모리 승인/예약은 유지. 실행 중 목적함수·임계값·후보 수 변경 금지.

`reactive`는 기존 `ReactiveHybrid`의 실행 키임. 사용자별 분할을 정하는 반응형 기준이며 **ctHO 공동 최적화 재현이 아님**. 호환성을 위해 실행별 원자료의 내부 `policy_name=ctho-approx`는 남기되 manifest의 `baseline_contract`로 의미를 명시함. 최종 표·그래프에는 `Reactive-hybrid`로 표기함. 별도의 네 번째 Reactive 정책은 없음. 단순 조기 시작은 기능별 실험에 남기고, EdgeFlow-approx·SYMPHONY-inspired 점검 결과는 별도로 보존함.

50은 통계적 충분성을 보장하는 마법의 수가 아니라 정밀도와 실행 비용 사이의 사전 선택임. 기존 30시드 결과와 달리 이번에는 **최근 외부 비교군 파일럿의 1회 몰림·충분한 종료 관찰 방식**을 유지함. 과거 60초마다 초기화한 3에피소드 결과와 합산하거나 수치 차이를 알고리즘 변경 효과로 해석하지 않음.

900초는 현실 실행시간이 아니라 시뮬레이션 관찰 길이임. 모든 이전이 완료되는지는 실행 후 별도 검사. 미완료가 있으면 기록을 보존하고 `REVIEW`로 표시하며, 해당 비교의 성능 결론은 보류함. 유리한 정책만 관찰 길이를 변경하지 않음.

## 2. 실행 명령

현재 폴더가 `alpha-project`인 터미널에서:

```bash
# 설정만 확인: 시뮬레이션·결과 파일 생성 없음
python3 scripts/final_policy_experiment.py

# 전체 900회 실행. Mac이 유휴 상태가 되어도 잠들지 않도록 요청
caffeinate -i python3 -u scripts/final_policy_experiment.py --execute --resume
```

전원을 연결하고 덮개를 열어둠. `caffeinate`가 덮개 닫기·강제 종료·전원 차단까지 막는 것은 아님. 같은 실험을 여러 터미널에서 동시에 실행하지 않음.

중단했다면 **같은 Python 환경·소스 상태에서** 다음 명령으로 재개:

```bash
caffeinate -i python3 -u scripts/final_policy_experiment.py --execute --resume
```

완료된 실행은 체크섬·설정·입력·자원 장부를 확인한 뒤 재사용. 멈춘 1회는 처음부터 다시 실행하며 그 안의 중간 시점부터 복원하지는 않음. `--resume`을 생략해도 동일 결과는 자동 재사용. 재개 시 원자료 검증에 시간이 들 수 있으며 25개 검증마다/30초마다 진행 메시지 출력.

인원별로 나눠 돌릴 수도 있음. **하나가 끝난 후 다음을 실행**:

```bash
caffeinate -i python3 -u scripts/final_policy_experiment.py --users 4 --execute
caffeinate -i python3 -u scripts/final_policy_experiment.py --users 8 --execute
caffeinate -i python3 -u scripts/final_policy_experiment.py --users 12 --execute
caffeinate -i python3 -u scripts/final_policy_experiment.py --users 16 --execute
caffeinate -i python3 -u scripts/final_policy_experiment.py --users 24 --execute
caffeinate -i python3 -u scripts/final_policy_experiment.py --users 36 --execute
```

실행 도중 `sim/*.py`나 관련 실행 파일을 수정하지 않음. 소스·Python 버전·설정이 바뀌면 다른 실험 식별자로 저장되어 과거 결과를 섞지 않음. 예전 결과 폴더에 새 결과를 덮어쓰지 않음.

## 3. 결과 위치와 지표

실행 시작 시 출력하는 `Results:`가 정확한 폴더 경로임:

준비 완료 시점의 실제 결과 폴더(소스/설정/Python 버전 변경 시 해시 변경):

```text
sim/results/final_policy_evaluation_v2/6f50f0c12092c515965a5f3c32959b5811e4bec765f2c1ba6fb5315a49f12a50/
```

```text
alpha-project/sim/results/final_policy_evaluation_v2/<코드·설정 해시>/
  manifest.json                   고정 설정·소스 해시·통계 규칙
  source_snapshots/                원본 소스 보관
  runs/                           실행별 원자료·공유 자원 장부·메모리 사건
  reports/
    users_4.csv                   4명 150회 완료 후 생성 (다른 인원도 동일)
    users_all.csv                 900회 완료 후 전체 요약
    users_all_seeds.csv            시드별 지표
    users_all_paired.csv           Q-MAC − Reactive-hybrid / Q-MAC − Pallas 짝 차이
    users_all_individual_paired.csv 사용자별 대기 증가·감소 확인용 짝 차이
    users_all.json                완료 여부·품질 검사 상태
```

- 주요 사용자 / 선행 복구 2명 / 전체의 평균 대기, 시드별 최대 대기의 평균, 전체 관측 최대를 분리함.
- 평균·최대 평균의 시드 간 95% t 신뢰구간(df=49), 같은 시드의 정책 차이에 대한 95% t 신뢰구간 제공. **반복 단위는 시드**이며 사용자 수나 사건 수를 독립 반복 수로 세지 않음.
- 짝 차이 키 `full-minus-*`는 Q-MAC − 비교군이므로 음수일 때 Q-MAC의 대기가 더 짧음. 각 조건별 구간이며 다중 비교 보정은 하지 않았음. 모든 조건 동시 우위의 통계적 보장으로 표현하지 않음.
- 완료·취소·미완료 수, 검열 대기, 전송량, 메모리 보류 시도·예약/실사용 최대·위반, 실행시간 보관. 보류 시도는 영향받은 고유 사용자 수가 아님.
- 실제 서비스된 GPU 재계산 토큰, 복구 후보 예측/선택 횟수, 시뮬레이터 호출 구간 CPU/벽시계 시간을 별도 저장.
  입력 생성·저장은 CPU 계측에서 제외하며 실제 사용자 대기에는 계산 시간을 더하지 않음.
  CPU 시간은 실제 제어기 응답 지연·전력·요금과 다름. 사용자별 보고서의 사건을 독립 통계 표본으로 세지 않음.
- 미완료·취소가 있는 정책은 완료 사건만의 평균을 기술적으로 남기되 해당 신뢰구간·짝 차이 주장은 막음. 완료 검사를 통과해도 `performance_claim_validated`는 해석 전까지 false임.
- p99는 요약 표에 넣지 않음. 관측 최대는 이론적 최악 지연 보장이 아님.
- 모든 실행의 대형 원자료를 한꺼번에 메모리에 올리지 않음. 디스크에는 실행별 원자료를 보존하므로 수 GB의 공간이 필요할 수 있음.

## 4. 해석 범위 및 다음 단계

- 자체 시뮬레이터의 근사 비교이며 Pallas 원본 시스템 재현이 아님. Reactive-hybrid는 ctHO 논문 알고리즘의 비교 결과로 인용하지 않음.
- 이동 예측은 일정 속도에 기반한 정확한 힌트이며, 상주 디코딩의 GPU 경합·실제 장비 비용 보정은 포함하지 않음. 세부 비용 가정은 [비용 계약](external_model_cost_contract.md) 참조.
- 0.0625초 간격·900초 관찰 길이가 수렴 검증을 대신하지 않음. 이후 필요 시 별도 민감도 실험으로 확인.
- 인원 수만으로 ‘메모리에 꼭 맞음/초과’를 단정하지 않음. 실제 예약·승인 대기 지표로 설명함.
- 알고리즘·목표 지표·시드 수를 실행 전에 고정. 결과를 보고 유리한 인원·시드만 선택하거나 유의해질 때까지 반복 수를 늘리지 않음.
- 정책 비교로 전체 성능을, 별도의 기능별 비교로 개선 원인을 설명. 이번 준비에서 기능별 실험은 실행하지 않음.
- 현재 Pallas에는 Q-MAC의 복구 비율 보완이 없음. 이번 결과는 **시스템 전체 정책 비교**이며,
  모든 개선을 순수한 시점 조율 효과로 해석하지 않음. 같은 복구 보완을 적용한 Pallas 통제는 후속 기능별 비교로 분리.

진행 상태:

- [x] 3정책·6인원·50시드 900회 구성 및 기존 비용 계약 연결
- [x] 자동 재개·원자료 무결성·동시 실행 차단·메모리 절약형 집계 준비
- [x] 관련 준비 검사 47개 통과: 정책/시드/명칭 고정, CPU 계측, 보고서·사용자별 짝, 중단 재개·무결성·오염 차단 (시뮬레이터 호출 모의 대체)
- [x] 기본 명령의 dry-run 점검: 시뮬레이션·결과 파일 생성 없음
- [x] ctHO 재검토 후 Reactive-hybrid로 비교군 범위 재확정, 명칭/명세 정정 및 실행 보류 해제
- [x] 사용자 본 실험 실행 (900회)
- [x] 완료/자원 검사·짝 비교·한계 분석
- [ ] 최종 표·그림·논문 갱신
