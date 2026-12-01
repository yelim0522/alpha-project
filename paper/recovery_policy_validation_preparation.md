# 복구 비율 후보 3정책·30시드 검증 — 실행 준비

2026-10-14. **사용자 직접 270회 실행·원자료 및 보고서 검산 완료.** 이후 사용자 승인으로 복구 후보 채택.
아래는 실행 당시 고정한 비교군과 절차. 현재 기본 Full은 복구 보완 포함이며, 이 실행기의
`full`은 당시 CPU-only 대조군으로 명시 고정하여 두 정책이 같아지지 않도록 유지함.
원자료 해시 `1af32fff5c879fb9a25e59ffbb6b9f4b8772e1113bc90719badb22ed1cfda635`는 보존.
[분석·채택 기록](recovery_full_adoption.md).

## 비교군

| 표시 | 구현 | 변경 범위 |
|---|---|---|
| `pallas` | PallasAligned | 기존 독립 준비·공통 잔여 복구, 원본 시스템이 아닌 근사 |
| `full` | SharedGrowthFull | 기존 Full 결정 유지 + 모든 CPU 최적화 |
| `recovery` | QueueSplitFull | 같은 CPU 최적화 + 이동 후 복구의 전송/재계산 비율 후보 |

기본 Full/queue-memory에는 사용자 승인으로 **CPU 최적화만** 연결했음.
복구 후보와 이전 `TrafficFull`(준비 시작 시점 선택 후보)은 다르며, 이번 비교에 TrafficFull은 포함하지 않음.
과거 traffic 검증 실행기의 Full은 이전 CPU 구현으로 고정하여 재현 경로를 보존함.

## 고정 설정

- 몰림 인원 8·16·36명, 선행 복구 2명 별도 → 전체 10·18·38명.
- 이전용 메모리 8192 모델 MB. 모델 가중치/상주 서비스 전체 VRAM을 뜻하지 않음.
- 시드 **9801~9830, 조건당 30개**. 지난 실험과 개수는 같고 번호는 새로 선택.
- 3인원 × 3정책 × 30시드 = **270회**.
- Qwen3-32B 기존 비용 계수, 공통 FCFS GPU·공유 통신·메모리 승인 규칙 유지.
- 1초 내 동일 목적지 몰림 1회, 900초 관측, dt=0.0625초. 중간 초기화 없음.
- 같은 인원/시드의 세 정책은 동일 입력. CPU 순서 편향 완화를 위해 정책 실행 순서 교대.
- 복구 후보: 미전송 KV의 10/25/50% 재계산 대체 후보, 예상 전체 전송량 최소 1MB 절감,
  현재 알려진 작업과 미시작 계획의 예상 완료를 늦추지 않는 조건. **미관측 미래까지 실제 비악화를 보장하지 않음**.

## 터미널 명령어

`alpha-project` 폴더에서 실행.

```bash
# 설정만 확인 — 실행하지 않음
python3 scripts/recovery_policy_validation.py

# 전체 270회 실행 / 중단 후 같은 명령으로 재개
caffeinate -i python3 scripts/recovery_policy_validation.py --users all --execute --resume
```

`caffeinate -i`는 명령이 실행되는 동안 유휴 잠자기를 억제함. 노트북 덮개 닫기·전원 종료까지
막는다는 뜻은 아님. 전원 연결·덮개 열림 상태 권장.

나누어 실행할 수도 있음(각각 90회, 같은 결과 폴더 사용):

```bash
caffeinate -i python3 scripts/recovery_policy_validation.py --users 8 --execute --resume
caffeinate -i python3 scripts/recovery_policy_validation.py --users 16 --execute --resume
caffeinate -i python3 scripts/recovery_policy_validation.py --users 36 --execute --resume
```

동시에 여러 터미널에서 실행하지 않음. 동일 결과 폴더는 잠금으로 보호하며 순차 실행을 전제로 CPU를 계측함.
진행 중 코드 수정 금지. 소스가 바뀌면 실행을 중단하거나 새로운 해시 폴더를 사용하므로 기존 완료 기록과 섞지 않음.
완료된 실행은 원자료 체크섬·입력·자원 검증 후 재사용. 중단된 실행 하나는 처음부터 다시 계산함.

## 결과 위치와 지표

실행 시작 시 출력되는 `Results:` 경로 아래:

```text
sim/results/recovery_policy_validation_v1/<소스·설정 해시>/
  manifest.json
  source_snapshots/
  runs/
  reports/
    users_8.csv
    users_16.csv
    users_36.csv
    users_all.csv
    users_all_seeds.csv
    users_all_paired.csv
    users_all_individual_paired.csv
```

- 인원별 90회가 끝나면 해당 보고서 생성. 합본 `users_all.csv`는 전체 270회 완료 후 생성.
- 주요/선행/전체 평균, 시드별 최대의 평균 및 관측 단일 최대, 완료·취소·미완료.
- 전송량, GPU 재계산 토큰, 메모리 승인 보류·예약/실사용 최대·위반.
- CPU/경과시간, 계획 예측·스냅샷 횟수, 복구 추가 예측·선택 횟수.
- 후보−Full, Full−Pallas, 후보−Pallas의 시드별 짝 차이와 95% t 구간.
- 개별 사용자별 대기 차이도 보관해 평균에 가려진 손해 확인. p99는 보고하지 않음.
- 미완료/취소가 있으면 완료된 사용자 평균만으로 우위 판정하지 않으며 해당 짝의 우위 통계를 비활성화.
- CPU는 호스트 시뮬레이터 호출 구간이며 실제 제어기 지연/전력/요금이 아님.

이 실험은 Full의 복구 보완 효과 비교를 포함함. 순수한 시점 조율 효과를 주장하려면 Pallas에도
동일한 복구 보완을 적용하는 추가 통제가 필요. 이번 3정책 결과만으로 효과 전체를 시점 조율에 귀속하지 않음.

## 준비 검증

- [x] 기본 Full CPU-only 연결, 복구 후보 분리
- [x] 270개 고유 작업·동일 설정·시드별 정책 순서 교대 확인
- [x] 실제 시뮬레이터/입력 생성 모의 처리로 저장·재개·오염 검출·짝 비교·CSV 검사
- [x] 관련 준비/연결 검사 32개 통과, dry-run 확인
- [x] 사용자 실행: 270회
- [x] 완료·자원·사용자별 손익 검산 및 사용자 승인으로 채택
