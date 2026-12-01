# 외부 5개 정책 점검 실험 준비

2026-10-13 · **실행기·준비 검사 완료, 실제 30회 실험은 사용자 실행 예정**

## 1. 조건

| 항목 | 고정값 |
|---|---|
| 정책 | ReactiveHybrid·EdgeFlow-approx·Pallas-aligned·SYMPHONY-inspired·기존 Full |
| 주요 사용자 | 같은 목적지에 1초 이내 도착하는 8명 / 16명 |
| 선행 복구 | 별도 2명. 총 사용자는 10명 / 18명 |
| 이전용 메모리 | 서버당 8192 model MB. 전체 GPU 용량 아님 |
| 모델 | Qwen3-32B, BF16, 압축 없음 |
| 시드 | **8201·8202·8203**, 정책 간 동일 입력 |
| 실행 수 | **2개 인원 × 3개 시드 × 5개 정책 = 30회** |
| 시간 간격 | 0.0625초 |
| 관찰 시간 | 전 정책 동일 **시뮬레이션 시간 900초**. 실제 소요시간과 다름 |
| 유입 | 선행 복구 14/14.25초, 주요 사용자 20~21초. **한 번만 유입, 중간 세션 초기화 없음** |

기존 60초마다 초기화하는 실험을 그대로 사용하면 전송 중심 정책이 완료되기 전에 작업이 취소될 수 있음. 이번에는 같은 유입 후 충분한 완료 대기 구간을 두어 점검함. **900초면 반드시 완료한다고 가정하지 않음.** 남은 작업도 보고서에 기록하며, 필요 시 관찰 구간을 모든 정책에 동일하게 늘려 별도 실행해야 함.

기존 3회 유입·180초 결과와 직접 합쳐 집계하지 않음. 이번 3개 시드는 점검용이며 최종 30개 시드 실험의 독립 반복 수로 합치지 않음.

## 2. 확정한 비용 연결

[비용·보관 계약](external_model_cost_contract.md)의 본 비교 팩토리를 사용함.

- EdgeFlow-approx: 64층, 중간값/KV=2.5. 현재 비용식에서 직접 KV 전송 선택. 원본 중간값 추가 보관·재계산 없음.
- SYMPHONY-inspired: 64층, 원본 KV를 원격 복사본으로 사용. 회수 후 다시 읽는 양도 같은 통신 예산에 반영.
- 기존 Full: `queue-memory-v1`. 재계획 후보로 교체하지 않음.
- 전 정책 공통 메모리 쓰기 전 승인·예약, GPU 선착순 실행, 동일 활성화 지연. 공유 링크·GPU의 용량 장부 검사.
- 기존 시간 계수는 적합값이며 하드웨어 실측값이 아님. 원 논문 시스템 전체를 재현한 비교도 아님.

이전 `external_baseline_validation.py`는 합성 혼합 경로 검사 전용으로 보존함. **이번에는 새 `external_policy_pilot.py`를 사용.**

## 3. 터미널 명령

`alpha-project` 루트에서 실행.

```bash
# 먼저 설정만 확인 — 실행/결과 파일 생성 없음
python3 scripts/external_policy_pilot.py

# 실제 점검 30회 — Mac의 유휴 절전 방지 포함
caffeinate -i python3 -u scripts/external_policy_pilot.py --execute
```

Mac이 아닌 환경이나 절전 방지가 필요 없으면 `caffeinate -i` 없이 실행 가능. Mac은 전원에 연결하고 덮개를 열어 둘 것. 이 명령이 덮개 닫힘·전원 차단까지 막아주는 것은 아님.

한 번에 실행하기 부담되면 인원별로 나눠도 같은 결과 폴더를 사용함.

```bash
python3 -u scripts/external_policy_pilot.py --users 8 --execute
python3 -u scripts/external_policy_pilot.py --users 16 --execute
```

중단됐을 때:

```bash
caffeinate -i python3 -u scripts/external_policy_pilot.py --execute --resume
```

이미 저장된 실행은 자동 `reuse` 처리. `--resume`은 생략해도 동일함. **진행 중이던 한 실행은 처음부터 다시 돌고**, 그 전에 저장된 실행은 보존됨. 한 실험이 오래 걸리면 30초마다 `running … elapsed=…` 출력. 실행 도중 코드·설정·Python 환경을 바꾸거나 같은 실험을 두 터미널에서 동시에 실행하지 말 것.

## 4. 결과 위치·완료 판정

실행 시 출력하는 `Results:` 폴더 아래에 저장:

```text
sim/results/external_policy_pilot_v1/<설정·코드 식별자>/
  manifest.json             # 모델 비용·실험 조건·소스 해시
  source_snapshots/         # 실행 당시 코드
  runs/                    # 실행별 원자료·GPU/통신/메모리 장부·체크섬
  reports/users_8.csv
  reports/users_16.csv
  reports/users_all.csv    # 두 인원 모두 끝나면 생성
  reports/users_all.json   # 완료 점검 결과 포함
```

- `completion gate PASS`: 선택한 실행들의 예상 이전이 전부 완료되고 취소·미완료 없음. 자원·입력 검사 통과.
- `completion gate REVIEW`: 실행은 저장됐으나 취소·미완료 존재. 지연 평균만으로 정책 우열을 확정하지 말고 원인 확인.
- 보고서의 `execution_complete=true`는 예정한 실행을 다 했다는 뜻이며, `completion_gate_passed`와 별개임.
- `users_all.csv`는 모든 30회가 끝나기 전에는 생성하지 않음. 8명/16명 보고서는 각 15회가 완료되면 별도 생성.

지표는 **주요 사용자 / 선행 복구 2명 / 전체**를 분리함. 완료 건의 평균, 시드별 최대값의 평균, 3개 시드 중 관측 최대값, 유입·완료·취소·미완료 수, 관측·검열 대기, 전송량, 메모리 보류·최대 점유·위반을 기록함. 작은 표본의 p99는 요약 CSV에서 제외하되 기존 실행기 원자료는 보존함. 미완료를 0초로 채우지 않으며 완료 없는 그룹의 지연은 빈 값으로 둠.

## 5. 준비 검증

- [x] 확정 모델 팩토리 연결 및 합성 프로필 혼입 방지.
- [x] 총 30회·절대 메모리·단일 유입·비용/공통 실행 규칙 확인.
- [x] 모의 결과로 분할 실행·중단 재개·원자료 체크섬·완료 후 보고서 생성 검사.
- [x] 미완료의 `REVIEW` 처리, 입력 불일치·비용 변경·실행 중 코드 변경 차단 검사.
- [x] 준비 검사 **15개 통과**. 실행기 호출은 모의 처리했으며 실제 점검 실험은 돌리지 않음.
- [ ] 사용자 점검 30회 실행 후 완료·메모리·통신·GPU 장부와 결과 분포 확인.
- [ ] 점검을 통과하면 조건을 고정하고 별도의 시드 30개를 사용하는 본 실험 준비.

검사 명령(성능 시뮬레이터 호출은 모의 처리):

```bash
PYTHONPATH=sim:scripts python3 -m unittest scripts/test_external_policy_pilot.py
```
