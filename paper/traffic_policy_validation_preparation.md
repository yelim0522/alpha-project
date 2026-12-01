# Pallas·Full·전송량 후보 비교 준비

2026-10-14 · **준비 완료, 실제 실험 미실행.** 설정/저장/재개 관련 모의 검사 37개 통과. 실제 시뮬레이터 호출과 이동 입력 생성은 검사에서 대체했음.

## 고정 구성

| 항목 | 설정 |
|---|---|
| 정책 | `pallas`: Pallas-aligned 근사 / `full`: ①·② 적용 Full / `traffic`: ①·②·③ 전송량 후보 |
| 몰림 인원 | 8·16·36명 |
| 선행 복구 | 각 조건 별도 2명, 전체 10·18·38명 |
| 이전용 메모리 | 8192 모델 MB 고정, GPU 전체 메모리를 뜻하지 않음 |
| 시드 | 9701~9730, 새 시드 30개 |
| 실행 수 | 3인원 × 30시드 × 3정책 = **270회**, 인원별 90회 |
| 나머지 조건 | 기존 Qwen3-32B 비용, 같은 목적지 1초 몰림, FCFS GPU/공유 링크/동일 메모리 승인 |
| 시간 | 제어 간격 0.0625초, 몰림 1회, 공통 관측 900초, 중간 초기화 없음 |

같은 인원·시드의 세 정책은 동일 입력을 사용. CPU 시간의 순서 영향을 줄이기 위해 정책 실행 순서를 시드별 순환. 순차 실행이며 두 터미널에서 같은 실험을 동시에 실행하면 잠금으로 차단.

③은 앞선 3시드에서 사용한 코드를 그대로 고정했음. 새로운 보완이나 예측 보호 규칙 변경 없음. 기본 Full에 ③을 켜지 않고, 이 실험에서만 별도 생성함. 내부 호환 이름 `queue-memory-v1`은 Full/③에 공통으로 남지만, 실행 키 `task.policy`, `policy_label`, `implementation`과 보고서에서 명확히 구분.

## 실행 — 저장소 최상위 `alpha-project`에서

설정 확인만:

```bash
python3 scripts/traffic_policy_validation.py
```

270회 전체 실행(macOS 자동 잠자기 방지):

```bash
caffeinate -i python3 -u scripts/traffic_policy_validation.py --execute --resume
```

중단돼도 **같은 명령을 다시 실행**하면 완료된 기록을 검증하여 재사용. 실행 중이던 1회만 처음부터 다시 수행. `--resume`은 명시용 옵션으로, 없어도 완료된 저장본을 자동 재사용함. 실행 중 코드/설정을 수정하지 말 것. 소스가 달라지면 다른 해시 폴더가 되어 과거 기록과 섞이지 않음. `caffeinate`는 강제 종료나 덮개를 닫아 발생하는 잠자기까지 보장하지 않으므로 전원을 연결하고 덮개를 열어둘 것.

인원별로 나누어 실행하려면:

```bash
caffeinate -i python3 -u scripts/traffic_policy_validation.py --users 8 --execute --resume
caffeinate -i python3 -u scripts/traffic_policy_validation.py --users 16 --execute --resume
caffeinate -i python3 -u scripts/traffic_policy_validation.py --users 36 --execute --resume
```

세 명령은 순서대로 실행. 전체 실행 명령과 결과 폴더를 공유하며 중복 계산하지 않음.

## 결과 위치

현재 준비 소스 기준:

```text
sim/results/traffic_policy_validation_v1/773b8d658639ed5429287a94b975f49ad1dd8163e09df7d75d90a58c9ed03ec9/reports/
```

- `users_8.csv`, `users_16.csv`, `users_36.csv`: 해당 인원 90회가 모두 저장되면 생성.
- **`users_all.csv`**: 270회 전체 요약. 모든 조건 완료 후 생성.
- `users_all_seeds.csv`: 시드별 결과, 악화 사례를 평균에 숨기지 않고 확인.
- **`users_all_paired.csv`**: ③−Full, Full−Pallas, ③−Pallas의 같은 시드 짝 차이.
- `runs/*.json`: 사건·자원/메모리 장부·③의 선택 근거·CPU/벽시계·구현 식별자.
- `manifest.json`, `source_snapshots/`: 조건과 소스 보존. 단일 원자료 파일을 원자적으로 저장하고 체크섬을 검증하므로 기록/계측 반쪽만 재사용하지 않음.

실행 시 출력되는 `Results:`가 항상 정확한 위치. 향후 소스 수정 시 위 해시는 바뀜. 기존 900회/3시드 결과와 다른 폴더이며 덮어쓰거나 통계에 합산하지 않음.

## 확인할 지표와 해석

- 주요 사용자 / 선행 복구 2명 / 전체의 평균 대기, 시드별 최대의 평균, 전체 관측 최대.
- 실제 전송량, 메모리 승인 보류 횟수, 최대 예약/실사용 메모리, 위반 및 미완료/취소.
- 시뮬레이터 CPU/벽시계 시간과 예측 재생 횟수, 스냅샷 수, ③의 선택 변경 횟수.
- **p99 제외.** 30개 시드를 독립 반복 단위로 사용. 짝 차이의 점별 95% t 구간(df=29), 개선/동일/악화 시드 수를 함께 출력. 여러 비교에 대한 보정은 하지 않음.
- `_paired.csv`의 `mean_difference`가 음수이면 비교 이름 앞 정책이 낮음. 시간 단위는 초, 전송은 모델 MB. 완료 조건을 통과하지 못한 조건의 짝 성능 주장은 비활성화하고 미완료 지표를 남김.
- 대기 증가 허용 폭과 최소 전송 절감 목표는 아직 확정되지 않았음. **실행 완료를 자동 채택으로 해석하지 않음.** 차이 구간이 0을 포함한다는 이유만으로 동등/비열등을 주장하지 않으며, 허용 폭 기반 확정 판정이 필요하면 결과를 보기 전에 기준을 정해야 함.
- CPU 시간은 사용자 대기에 더하지 않으며 실제 배포 지연·전력·금전 비용이 아님. ③의 예측 보호 조건은 해당 재생에 포함된 작업에만 적용되므로 실제 선행 복구 손익을 반드시 함께 확인.

코드: [실행기](../scripts/traffic_policy_validation.py), [준비 검사](../scripts/test_traffic_policy_validation.py).
