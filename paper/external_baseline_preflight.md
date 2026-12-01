# 외부 비교군 5종: 작은 조건 구현 정합성 점검

2026-10-13 · **기존 3종의 소형 실행 통과 / 신규 2종은 미구현으로 통합 검증 보류**

> 위 상태는 최초 점검 시점의 이력임. 이후 두 비교군 구현과 5종 소형 검증을 완료했으며, **최신 상태는 [후속 구현·검증 기록](external_baseline_validation.md)**을 따름. 아래 내용은 당시 확인한 문제의 기록으로 보존함.

## 1. 결론

요청한 Reactive·EdgeFlow-approx·Pallas·SYMPHONY-inspired·기존 Full 중 **현재 실행 가능한 것은 3종**임. 두 신규 이름을 기존 정책에 붙여 실행하거나, 다섯 정책이 모두 검증됐다고 처리하지 않았음. 이번에는 기존 실행 경로를 실제 점검하고, 논문과 현재 모델 사이의 차이를 작은 반례로 확인했음.

| 비교군 | 이번 확인 범위 | 상태 |
|---|---|---|
| Reactive | `ReactiveHybrid`: 이동 발생 후 전송/재계산 혼합 복구 | 소형 통합 실행 통과 |
| Pallas | `PallasAligned`: 원 시스템이 아닌 자체 근사 | 소형 통합 실행 통과 |
| 기존 Full | `QueueCoordinated(level='memory')`, `queue-memory-v1` | 소형 통합 실행 통과 |
| EdgeFlow-approx | 논문 층별 전송→재계산 의존성, 분할점 계산의 검증 기준 | 참고 계산 검사만 완료. 실행기 연결 없음 |
| SYMPHONY-inspired | 층별 우선순위·하위 저장소 복사본·회수 규칙의 검증 기준 | 참고 순서 검사만 완료. 실행기 연결 없음 |

기존 Full을 과거 `coord-full-v1` 또는 제한적 재계획 후보로 바꾸지 않았음. 기존 알고리즘·실행기·720회 평가 결과·그림은 수정하지 않았음.

## 2. 실제로 돌린 작은 사례

- 동일 목적지 주요 사용자 **2명/4명 + 선행 복구 2명**.
- 이전용 작업 공간 **4096/8192 model MB**. 전체 GPU VRAM을 의미하지 않음.
- 3정책 × 2인원 × 2메모리 = **12회**.
- 시드 8101, 60초 에피소드 1개, 시간 간격 0.125초.
- 기존 몰림 생성기 재사용. 정책 간 동일 입력 해시·설정, FCFS 실행, 공통 활성화 지연·메모리 승인 적용.

| 검사 | 결과 |
|---|---|
| 입력·설정 동일성 및 정책의 입력 변조 여부 | 통과 |
| GPU 작업량 ≤ 공통 GPU 예산 | 12회 모두 통과 |
| 전송량 ≤ 공통 통신 예산, 지표와 장부 일치 | 12회 모두 통과 |
| 메모리 예약·쓰기 상한 및 종료 후 반환 | 위반·정리 후 잔여 예약 0 |
| 이전 완료·취소·미완료 누락 | 60/60건 완료, 취소·미완료 0 |
| 메모리 부족 경로가 실제 실행됐는가 | 4096MB에서 매 실행 31~55회 승인 보류 발생 후 완료 |
| 정상 용량 경로 | 8192MB에서 승인 보류 0회 |
| 정책별 경로 | Reactive 준비 사용 없음, Pallas/Full 준비→복구 소유권 이전 확인, Full 예측 계획 호출 확인 |

보류 횟수는 사용자 수가 아닌 반복 승인 시도 수임. 이번 사례의 평균·p99로 정책 순위나 효과 크기를 주장하지 않음. 시간 간격 수렴·통계적 유의성도 검증하지 않았음.

자동 검사 **62개 통과**: 신규 준비도/참고 계산 검사 13개 + 기존 자원·메모리·예측 검사 49개. 이 수치는 **신규 두 정책의 통합 테스트 통과 수가 아님**.

## 3. EdgeFlow에서 확인한 구현 전제

근거: 첨부 논문 *Efficient KV Cache Migration for Geo-Distributed LLM Inference in Collaborative Edge Computing*, 본문 pp.274–277, Fig.4 및 Algorithm 1. [IEEE 원문](https://ieeexplore.ieee.org/document/11619197/).

- 각 activation 도착 **이후** 해당 층의 KV 재계산 가능. 다른 층의 전송과 재계산은 중첩 가능.
- 현재 `Job(gpu_remaining, link_remaining)`은 두 작업이 처음부터 독립적으로 실행됨. 그대로 쓰면 해당 의존성이 사라짐.
- 작은 반례: activation 전송 1초 + 그 값을 사용하는 계산 1초. 올바른 완료는 **2초**, 현재 독립 작업 표현은 **1초**. 현재 실행기가 기존 정책에 잘못됐다는 뜻이 아니라 **새 기법을 같은 표현으로 넣을 수 없다는 뜻**임.
- 5층, 층당 activation 전송 1초·계산 2초·KV 전송 2초의 합성 참고 계산에서는 분할점 0~5의 완료 시간이 **10/9/8/7/9/11초**. 분할점 3의 7초 및 양 끝 조건을 검사했음.
- 논문 식 (9)의 집계형 비용과 Fig.4의 단계별 실행을 구분해야 함. 식 (4)/(8)의 계산 계수 해석도 명시해야 함. 참고 함수는 단계별 의존성 검사이며, 원 논문 Algorithm 1 전체 재현으로 부르지 않음.
- activation 전송 MB를 KV MB로 그대로 세면 안 됨. 현재 메모리 계산은 `재계산 토큰×KV 크기 + 전송 MB`이므로 중간값 버퍼·출력 KV·반환 시점을 분리해야 함.
- 모델별 activation/KV 크기와 projection 비용, 원본에서 activation을 확보·보관하는 비용을 먼저 정해야 함. 논문의 ‘절반 전송량’을 현재 모델에 무조건 적용하지 않음.

## 4. SYMPHONY에서 확인한 구현 전제

근거: [SYMPHONY 원문 §3.3–3.4, pp.2031–2033](https://www.usenix.org/system/files/nsdi26-agarwal.pdf).

- 단순한 EDF나 ‘실제 복구 먼저’ 정책이 아님. 사전 힌트에 따른 캐시 준비, **층별 우선순위**, 추론 엔진과의 협력 메모리 회수, 층별 읽기/쓰기를 결합함.
- 뒤쪽 층을 먼저 비우고 같은 우선순위에서는 오래 사용하지 않은 요청을 고려하는 참고 순서를 검사했음.
- 비용 없는 GPU 캐시 회수에는 최신 하위 저장소 복사본이 전제임. 복사본 없이 무료 회수를 허용하는 모델은 검사에서 거부하도록 했음.
- 현재 메모리 관리자는 기존 예약을 유지하며 부족하면 신규 작업을 보류함. **GPU 복구 우선순위를 켜도 준비 캐시를 회수하지 않는 반례**를 확인했음.
- 우리 모델의 이동 예측을 사전 힌트로 쓰는 것은 MEC용 변형임. 원 논문의 대화/에이전트 신호나 전체 시스템을 재현했다고 표현하지 않음.

공정 비교 시 **자원 용량과 사용량 계상·상한 검사는 공통**으로 유지하되, 비교 대상인 캐시 회수/예약 전략까지 모두 같은 규칙으로 덮어쓰면 안 됨. 반대로 SYMPHONY에만 무료 저장소·무료 복사·무료 재로딩을 제공해서도 안 됨.

## 5. 다음 완료 기준

- [x] 다섯 정책의 실제 구현 유무 및 ‘기존 Full’ 버전 식별.
- [x] 기존 세 정책 소형 실행 및 공통 자원·메모리 검사.
- [x] 신규 두 논문과 현재 실행기의 차이·검증용 반례 기록.
- [ ] EdgeFlow: 층별 의존성·중간값/출력 메모리·전송량 계상 구현 및 단일 요청 수계산 대조.
- [ ] EdgeFlow: 모델별 크기/계산 비용·activation 확보 가정 고정. 목적지 배정 Algorithm 2는 범위 제외.
- [ ] SYMPHONY-inspired: 가져올 기능 범위 고정 → 힌트/층별 캐시·복사본·회수/재로딩을 공통 예산에 연결.
- [ ] 누락/잘못된 힌트·부분 전송·메모리 부족·취소·종료 시 정리까지 **다섯 정책 통합** 검사.
- [ ] 그 후 소형 성능 파일럿. 현재 720회 자료와 신규 두 정책의 결과를 섞지 않음.

## 재실행 및 기록 위치

프로젝트 루트에서:

```bash
# 자동 검사: 큰 실험 없이 실행
PYTHONPATH=sim:scripts python3 -m unittest scripts/test_external_baseline_preflight.py sim/test_unified_resources.py sim/test_migration_memory.py sim/test_queue_forecast.py

# 소형 점검 명세만 표시
python3 scripts/external_baseline_preflight.py

# 기존 세 정책 12회 점검 재실행 (다섯 정책 성능 실험 아님)
python3 scripts/external_baseline_preflight.py --execute
```

- 실행기: [external_baseline_preflight.py](../scripts/external_baseline_preflight.py)
- 검사: [test_external_baseline_preflight.py](../scripts/test_external_baseline_preflight.py)
- [이번 report.json](../sim/results/external_baseline_preflight_v1/8e340300b0ec5a86374c85615c6523c14249532d5894a01e19b57c04d6de3e6f/report.json)
- 같은 폴더 `manifest.json`에 소스 해시·환경·설정, `runs/`에 사건·메모리 기록·GPU/통신 장부 저장.
- 보고서에 `all_five_validated: false`를 명시했음. 빠진 비교군은 오류를 내며 다른 정책으로 대체하지 않음.
