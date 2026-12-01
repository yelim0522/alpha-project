# 엣지 LLM KV 캐시 핸드오버 시뮬레이터

사용자 이동으로 서빙 엣지 서버(gNB)가 바뀔 때 LLM 세션의 KV 캐시를 어떻게 이어줄지를,
**공유 자원(타겟 GPU prefill·gNB 간 백홀 링크·VRAM)** 위에서 비교 평가하는 이산시간
시뮬레이터입니다. 표준 라이브러리만 사용하므로 `python3 run.py`로 바로 실행됩니다.

논문용 그림은 선택 의존성 `requirements-figures.txt`를 설치한 별도 환경에서
`python3 plot_turn_validation.py`로 생성합니다. 저장된 84회 결과와 원본 구현 해시를
검증한 뒤 PNG/PDF/SVG를 만듭니다. [그림·재현 안내](../paper/figures/README.md)를 참고하세요.

## 실행

### Q-MAC 기능별 본 실험 — 50시드·1,250회 완료 (2026-10-15)

75회 예비 실험과 같은 5정책, 4·8·12·16·24명 + 선행 복구 2명, 이전용 8192 모델 MB.
시드 10001~10050, 1인원당 250회. 정책·계수 변경 없이 사용자 실행 및 원자료/보고서 재검산 완료.
18,500건 완료, 취소/미완료/메모리 위반 0. [기능별 결과·대가 분석](../paper/qmac_ablation_experiment_results.md).

```bash
python3 scripts/qmac_ablation_experiment.py
caffeinate -i python3 -u scripts/qmac_ablation_experiment.py --execute --resume
```

결과: `sim/results/qmac_ablation_evaluation_v1/<해시>/reports/users_all.csv`.
시드별 지표, 95% 신뢰구간·단계별 짝 차이, 개인별 대기 차이를 저장함.
[본 실험 실행·재개 안내](../paper/qmac_ablation_experiment_preparation.md).

### Q-MAC 기능별 예비 실험 — 사용자 75회 완료 (2026-10-15)

4·8·12·16·24명 + 선행 복구 2명, 이전용 8192 모델 MB, 시드 10001~10003.
Pallas / 1초 조기 시작 / 대기열 기반 시점 조율 / 대기열+메모리 예측 / 최종 Q-MAC 비교.
실제 GPU·통신·메모리 제한은 동일하고 계획 예측과 추가 복구 비율 판단만 단계적으로 구분함.
아래 명령은 저장소 루트 기준. 사용자 75회 실행·원자료 검산 완료, 1,110건 완료 및 취소/미완료/메모리 위반 0.
[기능별 이득·절충·계산 비용 결과](../paper/qmac_ablation_pilot_results.md).

```bash
python3 scripts/qmac_ablation_pilot.py
caffeinate -i python3 -u scripts/qmac_ablation_pilot.py --execute --resume
```

결과: `sim/results/qmac_ablation_pilot_v1/<해시>/reports/users_all.csv`.
시드별 지표와 단계별 짝 차이도 별도 CSV 저장. [실행·재개·비교군 안내](../paper/qmac_ablation_pilot_preparation.md).

### Q-MAC 최종 평가 — 사용자 900회 완료 (2026-10-14)

정식 명칭 **Q-MAC: Queue- and Memory-Aware Migration Coordination** (대기열·메모리 인지형 마이그레이션 조율).
최종 평가의 `RecoveryFull`과 동일한 알고리즘이며 내부 키 `full`은 호환성 유지.
현재 CPU-only 경로는 `fast_qmac.FastRecoveryFull`. 기준 `RecoveryFull`과 원자료는 보존.
[CPU 병목·최적화·동등성 검증](../paper/qmac_cpu_optimization.md).
Reactive-hybrid / Pallas-approx / Q-MAC, 몰림 4/8/12/16/24/36명 + 선행 2명,
8192 모델 MB, 새 시드 10001~10050, 총 900회 사용자 실행·검산 완료.
16,800건 완료, 취소/미완료/메모리 위반 0. 아래 명령 재실행은 새 소스 폴더를 사용함.

```bash
python3 scripts/final_policy_experiment.py  # dry run only
caffeinate -i python3 -u scripts/final_policy_experiment.py --execute --resume
```

새 결과는 `sim/results/final_policy_evaluation_v2/<해시>/reports/users_all.csv`.
전송량·GPU 토큰·CPU 시간·주요/선행/전체 대기와 사용자별 짝 차이 보관.
[자세한 실행·재개 안내](../paper/final_policy_experiment_preparation.md).
아래 v1의 900회는 복구 보완 전 이력이며 새 최종 결과와 합산하지 않음.

### 최종 주 정책 비교 — 과거 900회 보존, 복구 보완 Full 채택 (2026-10-14)

**기존 900회 실행·검증 완료, 저장 결과 유지.** 현재 `full`/몰림 비교 `queue-memory`는
`recovery_coordinated.RecoveryFull`의 기존 CPU 최적화 + 복구 전송/재계산 비율 선택을 사용함.
시작 시점의 ③ 전송량 선택은 적용하지 않음. `SharedGrowthFull`은 CPU-only 대조군,
`QueueSplitFull`은 복구 보완의 최적화 전 기준 구현으로 보존. [채택 기록](../paper/recovery_full_adoption.md).
원본 `QueueCoordinated`는 재현용으로 유지하며,
과거 EDF 기반 `coordination_policies`의 `full`은 별개의 이력 정책임.
[동등성 검사·적용 기록](../paper/lean_full_optimization.md).

ctHO 재검토 후 Reactive-hybrid / Pallas-approx / 기존 Full로 범위를 확정하여 실행 보류를 해제함.
원본/inspired ctHO는 이번 평가에 포함하지 않음. 내부 legacy 이름 `ctho-approx`는 원자료 호환용이며 보고서에는 Reactive-hybrid로 표기함.
[ctHO 검증 결과](../paper/ctho_joint_validation.md).
[재시도](../paper/ctho_recheck.md): 별도 ctHO-inspired 스냅샷 8조건에서 공통 자원 검사 통과.
원본 ctHO/연속 이동 정책 재현은 아님. 당시 보류는 기록으로 남기며 현재 평가 구성에서는 ctHO를 제외함.

```bash
python3 scripts/validate_ctho_joint.py --execute  # 별도 작은 수학 모형 검사만
python3 scripts/recheck_ctho.py --execute  # 해석 재검사 + 공통 자원 스냅샷 8조건만
```

Reactive-hybrid / Pallas-approx / Full `queue-memory-v1`, 8192 모델 MB,
몰림 4·8·12·16·24·36명 + 선행 복구 2명, 새 시드 50개로 총 900회.
시드당 몰림 1회·900초 관찰·중간 초기화 없음. **저장된 900회는 복구 보완 전 정책 결과이며 새 Full 결과로 표시하면 안 됨.**
CPU-only 변경과 달리 복구 비율 변경은 정책 변경이므로, 새 최종 성능 주장은 별도 공정 비교가 필요함.
아래는 후속 실행이 필요할 때 저장소 루트에서 사용하는 명령.
소스가 달라졌으므로 새 해시 폴더가 생성되며, `--resume`도 과거 소스의 900회 기록과 합치지 않음.
[설정·재개·결과 안내](../paper/final_policy_experiment_preparation.md).

```bash
python3 scripts/final_policy_experiment.py  # 설정 확인만
caffeinate -i python3 -u scripts/final_policy_experiment.py --execute
# 중단했다면 같은 명령에 --resume 추가. 완료된 실행 자동 재사용.
```

과거 결과: `sim/results/final_policy_evaluation_v1/<해시>/reports/users_all.csv` (현재 실행은 위 v2로 저장).
새 시드별/짝 차이 보고서도 저장하며 이전 결과를 덮어쓰지 않음.

### 계획·실행 차이 및 메모리·사용자 수 진단

알고리즘을 고정한 72회 진단 완료: 192명에서 이전용 공간 6/12/24GB, 6GB에서 사용자 64/128/192/256명.
4정책·3시드·600초. [설정·진행·결과](../paper/coordination_diagnosis_results.md).
제어 간격 0.25초의 수렴은 미확인이므로 원인 분석용이며 최종 성능 주장이 아님.

```bash
python3 scripts/coordination_diagnosis.py  # 기본은 실행 안 함
# 중단된 실행은 원 코드·설정·저장분을 검증하는 별도 재개 명령 사용
python3 scripts/resume_coordination_diagnosis.py sim/results/coordination_diagnosis_v1/2bf1d6d3ce8e3986c03d16a8aa4dd54a7f136a9dada88b44116ec2ff29e22734 --execute --workers 2
```

### 통합 모델 설정 점검·대표 실험 (2026-10-08)

설정 점검 72회·192명 대표 진단 12회 완료. 자원 검사는 통과했으나 시간 간격 수렴은 미확인.
현재 Full 계획기의 조기 시작 대비 우위도 확인되지 않음. [결과·설정·한계](../paper/unified_experiment_results.md).

```bash
# 목록만 확인 (실험은 --execute 추가, 동일 코드의 기존 실행은 --resume)
python3 scripts/unified_experiment.py --stage settings
python3 scripts/unified_experiment.py --stage representative
```

이전 snapshot 실험과 분리해 `sim/results/unified_experiment_v1/`에 코드·설정 해시별 저장.
네 정책 모두 실제 GPU는 FCFS·공유이며, Full 계획기 내부 예측과 실행 순서는 구분.

### 공통 이전용 메모리 예약 (2026-10-07 후속)

`unified-v3`에 **`--memory-mode migration-reserved`**를 함께 지정하면 준비·복구·턴 경계·후속 이전·후보 복사본에 같은 승인·확대·반환 규칙 적용.
예산은 목적지의 추가 이전용 KV 공간이며 상주 KV·가중치는 미포함. 부족하면 자원 서비스를 멈추고 대기하며, 확대 실패 시 기존 예약은 유지.
새 메모리 검사 17개, 작은 이동 재생 48회 완료. [규칙·검증·진행 보장의 한계](../paper/common_migration_memory.md).

```bash
# 저장소 루트 기준. 이전 결과 폴더에 resume하지 않음.
python3 -m unittest discover -s sim -p 'test_migration_memory.py'
python3 scripts/validate_migration_memory.py
python3 sim/run.py --resource-engine unified-v3 --conversation-clock closed-loop \
  --memory-mode migration-reserved --vram-mb 6000 --users 8 --steps 100 --seeds 1 --alternatives
```

### 실험용 공통 GPU·통신 실행기 (2026-10-07)

`--resource-engine unified-v3`를 명시하면 준비·복구·턴 경계·후속 이전이 같은 목적지
GPU/수신 링크 예산을 사용함. 끝나지 않은 작업은 유지하고 실제 완료 후 상태 서버를 변경.
최초 GPU·링크 통합 당시 새 검사 24개와 작은 이동 재생 32회 완료. 아래 명령은 **legacy 준비용 메모리 조건**이며,
공통 이전용 메모리는 위 `migration-reserved`를 함께 지정해야 함. 기존 기본값과 실험 파일은 snapshot 모델로 유지.
[규칙·검증·한계](../paper/unified_resource_execution.md) 참고.

```bash
# 저장소 루트 기준. 작은 실행 검증이며 성능 우위 평가가 아님.
python3 -m unittest discover -s sim -p 'test_unified_resources.py'
python3 scripts/validate_unified_resources.py
python3 sim/run.py --resource-engine unified-v3 --conversation-clock closed-loop \
  --users 8 --steps 100 --seeds 1 --alternatives
```

`reserved` 및 과거 관측기는 아직 미지원으로 명시적 오류 처리.
기본 GPU 순서는 전 정책 FCFS, 활성화는 공통 고정 지연 통제임. 완료는 제어 경계로 반올림.
SIT는 완료 표본에만 해당하므로 취소·미완료와 전체 관측 대기를 함께 확인해야 함.

### 공통 자원 점검 상태 (2026-10-07)

기존 snapshot 모델의 복구 인원 누락 보완은 순간 집계만 고치며, 지속 복구와 준비의 공통 GPU·링크 예산을
보장하지 않음. 턴 경계 작업은 별도 실행 루프를 쓰고 reserved 모드도 미지원.
현재 그림·성능 수치는 해당 근사 모델 내부 기록으로 보존하며 최종 우위 주장에는 사용 보류.
[점검 결과·통합 전 수용 기준](../paper/common_resource_audit.md) 참고.

```bash
# 작은 고정 입력 재현 검사. 정책 성능 실험이 아니며 모델을 수정하지 않음.
python3 scripts/audit_common_resources.py
python3 -m unittest discover -s scripts -p 'test_common_resource_audit.py'
```

### 4일차 완료: EDF·시점 분리 및 Full 열세 진단 (2026-10-06)

기존 결과에서 EDF가 준비 순서·계획기 추정·복구 배분을 함께 바꾸고,
준비 사용자 일부를 GPU 복구 인원에서 누락하는 문제를 확인함.
공통 인원 계산을 보완한 새 진단 78회와 후속 진단·사용자 수 57회 완료.
기본 조건에서 Full의 조기 시작 대비 우위는 확인되지 않음.
[4일차 최종 결과·재현 명령](../paper/day4_coordination_results.md) 참고.
추가 실행기는 `scripts/day4_followup.py`, `scripts/day4_users.py`, 분석은 `scripts/analyze_day4.py`.

```bash
# 저장소 루트 기준: 목록만 확인
python3 sim/edf_diagnosis.py
# 사용자 실행: 기본 효과 분리 48회
python3 sim/edf_diagnosis.py --execute
# 기본 결과 확인 후: Full 원인 분리 추가 30회, 기본 결과 재사용
python3 sim/edf_diagnosis.py --stage full --execute --resume
```

출력은 `sim/results/edf_diagnosis_v2/`. [요인별 비교·모델 한계·검사](../paper/edf_timing_diagnosis.md) 참고.
복구는 여전히 전환 순간의 속도 근사이며 지속 실행되는 GPU 복구 대기열은 아님.

### 조율형 v1 공정 비교 준비 (2026-10-06)

새 네 단계 비교군과 상세 기능별 실험은 `coordination_experiment.py` 사용.
**기본 실행은 목록만 출력하며, `--execute`를 붙여야 시뮬레이션이 시작됨.**
사용자가 고유 72회 실행 완료. [기존 결과](../paper/coordination_v1_results.md)는 보존하되,
복구 계산 문제로 최종 조율 이득 주장은 보류함. 아래는 이전 실행 안내임.
수정 전 소스는 `results/coordination_v1/source_snapshot_v1.tar.gz`에 보관했으며,
현재 소스로 기존 출력 경로에서 `--resume`하지 않음.

```bash
# 저장소 루트 기준: 목록 확인만
python3 sim/coordination_experiment.py --suite ablation
# 사용자가 실험을 시작할 때: 192명, 12정책 × 3 seed
python3 sim/coordination_experiment.py --suite ablation --execute
# 고경합 결과 확인 후: 사용자 수 4조건 × 4정책 × 3 seed, 기존 12회 재사용
python3 sim/coordination_experiment.py --suite users --execute --resume
```

기본 저장 위치: `sim/results/coordination_v1/`. 같은 코드·설정에서 `--resume`으로
정책 단위 재개 가능. [정책 차이·지표·실행 안내](../paper/coordination_experiment_preparation.md) 참고.
기존 `run.py --ablation`은 과거 사다리이므로 새 공정 비교용 명령과 구분함.

### 기존 실행 및 메모리 검증

기본은 과거 결과용 `legacy` 모드입니다. 새 공통 준비 메모리 예약은
`python3 run.py --memory-mode reserved`로 선택합니다. 이때 기본 조율형은 detour를 끈
`coordinated-core-v1`입니다. 별도 `BoundaryJob`을 쓰는 턴 경계는 아직 지원하지 않아
`--alternatives`와 함께 쓰면 오류로 중단합니다. `python3 validate_memory.py`는
24회 소규모 정확성 검사를 수행하고 설정·코드 해시·지표를 `memory_validation_v1.json`에
저장합니다([2일차 보고서](../paper/memory_reservation_validation.md)).

예약은 전체 GPU VRAM이 아니라 선제 준비용 KV 예산에 적용합니다. 과거 그림의
코드 해시 검사도 유지하므로 현재 코드에서 과거 그림을 다시 만들 수는 없습니다.
원본 스냅샷에서 재현하거나 새 결과를 별도로 생성해야 합니다.

```bash
cd sim
python3 run.py                                  # 64명, 플래툰 8, 서버 6, 300 Mbps, Qwen3-32B
python3 run.py --sweep-users 32,64,128,192 --seeds 3          # 밀도 스윕
python3 run.py --ablation --seeds 3             # 제안 메커니즘 사다리(ablation)
python3 run.py --controlled --seeds 3           # Pallas/제안 파라미터 변형 통제실험
python3 run.py --pred-heading-noise 0.2 --pred-speed-noise 0.15   # 예측 잡음 스트레스
python3 run.py --mobility rwp                   # 독립 이동(herding 없음)
python3 run.py --model llama8b                  # 모델 프리셋(qwen32b/qwen14b/llama8b)
python3 run.py --users 12 --group 1             # 저경합: 제안 = Pallas 수렴 확인
python3 reproduce_pallas.py                     # Pallas Table 1·Fig 8(a) 재현 + K>4 외삽
python3 optgap.py                               # 소규모 인스턴스 최적해 대비 격차(brute force)
python3 regime_map.py --seeds 3 --csv out.csv   # 체제 지도: 문맥×사용자, 잡음×사용자, 백홀×문맥 (약 30분)
python3 alternatives.py --seeds 3 --csv alternatives.csv  # 턴 경계·다중 후보 헤징·이상적 KV 압축
python3 alternatives.py --maps T --turn-only --seeds 3 --csv alternatives_turn.csv  # 턴 경계만 재검증
python3 turn_validation.py --seeds 3 --users 192 --seconds 600  # 정책별 대화 시계·실측 응답 길이
```

출력 열: `HO` 핸드오버 수, `SITavg/p99/max` 서비스 중단 시간(s), `prep%` 준비를 사용한
마이그레이션 비율, `SITprep/prp99` 준비 사용 마이그레이션의 SIT 평균/p99, `SITnoprp`
반응형으로 떨어진 경우의 SIT, `ITLms` 평균 토큰 간 지연(Detour 비용), `pkStrm` 링크별
동시 스트림 첨두, `CoV` 시간축 링크 요구량 변동계수, `Jain` 사용자별 평균 SIT의 Jain
공정성 지수, `early` 조기 준비 노출 평균(s), `wasteMB` 취소로 낭비된 준비량, `detour`.

## 모델 요약

### 보정(`reproduce_pallas.py`)
파라미터는 Pallas 논문의 공개 수치에 맞춥니다. Table 1(Qwen3-32B, 300 Mbps, 1K/2K/4K
토큰의 Full-Copy/Recomputation/ctHO)로 `v1`·`T0(반응형)`을, Fig. 8(a)(Qwen3-14B, 2K
토큰, 1 Gbps, K=1–4 동시 UE)로 `T0(선제형)`·활성화 직렬화 비용을 맞추면 모든 셀이
대부분 ±10%(K=3 평균 +15%, 최대 +12% 예외) 안에 들어옵니다. 같은 스크립트가 K=6–32로 외삽하여, 원 논문의
측정 범위 밖에서 비조율 Pallas와 조율 정책이 어떻게 갈라지는지
보여줍니다.

### 자원 모델(`environment.py`)
- **GPU prefill 2단계**: 요청 하나는 최대 `v1` tok/s(모델별 프리셋), 여러 요청은 배칭으로
  합계 `prefill_parallel × v1`까지. 즉 동시 prefill이 `P`(기본 4)개까지는 서로 느려지지
  않고 그 이상이면 균등 분배됩니다. Pallas Fig. 8(a)에서 K≤4일 때 SIT가 거의 평평한 것이
  이 형태를 요구합니다.
- **활성화 비용 분리**: 반응형 복구의 `T0`(75 ms)와 준비된 요청의 활성화 `T0^p`(236 ms;
  최종 동기화·조립)를 구분하고, 같은 주기에 여러 준비가 활성화되면 요청당 `40 ms`씩
  직렬화됩니다(Fig. 8(a) K=4 worst-user 359 ms에서 맞춤).
- **공유 자원**(`advance_preparations`): 타겟 GPU는 정책이 정한 순서(FCFS 또는 EDF)로
  준비 중인 prefix에 배분, 링크는 백로그가 있는 스트림에 `B_m`을 공정 분배. 핸드오버
  시점의 반응형 복구는 그 순간 같은 타겟에서 복구 중인 사용자 수(EDF 정책이면 진행 중인
  준비는 선점, FCFS면 함께 대기)로 나눈 유효율을 받습니다. 준비된 prefix의 활성화는
  prefill이 아니므로 GPU 지분을 희석하지 않습니다.
- **단일 사용자 비용**: 반응형 `max(p/v, c·(L−p)/B)`, 최적 분할 `p* = c·v·L/(B+c·v)`.
  선제형은 Pallas 식 (4)–(8).
- **예측**(`prediction.py`): 등속·등방향(CVH) 외삽, 시간 격자 = 제어 주기. 잡음 옵션.
- **이동**(`mobility.py`): `GroupFlow`(플래툰 직선 흐름; 영역 재진입은 새 세션),
  `RandomWaypoint`. 실제 GPS 궤적 재생으로 교체 가능.
- **Detour**: 상태를 소스에 두고 토큰을 포워딩. 홉당 고정 ITL 페널티.

## 정책(`policies.py`)

| 정책 | 설명 | 역할 |
|---|---|---|
| `full-copy` | KV 전량 전송 (p=0) | 베이스라인 |
| `recompute` | KV 전량 재계산 (p=L) | 베이스라인 |
| `ctho-approx` | 핸드오버 시점 최적 분할, 다중 사용자 공정 분배 | 반응형 joint 근사 |
| `detour` | 소스 유지 + 포워딩 | 연속성 극단 |
| `pallas-approx` | 사용자별 window 그리드 탐색(관측 EWMA 유효율), prefix FCFS + suffix 스트리밍, 타겟 변경 시 취소 | **주 베이스라인** |
| `coordinated` | 타겟 단위 공동 계획: 계획된 GPU 점유 프로파일로 window별 완료 시각을 유체 모델(EDF 인지)로 계산하고, 다른 준비에 주는 지연(외부효과, 가중 β)을 비용에 더해 트리거를 시간축으로 분산. 계획은 예측이 바뀌기 전까지 유지. suffix 모드 선택(stream/defer), EDF prefill, VRAM 승인, 예측 불일치·핑퐁 시 detour + settle | **제안** |
| `turn-boundary` | 현재 턴은 소스에서 포워딩하고 생성 종료 후 think interval에 ctHO 복구. think time을 넘는 부분만 SIT | **대안 비교군** |
| `pallas-hedge2` | noisy-CVH ensemble의 상위 2개 타겟에 prefix/suffix를 모두 준비. 복제본도 실제 GPU·백홀·VRAM을 소모하고 loser는 낭비로 계산 | **대안 비교군** |

두 선제 정책은 같은 window 격자(0.2 s), 같은 목적함수(α=0.8), 같은 `T_max`(5 s), 같은
트리거 규칙을 쓰며, 후보가 하나이고 활성 준비가 없으면 `coordinated`는 `pallas-approx`와
**동일한 결정**을 냅니다(`--users 12 --group 1`에서 수치가 일치).

- `--ablation`: `abl-planned-k`(계획 점유 기반 완료 시각만) → `+social`(외부효과 항) →
  `+suffix`(모드 선택) → `+edf`(EDF 서비스; detour 없는 완성형) → `+detour`(= `coordinated`).
- `--controlled`: Pallas 변형(`T_max`=15, `α`=0.5, EWMA 0.95, EDF 서비스만 추가)과 제안
  변형(외부효과 항 제거, β=0.5/2/4, `T_max`=15, 스트림 임계 완화).

## 지표(`metrics.py`)

- **주**: SIT 평균/p99/최대, ITL 평균, 준비 사용/미사용 분리 SIT
- **구조(다중 사용자)**: 동시 스트림 첨두, 링크 요구량 첨두, 시간축 CoV, T_early, 낭비량
- **공정성**: 사용자별 평균 SIT의 Jain 지수
- **부가**: 총 전송량, detour/핑퐁/핸드오버 수

## 파일 구조

- `environment.py` — 서버/사용자/준비(Prep) 엔티티, 모델 프리셋, 단일 사용자 비용식, 공유 자원 진행
- `prediction.py` — CVH 이동 예측
- `mobility.py` — GroupFlow / RandomWaypoint
- `policies.py` — 베이스라인 + Pallas 근사 + 제안(+ ablation 사다리)
- `metrics.py` — 지표 수집/요약
- `run.py` — 시나리오 구성, 공통 트레이스 생성, 정책별 재생·비교
- `minisim.py` — 단일 타겟 미니 시뮬레이터(재현·최적해 격차 공용)
- `reproduce_pallas.py` — Pallas Table 1 / Fig. 8(a) 재현, K>4 외삽
- `optgap.py` — K=3–5 인스턴스에서 트리거 스케줄 전수 탐색 대비 격차
- `regime_map.py` — 문맥 길이·사용자 수·예측 잡음·백홀 대역폭 격자에서 ctHO/Pallas/제안의 승자 지도.
  셀마다 SIT 평균·p99, 비율 격자(Pallas/ctHO, 제안/Pallas), Detour의 ITL 페널티를 출력(`--csv`)
- `alternatives.py` — (T/T2) 턴 경계 및 think-time 민감도, (H) 예측 잡음별 top-2 헤징,
  (K) 이상적 KV 압축률(1, 1/2, 1/4, 1/8) 비교. 압축은 코덱 오버헤드를 빼 압축에
  유리한 upper bound이며, 턴 모델 기본값은 output 128 tokens / think 4 s이다.

## 루프 순서(주의)

각 스텝은 (1) 직전 스텝의 예측과 자원 상태로 이번 스텝에 감지된 핸드오버를 먼저 처리하고,
(2) 새 예측으로 정책의 제어 주기를 돌린 뒤, (3) 준비를 한 스텝 진행합니다. 트리거 규칙은
"이상적 트리거 시점이 다음 제어 주기 전에 오면 지금 트리거"로 이산화했습니다(격자와 예측
잔여 시간이 어긋나 트리거가 영구히 누락되는 문제를 막음).

## 정책별 대화 시계 검증

대화 시계 검증은 `--conversation-clock closed-loop`로 활성화한다. 기본 `trace` 모드는 기존 체제 지도와 비교를 위해 유지한다. 새 모드는 모든 정책에서 실제 복구 대기와 전달 지연만큼 다음 턴을 늦추며, 완료 응답 수와 검열된 대기도 보고한다. `response_wait_*`는 완료 응답별 실제 중단 시간이고 기존 이전 사건별 SIT와 분모가 다르다. `response_excess_*`는 중단과 전달 지연을 포함한 응답 완료까지의 추가 시간이다.

```sh
python3 run.py --alternatives --conversation-clock closed-loop --turn-distribution lognormal --think-distribution mixture
python3 run.py --alternatives --conversation-clock closed-loop --turn-workload data/azure_output_histogram.json
python3 turn_validation.py --seeds 1 --users 16 --seconds 60 --scenarios fixed,azure-mixture --output /tmp/turn_smoke
python3 -m unittest discover
```

`turn_validation.py`는 시드별 CSV·평균/표준편차 CSV·재현용 설정/해시 JSON을 남긴다. 저장된 Azure 히스토그램을 쓰므로 실험은 오프라인 실행 가능하다. 자료 추출은 `prepare_turn_workload.py`, 출처·표본 한계는 `data/README.md`, 결과는 `../paper/turn_boundary_validation.md`를 참조한다. 생각 시간은 합성 가정이고 실제 대화 순서를 재생하지 않는다. `--decode-capacity`는 서버당 생성 처리량 민감도이며 GPU 실측값이 아니다. VRAM은 점유를 기록하되 전체 상주 메모리의 승인·퇴거는 모델링하지 않는다.

## 확장 지점(본실험 TODO)

1. **실제 이동성 트레이스**: nuScenes(Pallas와 동일), T-Drive/Rome/Porto taxi.
2. **대화 길이·생각 시간**: Azure 응답 길이 표본과 합성 생각 시간 검증은 추가됨. 실제 세션 순서·입력 토큰·턴 간 간격의 짝 자료가 남음.
3. **자원 모델 정밀화**: chunked prefill과 상주 디코딩 세션(HI 경합), 링크 프로토콜 오버헤드.
4. **VRAM을 계획에 반영**: 기존 계획기는 트리거 시점 승인에 의존. 아래 별도 후보에서 실행 중 예약·예상 반환·승인 대기를 계획에도 반영했으며, 전반적 성능 우위는 아직 미확인.
5. **예측 신뢰도 활용**: 다중 후보 확률 가중 준비(헤징).

## Full 공동 예측 진단 (2026-10-12, 보완 1단계 완료)

기존 정책을 바꾸지 않고 최초 선택·같은 시점 전체 계획·나중에 알려진 사용자 반영 예측을 비교. `python3 scripts/joint_plan_audit.py`는 설정 확인, `--execute`는 원본/관측판의 정확 재현 진단. 8/16/36명·개발 시드 4001~4003, 18회 완료. 이 관측판에는 개인 보호·재계획을 넣지 않음. [결과·한계·다음 순서](../paper/joint_plan_audit.md).

## 개인 대기 보호 후보 (보완 2단계)

별도 `scripts/personal_guard_policy.py`에서 신규 계획만 조정. 조건부 개인 지연 허용량 0.25초를 고정하고 기존 계획·복구 작업 영향도 검사. 기존 Full과 540회 결과는 그대로 유지하며, 이 2단계 후보에는 기존 계획 재계획을 넣지 않음.

프로젝트 루트에서 `python3 scripts/personal_guard_pilot.py`는 설정 확인, `--execute` 추가 시 8/16/36명·개발 시드 3개·세 방식의 27회 실험(저장본 자동 재사용). [규칙·결과·한계](../paper/personal_guard_pilot.md).

## 제한적 재계획 후보 (보완 3단계)

별도 `scripts/bounded_replan_policy.py`에서 기존 Full의 미시작 계획만 제한적으로 수정. 평균·최대·진행 중 복구 영향과 누적 개인 손해를 조건부 예측으로 검사. 사용자별 변경 1회·호출당 후보 32회 상한. 36회 개발 비교 완료했으나 추가 이득이 작고 실제 최대/개인 대기 보호는 미해결하여 **기본 정책 교체 보류**.

프로젝트 루트에서 `python3 scripts/bounded_replan_pilot.py`는 설정 확인, `--execute` 추가 시 실행/저장본 재사용. [명세·결과·원자료](../paper/bounded_replan_pilot.md). 이 3단계 원본은 보존하고 계산 최적화는 아래 별도 래퍼에서 선택.

## 결정 불변 중복 예측 제거 (보완 4단계)

`scripts/forecast_cache_policy.py`의 `CachedFull`/`CachedReplan`: 동일 목표의 한 계획 호출 안에서 순서·모든 계획 필드·예측 구간이 같은 결과만 재사용. 최대 128개, 호출 종료 시 폐기. 후보 수나 정책 규칙은 바꾸지 않으며 기본 실행기 교체는 하지 않음.

`python3 scripts/forecast_cache_pilot.py`는 설정 확인, `--execute`는 캐시 끔/켬 36회 짝 실행/저장본 재사용. 18쌍의 결정·실행·성능 정확 일치, 새 검사 8개·회귀 포함 60개 통과. 실제 재생 0.62~3.24% 감소로 전체 계산 병목은 여전히 남음. [결과·제약·원자료](../paper/forecast_cache_pilot.md).

## 4개 주 정책·30개 평가 시드 (준비 완료, 사용자 실행 대기)

8192 모델 MB·몰림 4/8/12/16/24/36명 + 선행 복구 2명, 시드 5001~5030·3에피소드·dt 0.0625. Pallas-aligned / +1초 조기 시작 / 기존 Full / 제한적 재계획, 총 720회. 정책 변경 없이 별도 폴더에 저장하며 요약 p99 제외.

루트에서 설정 확인: `python3 scripts/burst_policy_validation.py`

실행: `python3 scripts/burst_policy_validation.py --execute`

인원별 실행은 `--users 8` 등 추가. 중단 후 같은 명령으로 자동 재개. [전체 실행·결과 위치 안내](../paper/burst_policy_validation_preparation.md). 실제 실험은 아직 실행하지 않음.

## 고정 메모리·9개 인원·20개 시드 (v2 실행 완료)

8192 모델 MB, 몰림 4/8/12/16/20/24/28/32/36명 + 선행 복구 2명. 기존 세 정책을 시드 3001~3020에서 비교한 540회 사용자 실행 및 검증 완료. 성능 기준선으로 보존.

설정 확인: `python3 scripts/burst_load_sweep_v2.py --users all`

실행: `python3 scripts/burst_load_sweep_v2.py --users all --execute`

한 인원만 실행하려면 `all`을 해당 숫자로 변경. 동일 명령으로 자동 재개. [v2 안내](../paper/burst_load_sweep_v2_preparation.md).

## 고정 메모리·몰림 인원 부하 실험 (2026-10-10, v1 완료)

8192 모델 MB를 고정하고 4/8/12/16/20/24명 + 선행 복구 2명을 비교한다. Pallas-aligned·1초 조기 시작·현재 `queue-memory-v1`, 시드 3개로 총 54회 사용자 실행·검증 완료. 요약표는 p99를 제외하며 기존 결과와 실행기는 보존한다.

프로젝트 루트에서 설정 확인: `python3 scripts/burst_load_sweep.py --users all`

실제 실행: `python3 scripts/burst_load_sweep.py --users all --execute`

동일 명령으로 자동 재개. [상세 조건·지표·결과 위치](../paper/burst_load_sweep_preparation.md).

## 동일 목적지 8명 몰림·실행 정합 예측 (2026-10-09)

**후속 8명/16명 × 3정책 비교 18회 사용자 실행·검증 완료:** 이전용 메모리 8192 모델 MB 고정, Pallas-aligned·1초 조기 시작·현재 `queue-memory-v1` 비교. 아래 기존 78회 실행 목록을 수정하지 않음. 저장소 루트에서 `python3 scripts/burst_policy_comparison.py --users 8`로 설정을 확인하고, `--execute`를 붙여 실행. 16명은 `--users 16`. [설정·재개 안내](../paper/burst_policy_comparison_preparation.md), [결과·한계·규모 확대 검토](../paper/burst_policy_comparison_results.md). 최종 꼬리 우위·시간 간격 수렴은 미확정.

`queue_forecast.py`는 공통 실행기의 현재 작업·잔여량·메모리 장부를 복사해 FCFS 완료시각을 예측한다. `queue_coordinated.py`는 준비만 → 진행 중 복구 포함 → 메모리 승인 포함의 3단계 후보. 기존 정책/기본값은 유지하며 미래 trace나 정답 완료시각을 계획에 전달하지 않는다.

저장소 루트에서:

```sh
python3 scripts/burst_experiment.py                         # 설정만 확인
python3 scripts/burst_experiment.py --execute --workers 2   # 78회 또는 동일 해시 결과 재사용
python3 -m unittest discover -s sim -p 'test_*.py'
python3 -m unittest discover -s scripts -p 'test_*.py'
```

동일 8명의 1초 몰림/8초 분산, 선행 복구 유무, 이전용 KV 4/8/16개분, 별도 시드 1001~1003을 통제한다. 78회 실행·199개 검사 완료. 시간 간격 선별 기준 미통과로 최종 성능 주장은 보류. [조건·한계·결과](../paper/burst_queue_protocol.md) 참조.
