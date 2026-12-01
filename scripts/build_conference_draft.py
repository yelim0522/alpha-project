"""Build the KIIT-format manuscript from saved results; never run simulations.

Dependencies: python-docx, reportlab, pymupdf, matplotlib, olefile.
The supplied HWP remains unchanged. Output: editable DOCX, review PDF and MD.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics
import sys
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper/conference_draft'
PDFOUT = ROOT / 'output/pdf'
TMP = ROOT / 'tmp/pdfs/conference_draft'
RESULT = ROOT / 'sim/results/burst_policy_validation_v1/326c2188de3da47a629c6a4e9cad9027893655c43627b79c24f270e8e2b46d1b'
FONTROOT = Path('/Applications/Hancom Office HWP.app/Contents/Resources/Hnc/Shared/TTF')
FONT = {key: next(FONTROOT.rglob(name)) for key, name in
        [('body', 'HMKMM.TTF'), ('head', 'HMKMG.TTF'), ('english', 'times.ttf'),
         ('engtitle', 'HYMJRE.TTF'), ('author', 'HDotum.TTF')]}


def records():
    with (RESULT / 'reports/users_all_seeds.csv').open() as f:
        rows = list(csv.DictReader(f))
    expected = {(n, s, p) for n in (4, 8, 12, 16, 24, 36)
                for s in range(5001, 5031) for p in ('p1', 'early', 'queue-memory', 'replan')}
    indexed = {(int(r['cohort_users']), int(r['seed']), r['policy']): r for r in rows}
    assert len(rows) == len(indexed) == 720 and set(indexed) == expected
    assert sum(int(r['all_completed_total']) for r in rows) == 40320
    for r in rows:
        assert int(r['all_arrivals_total']) == int(r['all_completed_total'])
        for k in ('all_cancelled_total', 'all_pending_total', 'memory_violations_seed_mean'):
            assert float(r[k]) == 0
    return indexed


def mean(ix, n, p, key):
    return statistics.mean(float(ix[n, s, p][key]) for s in range(5001, 5031))


def make_plot(ix):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.4,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(2, 2, figsize=(150/25.4, 109/25.4))
    fig.subplots_adjust(left=.103, right=.982, top=.875, bottom=.105, wspace=.34, hspace=.49)
    ns = (4, 8, 12, 16, 24, 36)
    panels = [('cohort_mean_seed_mean_s', '(a) Burst users: mean', 'Wait (s)'),
              ('cohort_episode_max_mean_seed_mean_s', '(b) Burst users: episode maximum', 'Wait (s)'),
              ('background_mean_seed_mean_s', '(c) Two prior recoveries: mean', 'Wait (s)'),
              ('memory_defer_attempts_seed_mean', '(d) Memory admission deferrals', 'Attempts per run (log)')]
    for ax, (key, title, ylabel) in zip(axs.flat, panels):
        for p, label, color, marker in [('p1','Pallas approx.','#636363','o'),
                ('early','Pallas + 1 s early','#bd608c','s'),
                ('queue-memory','Proposed (Full)','#0072b2','D')]:
            vals = [[float(ix[n,s,p][key]) for s in range(5001,5031)] for n in ns]
            ys = [statistics.mean(v) for v in vals]
            err = [2.045229642*statistics.stdev(v)/math.sqrt(30) for v in vals]
            ax.errorbar(ns,ys,yerr=err,label=label,color=color,marker=marker,
                        markersize=3,linewidth=1,capsize=2,elinewidth=.7)
        ax.set_title(title,fontsize=7.5,pad=5)
        ax.set_xlabel('Burst users (plus 2 prior recoveries)',fontsize=6.9,labelpad=3)
        ax.set_ylabel(ylabel,fontsize=7.2,labelpad=3)
        ax.set_xticks(ns);ax.tick_params(labelsize=7,length=2.5,pad=2)
        if 'defer' in key: ax.set_yscale('log')
        else: ax.set_ylim(bottom=0)
        ax.grid(axis='y',alpha=.23,linewidth=.5)
    fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='upper center',
               ncol=3,frameon=False,fontsize=7.6,bbox_to_anchor=(.5,.995))
    path=OUT/'figures/policy_comparison.png'
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=350,facecolor='white')
    fig.savefig(path.with_suffix('.svg'),facecolor='white')
    plt.close(fig)
    return path


def P(text, kind='body'):
    return {'kind':kind,'text':text}


def T(rows, widths=None):
    return {'kind':'table','rows':rows,'widths':widths}


def content(ix, figure):
    title='MEC 동시 핸드오버를 위한\n자원·메모리 인지형 KV 캐시 준비 시점 조율'
    english='Resource- and Memory-Aware KV Cache Preparation\nScheduling for Concurrent Handovers in MEC'
    ko=('MEC 기반 대규모 언어 모델 서비스에서 여러 사용자가 같은 엣지 서버로 이동하면 KV 캐시의 선제 준비와 이동 후 복구가 제한된 자원을 경쟁한다. '
        '본 논문은 실행 중인 작업의 잔여 계산·전송량과 메모리 승인 대기를 함께 예측하여 사용자별 준비 시작 시점을 선택하는 조율형 정책을 제안한다. '
        '동일한 GPU·통신·메모리 규칙을 적용한 자체 시뮬레이터에서 Pallas 근사 및 1초 조기 시작과 비교하였다. '
        '이전용 공간 8192 모델 MB, 동시 이동 4~36명, 조건별 30개 시드의 평가에서 제안 방식은 8~36명 조건의 주요 사용자 평균 중단 시간을 '
        '조건별 최선 비교군 대비 3.5~9.4% 줄였다. 다만 4명 조건과 일부 회차 최대 지연은 개선되지 않아, 효과의 범위를 평균 지연 감소로 한정한다.')
    en=('Concurrent mobile handovers can make proactive KV cache preparation compete with ongoing recovery for limited edge resources. '
        'We propose a scheduler that replays remaining compute and transfer work together with memory admission to select preparation start times. '
        'A custom simulator applies identical resource and memory rules to a Pallas approximation, its one-second-early variant, and the proposed policy. '
        'With an 8192-model-MB migration workspace and 30 paired seeds, the proposed policy reduces mean interruption for burst cohorts of 8 to 36 users '
        'by 3.5-9.4% relative to the better baseline at each load. Benefits do not extend to the four-user case or consistently to episode maxima.')
    front=[P(title,'title'),P('[저자명 입력]*, [교신저자명 입력]**','authors'),P(english,'engtitle'),
           P('[Author Name]*, [Corresponding Author Name]**','engauthors'),
           P('요  약','abstracthead'),P(ko,'abstract'),P('Abstract','abstracthead'),P(en,'engabstract'),
           P('Key words: mobile edge computing, KV cache migration, handover, temporal coordination','keywords')]
    page1left=[P('Ⅰ. 서  론','heading'),
        P('MEC에서 대규모 언어 모델(LLM)을 제공할 때 사용자가 연결하는 엣지 서버와 대화 상태인 KV 캐시의 위치가 달라질 수 있다. 목적지에서 상태를 복구하는 동안 서비스가 중단되므로, 이동 전 준비 시점을 결정하는 문제가 중요하다.'),
        P('Pallas[1]는 이동을 예측하여 과거 토큰은 목적지에서 재계산하고 새로 생성된 KV는 전송한다. 그러나 같은 목적지로 여러 사용자가 이동하면 선제 준비도 진행 중인 복구와 자원을 경쟁한다. 본 연구는 사용자별 독립 준비에 비해 현재 작업과 메모리 대기를 함께 고려한 시간 배치가 유리한지 평가한다.')]
    page1right=[P('Ⅱ. 관련 연구','heading'),
        P('EdgeFlow[2]는 분산 엣지에서 직접 KV 전송과 활성값 기반 재계산을 결합하고 여러 이전의 목적지를 공동 결정한다. Llumnix[3]는 모델 인스턴스 간 요청 재배치와 상태 이전을, PagedAttention[4]은 KV 메모리의 단편화와 공유를 다룬다.'),
        P('본 연구는 이동 경로로 목적지가 정해진 상황에서 실행 대기열과 이전용 메모리를 고려한 준비 시작 시점에 초점을 둔다. 다중 이전 조율 자체의 최초성을 주장하지 않으며, 위 시스템 전체의 재현 실험과 구분한다.')]
    page2left=[P('Ⅲ. 제안하는 준비 시점 조율','heading'),P('3.1 시스템 모델과 공통 실행 규칙','subheading'),
        P('제어기는 사용자 i의 목적지, 예상 핸드오버 시각 dᵢ, 현재 문맥 길이를 관측한다. 준비 시작 시점 sᵢ에서 기존 문맥을 목적지 GPU로 재계산하고, 이후 증가한 KV를 링크로 전송한다. 이동 시 미완료 작업은 공통 잔여 복구 경로에서 처리한다.'),
        P('모든 정책은 동일한 선착순 GPU 실행과 공유 링크 배분을 사용한다. 메모리는 실제 생성된 KV를 포함한 예약 장부로 관리하며, 기존 예약 갱신 후 새 작업을 승인한다. 공간이 부족하면 계산·전송을 진행하지 않는다. 준비에서 복구로 전환할 때 예약 소유권을 넘겨 중복 할당을 방지한다.'),
        P('준비 예약량은 현재 문맥과 이동까지의 예상 증가량을 포함한다. 알고 있는 잔여 작업량보다 작게 예약하지 않으며, 모든 정책에 같은 규칙을 적용한다. 복구 완료 후 이전용 공간을 반환하고 상주 KV 영역으로 전환한 것으로 취급한다. 따라서 이 예산은 전체 GPU 메모리 용량이 아니다.'),
        P('3.2 실행 정합 예측과 선택 비용','subheading'),
        P('제안 방식(Full)은 실행기의 작업·예약 상태를 복사하고 같은 서비스 규칙으로 후보 시간표를 재생한다. 진행 중인 준비와 복구의 잔여 GPU 작업, 링크 잔여량, 예약 점유 및 승인 대기를 함께 반영한다. 새로운 사용자들은 예상 이동 시각 순으로 계획하며 유효한 기존 계획은 유지한다.'),
        P('후보 s에 대해 예상 복구 완료시각 Fᵢ(s), 과거 문맥 재계산 완료시각 Pᵢ(s)를 얻고 다음 비용을 최소화한다.'),
        P('Jᵢ(s) = 0.8 [Fᵢ(s) − dᵢ]₊\n       + 0.2 [dᵢ − Pᵢ(s)]₊ + Eᵢ(s)          (1)','equation'),
        P('Eᵢ(s) = Σⱼ [Fⱼ(s) − Fⱼ(기준)]₊              (2)','equation'),
        P('[x]₊는 max(0, x)이다. 식 (1)은 자신의 예상 중단, 지나치게 이른 준비, 알려진 다른 작업의 추가 지연을 절충한다. 식 (2)는 후보 추가 전 완료 예측이 있는 기존 작업 j에 대해 계산한다. 회차 최대 지연이나 p99를 직접 최소화하는 목적함수는 아니다.')]
    page2right=[P('3.3 탐욕적 시간표 구성','subheading'),
        P('최대 5초 준비 창에서 0.2초 간격의 후보를 만들고 실제 실행 격자에 맞춘다. 사용자마다 비용이 가장 작은 시작 시점을 확정한 뒤 다음 사용자의 예측에 포함한다. 실행 순서 자체는 모든 정책에서 선착순이며, 계획 순서와 구분된다.'),
        P('알고리즘 1. 자원·메모리 인지형 준비 계획','caption'),
        T([['입력: 현재 작업·예약, 이동 예측, 기존 계획'],
           ['1. 목적지별 현재 실행 상태를 복사한다.'],
           ['2. 유효한 기존 계획을 계획 집합 S에 유지한다.'],
           ['3. 새 사용자를 예상 이동 시각 순으로 정렬한다.'],
           ['4. 각 사용자 i에 대해 S의 기준 완료시각을 예측한다.'],
           ['5. 각 후보 s에서 S∪{(i,s)}를 공통 규칙으로 재생한다.'],
           ['6. 식 (1)의 비용이 최소인 후보를 S에 추가한다.'],
           ['7. 계획 시점에 준비를 요청하고 공통 승인을 받는다.']]),
        P('이 정책은 제한된 전망의 탐욕 방식이다. 미래의 미관측 작업, 이동 예측 변경, 실제 생성률 변동은 알 수 없고, 나중에 추가된 계획이 앞선 사용자의 완료시간을 바꿀 수 있다. 완료 보장이나 최적성 보장은 제시하지 않는다.'),
        P('Ⅳ. 실험 설정','heading'),
        P('한 출발지와 한 목적지 사이에서 K명이 1초 안에 이동하는 통제 실험을 구성하였다. 주요 사용자는 약 20초에 이동하며, 예측 없이 14초와 14.25초에 먼저 도착하는 2명의 복구 작업을 추가하였다. 이는 일반적인 상주 디코딩 부하와 구분된다.'),
        P('표 1. 시뮬레이션 조건\nTable 1. Simulation settings','caption'),
        T([['항목','설정'],['주요 사용자 K','4, 8, 12, 16, 24, 36명'],['선행 복구','2명, 초기 8192토큰'],['이전용 메모리','8192 모델 MB'],['초기 문맥','균등 2048~6144토큰'],['생성률 / 문맥 상한','15토큰/s / 16384토큰'],['재계산 용량','1970토큰/s × 4'],['백홀 / 이동 속도','300 Mbps / 25 m/s'],['제어 간격','0.0625초'],['반복','30시드 × 60초 3회']],[.39,.61]),
        P('메모리는 4096토큰 KV 8개분으로 고정하였다(토큰당 0.25 모델 MB). 인원 증가로 동일 목적지의 경합을 조절하기 위한 설정이며 실제 MEC의 표준 장비 용량을 의미하지 않는다.')]
    table=[['K','Pallas','조기 시작','제안 방식']]
    for n in (4,8,12,16,24,36):
        table.append([str(n)]+[f'{mean(ix,n,p,"cohort_mean_seed_mean_s"):.3f}' for p in ('p1','early','queue-memory')])
    page3front=[{'kind':'image','path':str(figure),'width_mm':150,'height_mm':109},
        P('그림 1. 사용자 수에 따른 지연과 메모리 승인 보류. 점은 30개 시드 평균, 오차막대는 95% t 신뢰구간.\nFig. 1. Delays and memory admission deferrals versus cohort size (30-seed means with 95% t intervals).','caption')]
    page3left=[P('4.1 비교 정책과 지표','subheading'),
        P('Pallas 근사, 여기에 준비 시작을 1초 앞당긴 방식, 제안 방식의 세 정책을 비교하였다. Pallas 원본 시스템을 실행한 것이 아니라 자체 시뮬레이터에 구현한 정렬된 근사이다. 준비·복구의 활성화 비용, GPU·링크 배분과 메모리 승인 조건을 통일하였다.'),
        P('핸드오버부터 목적지 복구 완료까지를 중단 시간으로 측정하였다. 주요 사용자와 선행 복구 2명의 평균을 분리하고, 회차별 주요 사용자 최대값의 평균을 함께 보고한다. 회차 최대 평균은 전체 관측 최대나 p99와 다르다.'),
        P('시드 5001~5030을 정책 간 공유하였다. 세 회차를 시드 안에서 평균하고, 30개 시드를 통계 단위로 사용한다. 정책 차이는 짝지은 시드 평균의 95% t 구간으로 평가하며 다중 비교 보정은 적용하지 않았다.'),
        P('재계획 후보를 포함한 총 720회 실행에서 주요 이전 36,000건과 선행 복구 4,320건이 모두 완료되었다. 취소, 종료 시 미완료, 메모리 예산 위반은 관측되지 않았다.')]
    page3right=[P('Ⅴ. 실험 결과','heading'),P('5.1 주요 사용자 평균 중단 시간','subheading'),
        P('표 2. 주요 사용자 평균 중단 시간(초)\nTable 2. Mean interruption of burst users (s)','caption'),T(table,[.12,.28,.30,.30]),
        P('제안 방식은 8·12·16·24·36명에서 각 조건의 두 비교군 중 평균이 낮은 방식보다 각각 3.5·9.4·6.9·5.7·3.8% 낮았다. 각 조건의 짝 차이 95% 구간은 0을 포함하지 않았다. 12명에서는 조기 시작의 2.151초가 제안 방식에서 1.950초로 감소하였다.'),
        P('4명에서는 Pallas 근사가 0.178초로 가장 낮았고 제안 방식은 0.190초로 6.8% 높았다. 제안 방식은 모든 부하에 적합한 정책이 아니며, 평가된 중·고경합 조건의 평균 지연 개선으로 해석한다.')]
    page4left=[P('5.2 선행 복구와 메모리 경합','subheading'),
        P('그림 1(c)에서 제안 방식은 4~24명 조건의 선행 복구 평균을 두 비교군보다 낮췄다. 16명에서는 조기 시작 8.246초, Pallas 근사 6.761초, 제안 방식 6.033초였다. 반면 36명에서는 제안 방식이 6.990초로 Pallas 근사의 6.768초보다 높았다. 주요 사용자 평균 개선이 다른 작업의 일관된 개선을 보장하지 않는다.'),
        P('그림 1(d)의 메모리 승인 보류 시도는 모든 부하에서 제안 방식이 가장 적었다. 36명에서 Pallas 근사 13,332회, 조기 시작 15,353회, 제안 방식 9,614회였다. 이 값은 같은 제어 주기에서 승인에 실패한 재시도 횟수이며, 보류된 사용자 수나 메모리 위반 수가 아니다. 감소는 불필요한 승인 시도 완화와 부합하지만 평균 개선의 원인을 단독으로 증명하지는 않는다.'),
        P('5.3 최대 지연과 재계획 후보','subheading'),
        P('그림 1(b)에서 주요 사용자 회차 최대 평균은 일관되게 개선되지 않았다. 8명에서 제안 방식은 2.515초로 조기 시작의 2.240초보다 높았고, 36명에서도 17.824초로 조기 시작의 17.574초 및 Pallas 근사의 17.656초보다 높았다. 평균 개선을 최악 사용자 또는 꼬리 지연 보장으로 확대하지 않는다.'),
        P('추가 후보로 새 작업이 도착할 때 아직 시작하지 않은 일부 계획을 다시 선택하는 제한적 재계획도 비교하였다. 제안 방식 대비 평균 감소는 0~0.34%이고 모든 인원 조건의 짝 차이 95% 구간이 0을 포함하였다. 관측된 실행당 전체 시뮬레이션 시간은 약 2~56% 증가하여 기본 정책에 채택하지 않았다. 이 시간은 온라인 계획 지연의 분리 측정값이 아니다.'),
        P('Ⅵ. 결론 및 한계','heading'),
        P('본 논문은 MEC 동시 핸드오버에서 진행 중 작업과 메모리 승인 대기를 예측하는 KV 캐시 준비 시점 조율을 제안하였다. 동일 실행 조건의 30개 시드 평가에서 8~36명 주요 사용자 평균 중단 시간을 조건별 최선 비교군보다 3.5~9.4% 줄였다. 저부하와 회차 최대 지연은 한계로 남았다.')]
    page4right=[P('현재 평가는 일정 속도의 무오차 이동 예측, 연속 토큰 생성, 고정 비용 프리셋을 사용하는 통제 시뮬레이션이다. 모델 가중치 및 상주 KV 용량과 일반 디코딩의 GPU 경합은 예산에 포함하지 않았고, 계획 계산시간도 중단 시간에 반영하지 않았다. 0.0625초 격자의 추가 수렴 검증 및 실제 장비 보정이 필요하다.'),
        P('향후에는 예측·생성률 오차와 자원 용량 변화에 대한 강건성을 평가하고, 관련 이전·메모리 관리 방식과 비교할 예정이다. EdgeFlow 등 외부 시스템과의 성능 우위, 소규모 최적해 대비 보장은 현재 결과로 주장하지 않는다.'),
        P('참 고 문 헌','heading'),
        P('[1] T. Ding, J. Liu, and H. Xu, "Pallas: A Proactive KV Cache Migration Framework for LLM Inference in AI-RAN", arXiv:2608.16477, August 2026. doi: 10.48550/arXiv.2608.16477.','reference'),
        P('[2] M. Zhang, J. Cao, T. Wu, X. Chen, and N. Wang, "Efficient KV Cache Migration for Geo-Distributed LLM Inference in Collaborative Edge Computing", Proc. IEEE ICDCS, pp. 272-282, 2026. doi: 10.1109/2575-8411.2026.00033.','reference'),
        P('[3] B. Sun, Z. Huang, H. Zhao, W. Xiao, X. Zhang, Y. Li, and W. Lin, "Llumnix: Dynamic Scheduling for Large Language Model Serving", Proc. USENIX OSDI, pp. 173-191, July 2024.','reference'),
        P('[4] W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", Proc. ACM SOSP, pp. 611-626, October 2023. doi: 10.1145/3600006.3613165.','reference')]
    # Keep full-width plots legible and use the remaining column space for
    # methods/results, without shrinking the template's 10-point body text.
    page2right[6] = P('출발지·목적지 각 1개를 두고 K명이 20~21초에 이동하도록 구성하였다. 예측 없는 2명이 14초와 14.25초에 먼저 도착하여 복구 자원을 경쟁한다.')
    page2right.pop()  # Workspace scope is already defined in section 3.1.
    page2right.append(P('이전 공간은 4096토큰 KV 8개분의 통제값이며, Qwen32B 비용 프리셋을 사용하였다.'))
    page3left.pop()  # Full completeness statement belongs with the final evaluation scope.
    lowload = page3right.pop()
    page4left.insert(0, lowload)
    conclusion = page4left[-2:]
    del page4left[-2:]
    page4right = conclusion + [P('재계획 후보를 포함한 720회에서 이전·복구 40,320건이 모두 완료되었고 취소·미완료·메모리 위반은 없었다.')] + page4right
    page3right[-1] = P('8·12·16·24·36명에서 두 비교군 중 평균이 낮은 방식보다 각각 3.5·9.4·6.9·5.7·3.8% 낮았다. 각 조건의 짝 차이 95% 구간은 0을 포함하지 않았다. 12명에서는 조기 시작 2.151초가 1.950초로 감소하였다.')
    pages = [{'front':front,'columns':[page1left,page1right]},
            {'front':[],'columns':[page2left,page2right]},
            {'front':page3front,'columns':[page3left,page3right]},
            {'front':[],'columns':[page4left,page4right]}]
    # HWP legacy fonts lack Unicode mathematical subscripts. Use portable
    # ASCII index notation in prose; equations are typeset with <sub> in PDF.
    for page in pages:
        for b in page['front'] + sum(page['columns'], []):
            if 'text' in b:
                for a,z in [('ᵢ','_i'),('ⱼ','_j'),('₊','_+'),('−','-')]:
                    b['text']=b['text'].replace(a,z)
    return pages


def build_pdf(pages):
    from reportlab.pdfgen import canvas
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, Table, TableStyle, Image
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    for key, p in FONT.items(): pdfmetrics.registerFont(TTFont(key,str(p)))
    W,H=538.58,737.01  # exact HWP PAGE_DEF values / 100
    left,right,top,bottom=56.69,56.69,49.61,49.61
    width=W-left-right;gap=14.17;col=(width-gap)/2
    # PDF mimics HWP 90% character width. Wrap at expanded width then scale x.
    settings={'body':('body',10,14.4,TA_JUSTIFY,5), 'heading':('head',11,16,TA_LEFT,7),
      'subheading':('head',11,15,TA_LEFT,5),'caption':('head',9,12,TA_CENTER,5),
      'equation':('body',9,13,TA_LEFT,5),'reference':('english',10,12,TA_LEFT,7),
      'title':('body',17,21,TA_CENTER,7),'authors':('author',11,15,TA_CENTER,5),
      'engtitle':('engtitle',15,18,TA_CENTER,5),'engauthors':('body',10,14,TA_CENTER,8),
      'abstracthead':('head',10,14,TA_CENTER,3),'abstract':('body',9.2,13,TA_JUSTIFY,5),
      'engabstract':('english',9.2,11.5,TA_JUSTIFY,5),'keywords':('english',9.2,12,TA_LEFT,8)}
    output=PDFOUT/'mec_coordination_conference_draft.pdf'
    c=canvas.Canvas(str(output),pagesize=(W,H))
    c.setTitle('MEC 동시 핸드오버를 위한 자원·메모리 인지형 KV 캐시 준비 시점 조율')
    used=[]
    def block(b,x,y,w):
        if b['kind']=='image':
            h=b['height_mm']*mm
            c.drawImage(b['path'],x,y-h,width=w,height=h,mask='auto');return y-h-4
        if b['kind']=='table':
            ww=[w*f for f in b.get('widths') or [1/len(b['rows'][0])]*len(b['rows'][0])]
            rows=[]
            for ri,row in enumerate(b['rows']):
                rows.append([Paragraph(escape(t),ParagraphStyle('cell',fontName='head' if ri==0 else 'body',
                    fontSize=8,leading=11,wordWrap='CJK')) for t in row])
            table=Table(rows,colWidths=ww,hAlign='LEFT')
            table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),
                ('LINEABOVE',(0,0),(-1,0),.65,colors.black),('LINEBELOW',(0,0),(-1,0),.4,colors.black),
                ('LINEBELOW',(0,-1),(-1,-1),.65,colors.black),
                ('LEFTPADDING',(0,0),(-1,-1),3),('RIGHTPADDING',(0,0),(-1,-1),3),
                ('TOPPADDING',(0,0),(-1,-1),2),('BOTTOMPADDING',(0,0),(-1,-1),2)]))
            _,h=table.wrap(w,1000);table.drawOn(c,x,y-h);return y-h-8
        font,size,leading,align,after=settings[b['kind']]
        style=ParagraphStyle('p',fontName=font,fontSize=size,leading=leading,alignment=align,
          wordWrap='CJK' if b['kind'] not in ('reference','engabstract','keywords') else None,
          firstLineIndent=8 if b['kind']=='body' else 0,splitLongWords=True)
        txt=escape(b['text']).replace('\n','<br/>')
        for sub in ('i','j','+'):
            txt=txt.replace('_'+sub,'<sub>'+sub+'</sub>')
        p=Paragraph(txt,style)
        _,h=p.wrap(w/.90,2000)
        c.saveState();c.translate(x,y-h);c.scale(.90,1);p.drawOn(c,0,0);c.restoreState()
        return y-h-after
    for number,page in enumerate(pages,1):
        c.setFont('head',8)
        c.drawCentredString(W/2,H-28,'- 2026 한국정보기술학회 추계 종합학술대회 논문집 -')
        y=H-top
        for b in page['front']:y=block(b,left,y,width)
        ends=[]
        for k,blocks in enumerate(page['columns']):
            yy=y
            for b in blocks:yy=block(b,left+k*(col+gap),yy,col)
            ends.append(yy)
        if min(ends)<bottom+8: raise ValueError(f'page {number} overflow: {ends}')
        used.append({'page':number,'column_bottoms':ends,'body_top':y})
        if number==1:
            c.setLineWidth(.4);c.line(left,43,left+125,43)
            c.setFont('body',7.3)
            c.drawString(left,32,'* 국민대학교 [학과·이메일 입력]   ** [소속·이메일 입력, 교신저자]')
        c.setFont('english',9);c.drawCentredString(W/2,20,str(number));c.showPage()
    c.save()
    return output,used


def build_docx(pages):
    from docx import Document
    from docx.shared import Pt
    from docx.enum.section import WD_SECTION_START
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.opc.part import Part
    from docx.opc.packuri import PackURI
    from docx.opc.constants import CONTENT_TYPE, RELATIONSHIP_TYPE
    d=Document()
    normal=d.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(10)
    normal.element.rPr.rFonts.set(qn('w:eastAsia'),'휴먼명조')
    normal.paragraph_format.space_after=Pt(5);normal.paragraph_format.line_spacing=Pt(14.4)
    def section(s,cols):
        s.page_width=Pt(538.58);s.page_height=Pt(737.01)
        s.left_margin=s.right_margin=Pt(56.69);s.top_margin=s.bottom_margin=Pt(49.61)
        s.header_distance=Pt(20);s.footer_distance=Pt(20)
        cs=s._sectPr.find(qn('w:cols'));cs.set(qn('w:num'),str(cols));cs.set(qn('w:space'),'283')
    section(d.sections[0],1)
    hp=d.sections[0].header.paragraphs[0];hp.alignment=WD_ALIGN_PARAGRAPH.CENTER
    rr=hp.add_run('- 2026 한국정보기술학회 추계 종합학술대회 논문집 -');rr.font.size=Pt(8)
    foot=d.sections[0].footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');foot._p.append(field)
    footnotes = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
    <w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:separator/></w:r></w:p></w:footnote>
    <w:footnote w:type="continuationSeparator" w:id="0"><w:p><w:r><w:continuationSeparator/></w:r></w:p></w:footnote>
    <w:footnote w:id="1"><w:p><w:pPr><w:spacing w:after="0" w:line="200" w:lineRule="exact"/></w:pPr>
    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:eastAsia="휴먼명조"/><w:sz w:val="15"/></w:rPr>
    <w:t>* 국민대학교 [학과·이메일 입력]   ** [소속·이메일 입력, 교신저자]</w:t></w:r></w:p></w:footnote></w:footnotes>'''
    fnpart=Part(PackURI('/word/footnotes.xml'), CONTENT_TYPE.WML_FOOTNOTES,
                footnotes.encode('utf-8'),d.part.package)
    d.part.relate_to(fnpart,RELATIONSHIP_TYPE.FOOTNOTES)
    sizes={'title':17,'authors':11,'engtitle':15,'engauthors':10,'abstracthead':10,
           'abstract':9.2,'engabstract':9.2,'keywords':9.2,'heading':11,'subheading':11,
           'caption':9,'equation':9,'reference':10,'body':10}
    def add(b):
        kind=b['kind']
        if kind=='image':
            p=d.add_paragraph();p.paragraph_format.space_after=Pt(4)
            p.add_run().add_picture(b['path'],width=Pt(425.2));return
        if kind=='table':
            table=d.add_table(rows=0, cols=len(b['rows'][0]));table.autofit=False
            width=205.5
            widths=b.get('widths') or [1/len(b['rows'][0])]*len(b['rows'][0])
            for column,w in zip(table.columns,widths):column.width=Pt(width*w)
            for ri,row in enumerate(b['rows']):
                cells=table.add_row().cells
                for cell,txt,w in zip(cells,row,widths):
                    cell.width=Pt(width*w)
                    p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(2);p.paragraph_format.space_before=Pt(2)
                    p.paragraph_format.line_spacing=Pt(11)
                    r=p.add_run(txt);r.font.size=Pt(8)
                    r._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'휴먼고딕' if ri==0 else '휴먼명조')
            borders=OxmlElement('w:tblBorders')
            for side in ('top','bottom','insideH'):
                edge=OxmlElement('w:'+side);edge.set(qn('w:val'),'single');edge.set(qn('w:sz'),'4');borders.append(edge)
            table._tbl.tblPr.append(borders)
            return
        p=d.add_paragraph();fmt=p.paragraph_format
        fmt.line_spacing=Pt({'title':21,'engtitle':18,'abstract':13,'engabstract':11.5,
                            'caption':12,'reference':12,'equation':13}.get(kind,14.4))
        fmt.space_after=Pt(5)
        if kind in ('title','authors','engtitle','engauthors','abstracthead','caption'):
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        elif kind in ('body','abstract','engabstract'):p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
        if kind=='body':fmt.first_line_indent=Pt(8)
        if kind in ('heading','subheading','caption'):fmt.keep_with_next=True
        r=p.add_run(b['text']);r.font.size=Pt(sizes[kind]);r.font.name='Times New Roman'
        rp=r._element.get_or_add_rPr()
        east='휴먼고딕' if kind in ('heading','subheading','caption','abstracthead') else '휴먼명조'
        if kind=='engtitle':east='HY견명조'
        if kind=='authors':east='한컴돋움'
        rp.get_or_add_rFonts().set(qn('w:eastAsia'),east)
        scale=OxmlElement('w:w');scale.set(qn('w:val'),'90');rp.append(scale)
        spacing=OxmlElement('w:spacing');spacing.set(qn('w:val'),str(round(-sizes[kind]*.06*20)));rp.append(spacing)
        if kind=='authors':
            # Authors already carry the template's * / ** markers.
            ref=OxmlElement('w:footnoteReference');ref.set(qn('w:id'),'1')
            ref.set(qn('w:customMarkFollows'),'1');r._element.append(ref)
    for i,page in enumerate(pages):
        if i:section(d.add_section(WD_SECTION_START.NEW_PAGE),1 if page['front'] else 2)
        for b in page['front']:add(b)
        if page['front']:section(d.add_section(WD_SECTION_START.CONTINUOUS),2)
        for j,blocks in enumerate(page['columns']):
            if j:d.add_paragraph().add_run().add_break(WD_BREAK.COLUMN)
            for b in blocks:add(b)
    output=OUT/'mec_coordination_conference_draft.docx'
    d.save(output);return output


def write_md(pages):
    chunks=[]
    for page in pages:
        for b in page['front']+sum(page['columns'],[]):
            kind=b['kind']
            if kind=='image':chunks.append('![정책 비교](figures/policy_comparison.png)')
            elif kind=='table':
                rows=b['rows'];chunks.append('\n'.join(['| '+' | '.join(rows[0])+' |',
                    '| '+' | '.join(['---']*len(rows[0]))+' |']+['| '+' | '.join(r)+' |' for r in rows[1:]]))
            else:chunks.append(('# ' if kind=='title' else '## ' if kind=='heading' else '### ' if kind=='subheading' else '')+b['text'])
    (OUT/'mec_coordination_conference_draft.md').write_text('\n\n'.join(chunks)+'\n')


def main():
    for p in (OUT,PDFOUT,TMP):p.mkdir(parents=True,exist_ok=True)
    ix=records();figure=make_plot(ix);pages=content(ix,figure)
    pdf,layout=build_pdf(pages);docx=build_docx(pages);write_md(pages)
    import fitz
    review=fitz.open(pdf)
    for i,p in enumerate(review):p.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(TMP/f'page-{i+1}.png')
    assert len(review)==4
    (OUT/'build_manifest.json').write_text(json.dumps({'results_directory':str(RESULT.relative_to(ROOT)),
        'report_sha256':hashlib.sha256((RESULT/'reports/users_all_seeds.csv').read_bytes()).hexdigest(),
        'layout':layout,'pages':len(review),'template':'학술대회논문양식_표준형식.hwp',
        'format':'190 x 260 mm; 20 mm side margins; 17.5 mm top/bottom; two columns',
        'note':'DOCX is editable; PDF is the visually checked layout. HWP source not modified.'},ensure_ascii=False,indent=2))
    print(json.dumps({'pdf':str(pdf),'docx':str(docx),'layout':layout},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
