# Fable 5.2 증명 작업 (2026-11-29)

증명 작업을 Claude API의 Claude Fable 5.2(`claude-fable-5-2`)에 보내고, 다음 네 가지를 저장한다.
- 답
- 생각 요약
- 비용
- 대화 전체

비용은 사용자의 Claude Console 크레딧($100)에서 나간다.

## 키를 어디에 두나

**노트북을 권한다.** 키는 Windows 사용자 환경 변수 `ANTHROPIC_API_KEY`에만 저장되고, 저장소에는 들어가지 않는다.

클라우드 세션에서 돌리는 방법도 있다. 다만 두 가지 제약이 있다.
- 키를 환경의 **환경 변수**에만 넣을 수 있다. 그 환경을 쓰는 모든 사람과, 그 세션들에서 도는 명령이 키를 읽을 수 있다. API 호스트에는 네트워크 비밀(proxy가 대신 붙이는 방식)을 쓸 수 없다.
- 키를 넣은 뒤 **새 세션**부터 적용된다.

## 처음 한 번 (노트북, PowerShell)

저장소 루트에서 다음을 실행한다. 작업 브랜치는 `claude/magical-einstein-6k0apw`다(`git pull`).

```powershell
powershell -ExecutionPolicy Bypass -File agents\adaptive_buckets\fable_proofs\run_proof.ps1 -Action install
powershell -ExecutionPolicy Bypass -File agents\adaptive_buckets\fable_proofs\run_proof.ps1 -Action setkey
powershell -ExecutionPolicy Bypass -File agents\adaptive_buckets\fable_proofs\run_proof.ps1 -Action start -Task T00_smoke
powershell -ExecutionPolicy Bypass -File agents\adaptive_buckets\fable_proofs\run_proof.ps1 -Action status -Watch 60
```

- `install`: anthropic SDK(2.14 이상)를 설치한다.
- `setkey`: 키를 가린 채로 입력받아 저장한다. 키를 채팅에 붙여 넣지 않는다.
- `T00_smoke`: 설정 확인용이다. 문서를 붙이지 않고 effort `low`로 짧게 돌며, 비용 상한은 약 $0.65다.
- `start`: 백그라운드로 돌고 창을 붙잡지 않는다. `status -Watch 60`은 60초마다 지출과 진행을 보여 준다.

## 작업 보내기

| 명령 | 하는 일 |
|---|---|
| `-Action list` | `tasks\`의 작업과 설정 |
| `-Action dry -Task T01_prop1_review` | 요청 크기와 비용 상한만 보여 주고 아무것도 보내지 않는다. 키가 있으면 `count_tokens`로 정확히 센다 |
| `-Action start -Task T01_prop1_review` | 새 대화로 보낸다 |
| `-Action start -Task T01_prop1_review -Effort max` | effort를 바꿔 보낸다 |
| `-Action followup -Run results\T01_prop1_review\<시각> -Message "..."` | 같은 대화에 이어 묻는다(앞 대화가 캐시되어 있으면 싸다) |
| `-Action status -Watch 60` | 지출 합계와 최근 실행 |

Linux나 macOS에서는 `python3 prove.py run tasks/T00_smoke.md`처럼 바로 부른다. 백그라운드로 돌리려면 `nohup ... &`를 쓴다.

## 작업 파일 (`tasks/*.md`)

```markdown
---
id: T02_sigma_constant
effort: high            # low | medium | high | xhigh | max
code_execution: true    # Python으로 작은 예를 계산하게 할지
max_tokens: 64000       # 생략하면 effort에 따라 정한다
context:                # 저장소 루트 기준 경로. 문서 전체를 붙인다
  - agents/adaptive_buckets/TOPOLOGY_TOOLS_KO.md
---
(작업 설명. 한국어로 쓴다.)
```

## 결과 (`results/<id>/<시각>/`)

| 파일 | 내용 |
|---|---|
| `answer.md` | 최종 답 |
| `answer.partial.md` | 스트리밍 중에 받은 답. 중간에 끊겨도 남는다 |
| `thinking_summary.md` | 생각의 **요약**이다(원래 사고 과정은 API가 주지 않는다) |
| `messages.json` | 대화 전체. `followup`에 필요하니 지우지 않는다 |
| `request.json` | 모델, effort, 시스템 프롬프트, 붙인 문서 목록(키는 없다) |
| `log.txt`, `state.json` | 호출별 토큰과 비용, 상태(running, done, failed, stopped-budget) |
| `usage.jsonl` | 호출마다 API가 돌려준 사용량 원본 |

`ledger.csv`에 호출마다 한 줄씩 쌓인다.

결과를 나에게 넘기려면 `results\`와 `ledger.csv`를 커밋해서 같은 브랜치로 push한다. 그러면 내가 읽고, 확인한 것만 우리 문서에 옮긴다.

**답은 검토 전 자료다.** 답에 붙은 [증명] 표시도 모델의 주장이다.

## 내가 정한 기본값

| 항목 | 값 | 이유 |
|---|---|---|
| 모델 | `claude-fable-5-2` | 사용자 지정 |
| effort | `high` | Fable 5.2 안내: 대부분의 이득이 `high`에서 나온다. `max`는 수학처럼 열린 문제에 맞지만 토큰을 훨씬 많이 쓴다. 어려운 [미해결] 문제에만 `-Effort max`를 쓴다 |
| max_tokens | low 16K, medium 32K, high 64K, xhigh·max 128K | 생각과 답을 합친 상한이다. 걸리면 답이 잘리고 `log.txt`에 경고가 남는다 |
| 예산 상한 | $90 (`-Budget`) | 매 호출 전에 `ledger.csv` 합계와 이번 호출의 최악 비용을 더해, 넘으면 보내지 않는다 |
| 생각 표시 | `summarized` | 읽을 수 있는 요약을 받는다. 과금은 표시 방식과 무관하다 |
| 거절 시 대체 | `fallbacks: "default"` | 안전 분류기가 요청을 거절하면 서버가 다른 모델로 다시 돌린다. 수학 작업에서는 거의 일어나지 않는다. 일어나면 `log.txt`에 `[fallback ran]`이 찍힌다 |
| 캐시 | 5분 자동 캐시 | 곧바로 이어지는 호출(code execution 재개)이 싸진다. 이어 묻기가 5분 뒤면 문서를 다시 읽는 값을 낸다 |
| code execution | 작업 파일마다 지정 | 서버의 Python이다. 조직당 월 1,550시간 무료, 그 뒤 시간당 $0.05 |
| 시스템 프롬프트 | `prove.py`의 `SYSTEM` | 상태 표시([증명], [스케치], [반례], [미해결]), 새 가정은 따로 적기, 서지 미확인 표시, 결론 → 진술 → 증명 → 빈틈 순서 |

## 비용 어림

가격은 백만 토큰당 입력 $8, 출력 $40이다. 생각 토큰은 출력으로 센다. 캐시 쓰기는 $10, 캐시 읽기는 $0.20이다.

| 작업 | 입력 | 출력 | 한 번 비용 |
|---|---|---|---|
| T00_smoke (low) | 약 1천 | 1–5천 | $0.05–0.2 |
| T01 (high, 문서 두 개) | 약 5.7만(바이트 기준 어림) | 2–6.4만 | $1.4–3.1 |
| **T01 실측** (2026-11-29, Python 실행 6번) | 6.2만(`count_tokens`) | 4.2만 | **약 $2.72** (캐시 읽기 51만 토큰 포함) |
| 같은 작업을 max로 | 약 5.7만 | 6–12.8만 | $3–5.7 |

그래서 $90이면 high로 30–60번, max로 15–30번쯤이다. 실제 청구액은 Console의 사용량 화면이 기준이다. `ledger.csv`는 Fable 가격으로 센 상한이다. 대체 모델이 돌았으면 실제는 이보다 싸다.

크레딧 자동 충전이 꺼져 있으면 $100을 넘을 수 없다.

**원장 정정 (2026-11-29).** `ledger.csv`의 T01 줄(16:45:02)은 $2.41로 적혀 있지만, 실제는 약 $2.72다.
- Python 실행이 있으면 응답의 캐시 쓰기 합계(93,735)가 TTL별 내역(62,397)보다 크게 나온다. 처음 판은 내역만 셌다.
- 지금 판은 나머지를 5분 캐시 값으로 더한다. 호출마다 원래 사용량을 `usage.jsonl`에 남긴다.
- 원장 파일은 노트북에서만 고친다. 두 곳에서 고치면 git 충돌이 난다. T01 줄은 그대로 두고, 합계에 $0.31을 더해 읽는다.

## 작업 후보 (내가 고른 것; 고르는 것은 사용자)

1. `T01_prop1_review` (파일 있음): 고정점 노트 명제 1의 증명, 1.1절의 무리수 예, 정리 3의 Blackwell판을 검토한다.
2. 정리 3의 상수 $\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert$를 줄이기 (`TOPOLOGY_TOOLS_KO.md` 3절 [미해결]).
3. 증명 개요의 L4(표본 판정) 증명 전문 (`ASWISS_PROOF_OUTLINE_KO.md` [미해결]).
4. 마지막 분할 시점 $t^\*$를 포함한 전체 수렴 속도 (같은 문서 [미해결]).
5. 논문 부록 A의 증명 전체 검토 (`paper/sections/appA_proofs.tex`, `sec5_theory.tex`; 아직 아무도 검토하지 않았다).
6. `T02_subgame_expectation` (파일 있음, 2026-11-29): 작은 게임 분포의 기댓값 감소가 큰 게임으로 옮겨지는지(`BOUND_DIRECTIONS_KO.md` 2절).
7. `T03_trajectory_bound` (파일 있음, 2026-11-29): 분할 횟수에 대해 0으로 줄어드는 상한과 궤적 기반 확률적 상한(`BOUND_DIRECTIONS_KO.md` 1절).

## 이 세션에서 확인한 것과 하지 않은 것

- 로컬 가짜 API 서버로 `prove.py`의 요청 모양과 저장을 시험했다. 확인한 것은 다음과 같다.
  - 베타 헤더, `fallbacks`, `output_config`, `thinking`, `cache_control`
  - 이어 묻기에서 생각 블록과 서명이 그대로 보존되는 것
  - code execution의 `pause_turn` 재개
  - 원장 기록
- 실제 API에는 보내지 않았다(키가 없다).
- `run_proof.ps1`은 이 환경에 PowerShell이 없어 돌려 보지 못했다. 처음에는 `T00_smoke`로 확인한다.
