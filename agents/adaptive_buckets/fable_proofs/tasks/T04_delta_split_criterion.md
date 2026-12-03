---
# 분할 이득 Delta를 posterior와 순수 ASWISS의 분할 기준으로 쓸 때의 보장 검토 (사용자 요청, 2026-12-03)
id: T04_delta_split_criterion
effort: high
max_tokens: 128000
code_execution: true
context:
  - agents/adaptive_buckets/DELTA_SPLIT_GUARANTEES_KO.md
  - agents/adaptive_buckets/paper/sections/sec4_method.tex
  - agents/adaptive_buckets/paper/sections/sec5_theory.tex
  - agents/adaptive_buckets/paper/sections/appA_proofs.tex
  - agents/adaptive_buckets/paper/sections/sec7_derived.tex
  - agents/adaptive_buckets/ASWISS_PROOF_OUTLINE_KO.md
---
## 배경

분할 이득은 다음 식이다.
$$\Delta(B;X)=M(R_X)+M(R_{B\setminus X})-M(R_B)\ \ge0,\qquad M(x)=\psi(x)=\max(0,\max_ax_a).$$
이것은 부등식 $M(B)\le M(B_a)+M(B_{\setminus a})$의 차이다.

`DELTA_SPLIT_GUARANTEES_KO.md`가 이 이득으로 무엇을 보장할 수 있는지 처음 정리한 노트다. 다른 사람이 아직 검토하지 않았다.

첨부한 LaTeX의 매크로: `\NC`는 NashConv, `\none`은 '없음' 라벨 $\varnothing$, `\cI`는 정보집합 전체다. 판정 구간은 $T_{s:t}=\{s+1,\dots,t\}$(논문의 $W$)다.

## 지금 구현의 posterior (코드에서 확인한 것; 첨부 문서에는 일부만 있다)

실행 `pphist_freedman_rt`(mini-stud, `pp_aswiss.cpp --mode ppacc`)는 다음과 같다.

- **학습.** 외부 샘플링 MCCFR을 posterior bucket(전략 표) 단위로 돌린다. mini-stud는 RM, 교대 순회다(7-stud 판은 RM+).
- **prior 잎.** 관측 특징으로 만든 결정 트리의 잎이다. 잎마다 posterior bucket 하나를 가리키는 포인터가 있다. 시작 칸은 bucket 이력(그 플레이어가 지나온 자기 칸의 순서) 20칸이다.
- **잎 기록.** 포인터가 정해진 뒤 그 잎의 정보집합들에서 쌓은 표본 regret 합 $s(a)$, 제곱합 $q(a)$, 방문 수 $n$이다.
- **posterior 판정.** 1만 반복마다 실시간으로 한다. bucket을 쓰는 잎이 둘 이상이면 다음을 한다.
  1. $n\ge100$이고 $\max_as(a)>0$인 잎을 argmax 행동별 무리 $B_a$로 묶는다. 나머지 잎(없음)은 무리를 만들지 않고 bucket에 남는다.
  2. 행동마다 "$B_a$ 대 bucket의 나머지 모든 잎"의 $\Delta$를 잎 기록 합으로 계산한다.
  3. 통과 조건은 $\Delta>0$이고 $\Delta\ge\varepsilon T+x_1+x_2$다.
     - $x_j=c+\sqrt{c^2+2V_j\ln(1/\delta)}$, $c=L\ln(1/\delta)/3$이다.
     - $V_j$는 그 쪽의 행동별 편차 제곱합 $q-s^2/n$ 중 최댓값이다. 예측 가능한 분산이 아니라 경험 분산이다.
     - $L=64$(mini-stud 효용 폭), $\delta=0.1$이다.
     - $T$는 지금 반복에서 그 bucket 잎들의 기록 시작 중 가장 이른 것을 뺀 값이다. 주 실행은 $\varepsilon=0$이다.
  4. 통과한 무리는 각각 새 bucket으로 간다. 새 표는 부모의 regret 표와 평균 표를 복사한다(완전 상속).
  5. 옮긴 잎은 기록을 0에서 다시 시작한다. 남은 잎은 기록을 유지한다.
- **prior 분할.** 잎마다 후보 자르기(특징, 문턱값)를 여러 개 두고, 각 쪽에 표본 regret을 쌓는다.
  - 두 쪽 방문 합이 1,000이 되면 한 번 시험한다. 시험은 정규 근사 $\Delta/t\ge\varepsilon+z_\delta(\hat\sigma_1\sqrt{n_1}+\hat\sigma_2\sqrt{n_2})/t$, $\delta=0.1$이다.
  - 통과하면 잎을 둘로 나누고, 두 자식은 같은 포인터를 가진다(표는 그대로).

순수 ASWISS의 지금 분할 기준은 "판정 구간에 방문한 멤버 표본(최대 16개)의 라벨이 두 종류 이상이면 라벨별로 나눈다"다(논문 4.3절, 정리 5.9, 5.15).

## 작업

$\Delta$ 시험을 (1) posterior와 (2) 순수 ASWISS의 분할 기준으로 채택할 때 어떤 보장이 성립하는지 검토하라.

1. **노트 검토.** `DELTA_SPLIT_GUARANTEES_KO.md`의 보조정리 A, 1–3, 정리 4–6, 4.3절의 반례, (가-1)의 반례가 맞는지 본다.
   - 상수와 조건을 확인한다.
   - 특히 정리 4의 표본 오차 처리($\lvert\hat\Delta-\Delta\rvert\le2(\eta_X+\eta_{B\setminus X})$, 추정 라벨의 $e_I\le2\eta_I$)와 정리 6의 판정당 분할 수 상한을 확인한다.
2. **순수 ASWISS의 $\Delta$판.** 분할 기준을 "라벨이 두 종류 이상"에서 $\Delta$ 시험으로 바꾸면 논문 정리 5.9(방식 E), 5.11(방식 G), 5.12($\varepsilon$ 정지 인증), 5.15(재생)에 대응하는 정리가 어떻게 되는지 진술하고 증명한다.
   - 문턱 $\tau$의 크기 조건을 정한다.
   - '없음' 무리의 시험이 필요한지 정한다.
   - 무리마다의 시험 대신 다중 분할 이득 $\Delta(\mathcal G)\le\tau$ 하나로 시험하는 판과 비교한다.
   - 멤버 표본(지금 16개)으로 $R_{B_\ell}$과 $\Delta$를 추정할 때 필요한 조건을 정한다. 증명 개요의 L4와 같은 문제다.
3. **posterior의 $\Delta$판.** 위 구현 그대로 무엇이 보장되고 무엇이 보장되지 않는지 정리한다. 보장을 얻으려면 최소한 무엇을 바꿔야 하는지도 적는다. 후보는 다음과 같다.
   - 모든 잎에 같은 구간 쓰기
   - 없음 무리 시험
   - 잡음 항 계수와 행동별 합집합 한계
   - 예측 가능한 분산
   - prior 후보 집합이 갖춰야 할 조건
   - 완전 상속이 있을 때 구간을 넘는 퍼텐셜 논증이 되는지. 노트의 정리 5에 따르면 분할은 그 구간의 $C+H$를 바꾸지 않고 $\Delta$만큼을 $H$에서 $C$로 옮긴다.
4. **$\varepsilon>0$.**
   - 노트의 상한 $\varepsilon\sum_B\lvert G_B\rvert$를 bucket 수에 덜 의존하게 할 수 있는지 본다.
   - 실행 전체의 분할 수에 상한을 둘 수 있는지 본다.
   - 장기 실행에서 $\varepsilon>0$ 판이 평평해진 것(논문 7.3절 표)과 맞는지 본다.
5. **반례.** $\Delta$ 기준이 수렴하지 않거나 끝없이 나누는 예가 있는지 찾는다. 불완전 기억, absent-mindedness, 논문 7.4절의 1단 게임 반례 B도 본다. 반례는 Python으로 계산해 확인한다.
6. **비교.** 두 기준(라벨 불일치, $\Delta$ 시험)이 각각 보장하는 것을 표로 비교한다.

주장마다 상태([증명], [스케치], [반례], [미해결])를 붙인다. 새로 둔 가정은 "가정"으로 따로 적는다.
