---
# 방향 B: 분할 횟수 τ에 대해 0으로 줄어드는 상한과, 학습 궤적으로 계산하는 확률적 상한.
id: T03_trajectory_bound
effort: high
code_execution: true
context:
  - agents/adaptive_buckets/BOUND_DIRECTIONS_KO.md
  - agents/adaptive_buckets/ASWISS_CONVERGENCE_KO.md
---
`BOUND_DIRECTIONS_KO.md` 1절(방향 B)을 검토하고 빈 곳을 메워라.

1. **보조정리 U1, U2, 정리 U3, 정리 U4 검토.** 각 증명의 단계가 맞는지 본다. 특히 다음을 확인한다.
   - U1의 1단계: 모든 라벨 $\ell$에서 $e_I(\ell)\le\Delta_IM_I$(상수 1)인지. 세 경우($\max R\ge0$, $\max R<0$, $\ell=\varnothing$)를 직접 확인한다.
   - U3: 분할이 있는 epoch에서도 bucket 항의 상한(수렴 문서 Lemma 3, 4)이 그대로 쓰이는지. epoch 동안 분할이 고정이라는 것 말고 다른 조건이 숨어 있지 않은지.
   - U4: 시간 균일 사건 $\mathcal E_\delta$ 하나로 모든 epoch, 모든 bucket을 동시에 덮는지.
2. **U1이 상수 배 안에서 최선인지.** 궤적을 보지 않는 상한으로는 U1보다 크게 나아질 수 없음을 보이는 예를 만든다. 즉 $H_B$가 $c\cdot L(\sum_{I\in B}\Delta_I-\max_{I\in B}\Delta_I)$ 이상($c$는 게임과 무관한 상수)이 되는 게임과 궤적을 준다. 못 만들면 U1을 줄이는 방법을 찾는다.
3. **U5 (분산 적응형 집중 반경).** 스케치를 정리로 만든다.
   - 조건부 분산 상한 $\mathbb E[\tilde r_u(I,a)^2\mid\mathcal F_{u-1}]\le\Delta_I^2\pi^{\sigma_u}_{-i}(I)$가 수렴 문서 (S2)에서 나오는지 확인한다.
   - Freedman 부등식(또는 경험적 Bernstein)을 시간과 이차 변동의 2의 거듭제곱 블록에 나눠 쓰고 합집합 상계를 써서, 모든 $I,a,t$에 대해 동시에 성립하는 반경 $\varepsilon_I(t)$를 명시적인 상수와 함께 적는다. $M_I$ 대신 관측 가능한 양(방문 수 $n_I$ 또는 $\sum_u\tilde r_u^2$)만으로 반경을 쓴다.
   - 결과를 U4에 넣었을 때 $\sum_I\varepsilon_I/L$가 수렴 문서의 Azuma판보다 얼마나 작아지는지, $N$, $\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert$, $L$, $\delta$로 적는다.
4. **멤버 표본만 볼 때 (U4의 [미해결]).** 순수 ASWISS처럼 bucket마다 멤버 표본 $n$개(방문에 비례한 저수지 표본)만 추적하면, 라벨마다 $\sum_{I\in B}e_I(\ell)$의 중요도 가중 추정량과 그 신뢰 상한을 만들고, $\lvert A_B\rvert+1$개 라벨의 min을 취한 뒤에도 확률 $1-\delta$로 $H_B$의 상한이 되는 식을 준다. 필요한 가정을 따로 적는다.
5. **마지막 분할 시점 (U6, [미해결]).**
   - 게임과 무관한 $t^\*$ 상한이 없음을 보이는 예를 준다. 예: 두 행동의 보수 차이가 $\varepsilon$인 멤버 때문에 라벨이 대략 $1/\varepsilon^2$ 반복 뒤에야 갈리는 게임.
   - margin 가정 아래 $t^\*$의 상한을 증명해 본다. 가정은 문서 1.4절의 후보를 출발점으로 하되, 더 자연스러운(게임 보수만으로 정해지는) 가정이 있으면 그것을 쓴다. 가정이 학습 궤적에 대한 조건이면 그렇다고 밝힌다.
   - 성공하면 U3과 합쳐 "반복 수 $T$에 대한 NashConv 상한"을 명시적으로 적는다.
6. **작은 수치 확인.** Python으로 작은 게임(예: Kuhn poker 크기)에서 bucket RM+를 돌려, 한 epoch의 실제 $H_B$, U1의 상한, U4의 상한(정확한 regret이면 $\varepsilon=0$)을 비교한다. 무엇을 계산했는지 한 줄씩 적는다.
