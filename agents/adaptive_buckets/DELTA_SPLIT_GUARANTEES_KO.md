# 분할 후보와 $M(B)\le M(B_a)+M(B_{\setminus a})$로 무엇을 보장할 수 있나 (2026-12-02)

사용자 요청: "내가 제시한 구조를 활용하면 무엇까지 보장할 수 있는지를 확인해 보라."

사용자가 제시한 구조(논문 초안 4.3절에 고쳐 쓴 문장):
> 각 bucket $B$들은 그 합법 행동들에 대해서 분할 후보 bucket들 $\{B_{a_1},\dots,B_{a_{\lvert A(B)\rvert}}\}$을 생성한다. 그리고 순간 regret $r^t(B)$가 발생할 때마다 $\hat a=\arg\max_ar^t(B,a)$라면 $B_{\hat a}$에도 그 순간 regret을 누적한다. 그리고 판정 시점에, bucket $B$의 분할 후보들을 라벨별로 나눈다.

함께 쓰는 부등식: $M(B)\le M(B_a)+M(B_{\setminus a})$, $M(x)=\max(0,\max_ax_a)$.

**상태 표기**
- [증명]: 이 문서 안에서 끝냈다. 다른 사람의 검토는 아직 없다.
- [반례]: 반례로 부정했다.
- [수치]: `aswiss/proof_experiments/delta_split_checks.py`로 확인했다.

## 0. 요약

| 읽기 | 후보에 쌓는 것 | 보장 | 상태 |
|---|---|---|---|
| (가-1) 글 그대로, bucket의 순간 regret $r^t(B)$의 argmax | 시점마다 bucket 전체의 순간 regret을 후보 하나에 | **없다.** 후보 통계가 0이어도 숨은 regret이 $2T$일 수 있다 | [반례] |
| (가-2) 멤버의 순간 regret $r^t(I)$의 argmax | 표본마다 그 표본의 argmax 후보에 | 숨은 regret ≤ 후보 통계, 그뿐이다. 후보 통계에는 분할로 없앨 수 없는 항(각 멤버의 시간 상쇄)이 들어 있어 수렴을 보장하지 못한다 | [증명] |
| (나) 멤버의 **누적** regret 라벨로 무리를 짓고, 무리마다 $\Delta(B;B_\ell)$를 시험 | 판정 구간의 누적 regret을 라벨 무리별로 | **정지 인증과 수렴을 보장한다.** $\varepsilon=0$이면 마지막 분할 뒤 NashConv가 0으로 가고, $\varepsilon>0$이면 $\varepsilon\sum_B\lvert G_B\rvert$ 안으로 간다. 단, **'없음' 무리도 시험해야 한다** | [증명], [반례] |

가장 중요한 것:
1. 부등식 $M(B)\le M(B_a)+M(B_{\setminus a})$의 차이 $\Delta$는 "분할이 숨은 regret을 정확히 얼마나 bucket regret으로 옮기는가"이다(보조정리 1, 정리 5).
2. 무리마다 "그 무리 대 나머지"를 시험하면, 시험을 모두 통과하지 못한 bucket의 숨은 regret은 시험값의 합으로 묶인다(보조정리 3, 정리 4).
3. 이 묶음은 **'없음' 무리의 시험을 빼면 깨진다.** 지금 prior–posterior 구현(`pphist_freedman_rt`)은 행동 무리만 시험한다(4.3절).

**사실 관계 (사용자: "그냥 지표로 사용한 거였어?")**
- 이 부등식은 지표가 아니라 prior–posterior의 실제 분할 시험이다. prior 후보 시험과 posterior 무리 시험이 $\Delta\ge\varepsilon T+$잡음 항을 쓴다. 논문 초안 7.3절에도 식이 있다.
- 없는 것은 그 시험이 **무엇을 보장하는지에 대한 정리**다. 순수 ASWISS(논문 본문)는 이 시험을 쓰지 않고 "라벨이 두 종류 이상이면 나눈다"를 쓴다.

## 1. 기호

- 판정 구간 $T_{s:t}=\{s+1,\dots,t\}$, 길이 $\lvert T_{s:t}\rvert=t-s$. 이 절에서는 $T_{s:t}$를 고정하고 위첨자를 생략한다.
- $r^{t'}(I)\in\mathbb R^{A}$: 정확한 반사실 regret. $R_I=\sum_{t'\in T_{s:t}}r^{t'}(I)$.
- 멤버 집합 $X\subseteq B$에 대해 $R_X=\sum_{I\in X}R_I$.
- $M(x)=\psi(x)=\max(0,\max_ax_a)$. 라벨 집합에 $\varnothing$을 더하고 $x(\varnothing)=0$으로 두면 $M(x)=\max_{\ell\in A\cup\{\varnothing\}}x(\ell)$이다. $M$은 볼록이고 양의 동차라서 부분가법이다: $M(x+y)\le M(x)+M(y)$.
- 숨은 regret: $H(X)=\sum_{I\in X}M(R_I)-M(R_X)\ \ge0$. 논문의 $H_B$와 같다.
- 분할 이득: 분할 $\mathcal G=\{X_g\}$에 대해 $\Delta(\mathcal G)=\sum_gM(R_{X_g})-M(R_B)\ \ge0$.
- 한 무리 대 나머지: $\Delta(B;X)=M(R_X)+M(R_B-R_X)-M(R_B)$. 사용자의 부등식 $M(B)\le M(B_a)+M(B_{\setminus a})$의 차이다.
- 라벨: $\ell(I)=\hat a_I=\arg\max_aR_I(a)$ if $R_I(\hat a_I)>\theta_I\ (\ge0)$, else $\varnothing$(논문 4.2절).

## 2. 읽기 (가): 순간 regret의 argmax로 후보에 쌓기

### (가-1) 글 그대로: $\hat a=\arg\max_ar^t(B,a)$ [반례]

$r^t(B)=\sum_{I\in B}r^t(I)$는 그 시점의 모든 멤버에게 같다. 그래서 시점 $t$의 bucket regret 전체가 후보 하나로 간다. 후보는 **시점**을 나눌 뿐 멤버를 나누지 않는다.

반례: 멤버 $I_1,I_2$가 매 시점 $r(I_1)=(1,-1)$, $r(I_2)=(-1,1)$이다.
- $r^t(B)=0$이므로 후보 통계 $\sum_\ell M(C_\ell)-M(R_B)=0$이다.
- 숨은 regret은 $H(B)=T+T-0=2T$다.
- 후보 통계가 0이어도 숨은 regret이 구간 길이에 비례할 수 있다. 이 읽기로는 아무것도 보장할 수 없다.

### (가-2) 멤버마다: 표본 $s=(I,t')$를 $\hat a_s=\arg\max_ar^{t'}(I,a)$ 후보에 쌓기

**보조정리 A [증명, 수치].** 표본의 최댓값이 0 이하면 '없음' 후보에 쌓는다고 하자. 후보 합을 $C_\ell=\sum_{s\to\ell}r_s$로 두면 다음이 성립한다.
$$\sum_\ell M(C_\ell)=\sum_sM(r_s).$$

*증명.*
- 행동 후보 $a$에 든 표본은 모두 $r_s(a)=\max_br_s(b)>0$이다. 그래서 모든 $b$에서 $C_a(b)\le C_a(a)$이고 $C_a(a)>0$이다. 따라서 $M(C_a)=C_a(a)=\sum_{s\to a}M(r_s)$다.
- '없음' 후보의 표본은 모든 성분이 0 이하라서 합도 그렇다. 그래서 $M(C_\varnothing)=0=\sum_{s\to\varnothing}M(r_s)$다. □

**따름정리.** 후보 통계 $G_B=\sum_\ell M(C_\ell)-M(R_B)$는 다음과 같이 갈린다.
$$G_B=H(B)+\sum_{I\in B}J_I,\qquad J_I=\sum_{t'}M\big(r^{t'}(I)\big)-M(R_I)\ \ge0.$$
- **보장되는 것:** $H(B)\le G_B$. "$G_B$가 작으면 숨은 regret도 작다"는 인증은 맞다.
- **보장되지 않는 것:** $J_I$는 멤버 하나 안에서 시간에 걸쳐 일어나는 상쇄다. 어떻게 나눠도 없어지지 않는다. bucket을 정보집합 하나까지 나눠도 $G_B=J_I$가 남는다.
  - 순간 regret이 흔들리면 $J_I$는 구간 길이에 비례해 자란다. 예: $r=(1,-1),(-1,1)$이 번갈아 나오면 $H=0$인데 $G=T$다.
  - MCCFR의 표본 regret은 잡음 때문에 늘 흔들린다. 정확한 CFR도 현재 전략이 수렴한다는 보장이 없어 흔들릴 수 있다.
  - 그래서 "$G_B\le\varepsilon\lvert T_{s:t}\rvert$이면 멈춘다"는 조건은 어떤 분할에서도 충족되지 않을 수 있다. 반대로 "$G_B$가 크면 나눈다"는 조건은 끝없이 나누라고 한다.
- 또 후보는 regret을 쌓는 통일 뿐이다. 한 멤버의 표본이 여러 후보에 흩어지므로, 판정 때 멤버를 어느 자식에 넣을지 정해지지 않는다.

결론: 읽기 (가)는 $H\le G$ 하나만 준다. 수렴 보장을 얻으려면 argmax를 **누적** regret에서 구해야 한다. 그것이 읽기 (나)다.

## 3. 읽기 (나): 누적 라벨 무리와 $\Delta$ 시험

구조:
- 판정 구간의 누적 regret으로 멤버마다 라벨 $\ell(I)$(없음 포함)을 매긴다.
- bucket $B$의 분할 후보는 라벨 무리 $B_\ell=\{I\in B:\ell(I)=\ell\}$다. 후보 $B_a$의 누적 regret은 $R_{B_a}$다. 즉 "라벨이 $a$인 멤버의 regret을 $B_a$에 쌓는다".
- 판정 때 무리마다 $\Delta(B;B_\ell)$를 시험한다. 이것이 사용자의 부등식 $M(B)\le M(B_\ell)+M(B_{\setminus\ell})$의 차이다.

**보조정리 1 (분할 항등식) [증명].** $B$의 분할 $\mathcal G=\{X_g\}$에 대해 다음이 성립한다.
$$H(B)=\sum_gH(X_g)+\Delta(\mathcal G).$$
특히 한 무리를 떼어 내면 $H(B)=H(X)+H(B\setminus X)+\Delta(B;X)$이고, 그래서 $\Delta(B;X)\le H(B)$다.

*증명.* $\sum_gM(R_{X_g})$를 더하고 뺀다. $\Delta\ge0$은 $M$의 부분가법성이다. □

**보조정리 2 (라벨 무리의 숨은 regret) [증명].**
- 행동 라벨 무리: $H(B_a)=0$.
- 없음 무리: $H(B_\varnothing)\le\sum_{I\in B_\varnothing}\theta_I$.

*증명.*
- $B_a$의 멤버는 $M(R_I)=R_I(a)$다. 그래서 $M(R_{B_a})\ge R_{B_a}(a)=\sum M(R_I)$다. 부분가법성과 합치면 등호가 된다.
- $B_\varnothing$의 멤버는 $M(R_I)\le\theta_I$이고 $M(R_{B_\varnothing})\ge0$이다. □

이것은 논문 보조정리 5.4(라벨 항등식)의 특수한 경우다.

**보조정리 3 (무리 대 나머지 시험의 합이 다중 분할 이득을 덮는다) [증명, 수치].** 임의의 분할 $\mathcal G=\{X_g\}$에 대해 다음이 성립한다.
$$\Delta(\mathcal G)\le\sum_{g}\Delta(B;X_g).$$

*증명.*
- 우변에서 좌변을 빼면 $\sum_gM(R_B-R_{X_g})-(\lvert\mathcal G\rvert-1)M(R_B)$다.
- $M(R_B)$를 주는 라벨을 $\ell^\star\in A\cup\{\varnothing\}$로 두자. 모든 $y$에서 $M(y)\ge y(\ell^\star)$이다.
- 그래서 $\sum_gM(R_B-R_{X_g})\ge\sum_g(R_B-R_{X_g})(\ell^\star)=(\lvert\mathcal G\rvert-1)R_B(\ell^\star)=(\lvert\mathcal G\rvert-1)M(R_B)$다. □

상수는 줄일 수 없다. 단위 벡터 $e_1,\dots,e_K$로 된 무리면 좌변은 $K-1$, 우변은 $K$다.

**'없음' 무리의 시험을 빼면 깨진다 [반례, 수치].**
- 행동 둘, 무리 셋, 무리마다 멤버 하나다.
  - $B_1$: $R=(6,-6)$. 라벨 1이다.
  - $B_2$: $R=(5,6)$. 라벨 2다.
  - $B_\varnothing$: $R=(-6,-6)$. 없음이다.
- 그러면 $R_B=(5,-6)$, $M(R_B)=5$다.
- $\Delta(B;B_1)=6+M(-1,0)-5=1$, $\Delta(B;B_2)=6+M(0,-12)-5=1$, $\Delta(B;B_\varnothing)=0+M(11,0)-5=6$이다.
- 숨은 regret은 $H(B)=\Delta(\mathcal G)=7$이다.
- 행동 무리 시험(1, 1)만 보면 나눌 이유가 없어 보이지만, 숨은 regret은 7이다. 모든 값에 $T$를 곱해도 그대로다.
- 원인: 없음 무리의 큰 음수 regret이 나머지 무리들의 양수 regret을 함께 지운다. 이 상쇄는 "없음 무리 대 나머지"로만 드러난다.

**정리 4 (정지 인증) [증명].** 판정 구간 $T_{s:t}$의 라벨로 각 bucket을 무리 $\{B_\ell\}$로 나눈다. 모든 bucket과 모든 무리(없음 포함)에서 $\Delta(B;B_\ell)\le\tau_{B,\ell}$이면 다음이 성립한다.
$$H(B)\le\sum_\ell\tau_{B,\ell}+\sum_{I\in B_\varnothing}\theta_I.$$
그리고 논문 보조정리 5.3(NashConv 분해)으로 그 구간의 평균 전략에 대해 다음이 성립한다.
$$\mathrm{NashConv}(\bar\sigma^{T_{s:t}})\le\frac{C^{T_{s:t}}+\sum_B\sum_\ell\tau_{B,\ell}+\sum_{I:\ell(I)=\varnothing}\theta_I}{\lvert T_{s:t}\rvert}.$$

*증명.* 보조정리 1, 2, 3을 차례로 쓴다. □

**따름 (수렴).**
- 시험 문턱을 $\tau=\varepsilon\lvert T_{s:t}\rvert+(\text{잡음 항})$으로 두자.
  - 잡음 항과 $\theta$는 $O(\sqrt{\lvert T_{s:t}\rvert\log})$다(정규 근사, Freedman, 논문의 (T)).
  - bucket regret $C$는 RM(+)로 $O(\sqrt{\lvert T_{s:t}\rvert})$다.
- 그러면 시험이 하나도 통과하지 않은 판정에서 다음이 성립한다.
  $$\mathrm{NashConv}\le\varepsilon\sum_B\lvert G_B\rvert+O\Big(\sqrt{\log/\lvert T_{s:t}\rvert}\Big).$$
  $\lvert G_B\rvert\le\lvert A_B\rvert+1$은 그 bucket의 무리 수다.
- **$\varepsilon=0$:** 분할은 세분만 하므로 유한 번이다(논문 보조정리 5.8). 마지막 분할 뒤 구간이 길어지면 NashConv는 0으로 간다. 순수 ASWISS 정리 5.9와 같은 꼴이다.
- **$\varepsilon>0$:** NashConv는 $\varepsilon\sum_B\lvert G_B\rvert$ 안으로 간다. 이 상한은 bucket 수에 비례한다.
  - mini-stud 장기 실행의 $\varepsilon>0$ 판이 평평해진 것(논문 표 7, 숨은 regret 반복당 3–4)과 방향이 맞는다. 다만 수치로 대조하지는 않았다.

**표본 오차를 넣으면.** 정확한 regret 대신 추정치 $\hat R_I$를 쓰고 $\lVert\hat R_X-R_X\rVert_\infty\le\eta_X$라 하자.
- $M$은 sup 노름에 대해 1-Lipschitz다. 그래서 $\lvert\hat\Delta(B;X)-\Delta(B;X)\rvert\le\eta_X+\eta_{B\setminus X}+\eta_B\le2(\eta_X+\eta_{B\setminus X})$다.
- 라벨을 추정치로 매기면 행동 무리의 멤버는 $e_I(\hat a)\le2\eta_I$이고, 없음 멤버는 $M(R_I)\le\theta_I+\eta_I$다.
- 이것을 정리 4에 더하면 된다. 모두 $o(\lvert T_{s:t}\rvert)$이므로 따름의 결론은 그대로다. [증명]

**정리 5 (분할이 하는 일) [증명].** 판정 구간에서 $B$를 $\mathcal G$로 나누면 다음이 성립한다.
$$\sum_gM(R_{X_g})=M(R_B)+\Delta(\mathcal G),\qquad\sum_gH(X_g)=H(B)-\Delta(\mathcal G).$$
- 그 구간의 $C+H$(NashConv 분해의 상한)는 바뀌지 않는다.
- 분할은 $\Delta(\mathcal G)$만큼의 regret을 "추상 게임 학습으로 줄일 수 없는 숨은 regret"에서 "bucket이 느끼는 regret"으로 옮긴다.
- 사용자의 부등식의 차이는 정확히 이 옮기는 양이다.
- 이것은 그 구간에 대한 항등식이다. 다음 구간의 숨은 regret이 줄어든다는 보장은 아니다.

**정리 6 (헛분할 없음과 판정당 분할 수) [증명].** 통과 문턱을 $\hat\Delta\ge\varepsilon\lvert T_{s:t}\rvert+2(\eta_X+\eta_{B\setminus X})$로 두자.
- 그러면 확률 $1-\delta$로, 통과한 분할마다 참 이득이 $\Delta\ge\varepsilon\lvert T_{s:t}\rvert$다.
- 나뉘는 bucket은 $H(B)\ge\Delta$이고 $\sum_BH(B)\le\sum_IM(R_I)\le\lvert T_{s:t}\rvert\,\Delta_{\max}(\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert)$다. 마지막 부등식은 `TOPOLOGY_TOOLS_KO.md` 정리 3의 4단계다.
- 그래서 한 판정에서 나뉘는 bucket 수는 $\Delta_{\max}(\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert)/\varepsilon$ 이하다.
- 실행 전체의 분할 수는 유한성 말고는 묶지 못한다. 판정마다 새 구간의 숨은 regret이 다시 쌓일 수 있기 때문이다.

## 4. 지금 구현과의 차이 (보장을 깨는 것)

| 항목 | 정리 4가 요구하는 것 | 순수 ASWISS (`pure_aswiss.cpp`) | prior–posterior (`pphist_freedman_rt`) |
|---|---|---|---|
| 분할 규칙 | 무리마다 $\Delta$ 시험(없음 포함) | 라벨이 두 종류 이상이면 나눈다($\Delta$ 시험 없음). 같은 라벨이면 $H\le\sum\theta$(보조정리 5.7) | 행동 무리만 시험한다. **없음 무리(방문 100 미만 또는 최댓값 ≤ 0)는 시험하지 않는다** → 4.3절의 반례가 그대로 적용된다 |
| 구간 | 모든 멤버가 같은 구간 $T_{s:t}$ | 같다(epoch) | 잎마다 기록 시작이 다르다(포인터가 정해진 뒤). 보조정리 1의 항등식은 같은 구간에서만 성립한다 |
| 잡음 항 | $2(\eta_X+\eta_{B\setminus X})$, 행동마다 합집합 한계, 예측 가능한 분산 | – | $x_1+x_2$(계수 1), 행동 중 최대 분산, 경험 분산. 엄밀한 한계가 아니다 |
| 멤버 | bucket의 모든 멤버 | 16개 표본(논문 표 1) | 잎(정보집합의 묶음). 잎 안의 숨은 regret은 무리 시험이 다루지 않는다 |
| 라벨 역치 $\theta$ | (T): $o(\lvert T_{s:t}\rvert)$ | 반사실 도달확률 합당 고정 `tol`이라 구간에 비례한다. **(T)를 만족하지 않는다** | 잎 라벨은 최댓값 > 0만 본다($\theta=0$) |

prior 잎 안의 숨은 regret:
- 보조정리 1로 $H(B)=\sum_{L\in B}H(L)+(\text{잎 단위 숨은 regret})$이다. posterior 시험은 둘째 항만 다룬다.
- 첫째 항은 prior 후보 시험(관측 특징의 무작위 이분 자르기)이 다룬다.
- 보조정리 3에 따르면, 후보 집합이 "잎 안의 라벨 무리 대 나머지"를 포함해야 통과하지 않은 시험이 $H(L)$을 묶는다. 무작위 특징 자르기는 그것을 포함한다는 보장이 없다.
- 그래서 지금 구조의 NashConv 상한에는 묶이지 않은 $\sum_LH(L)$이 남는다. prior 잎이 정보집합 하나까지 내려가면 이 항은 0이다.

## 5. 보장하지 못하는 것

- 최종 bucket 수. 유한성만 있다. 정리 6의 판정당 상한은 $\varepsilon>0$일 때만이다.
- 마지막 분할 시점까지의 속도. 순수 ASWISS와 같은 한계다.
- 분할 뒤 다음 구간의 숨은 regret이 줄어든다는 것. 정리 5는 그 구간의 항등식이다.
- 읽기 (가)의 어느 판도 수렴을 보장하지 않는다.

## 6. 사용자 구조를 보장이 되는 꼴로 쓰면 (제안, 사용자가 정할 것)

> 판정 구간 $T_{s:t}$ 동안 정보집합마다 누적 regret을 쌓고, 판정 때 라벨 $\ell(I)$(없음 포함)로 bucket의 분할 후보 $B_\ell=\{I\in B:\ell(I)=\ell\}$를 만든다. 후보마다(없음 포함) $\Delta(B;B_\ell)=M(R_{B_\ell})+M(R_{B\setminus B_\ell})-M(R_B)$가 $\varepsilon\lvert T_{s:t}\rvert+$잡음 항 이상이면 그 후보를 떼어 낸다.

- 이 꼴이면 정리 4–6이 그대로 성립한다.
- 순수 ASWISS의 "라벨이 두 종류 이상이면 나눈다"와의 차이: 라벨이 갈려도 이득이 잡음 안이면 나누지 않는다. 대신 정지 인증의 상한에 무리 수 배의 $\tau$가 들어간다.
- 구현에서 정할 것:
  - 멤버 표본(지금 16개)으로 $R_{B_\ell}$을 추정하는 방법. 증명 개요의 L4와 같은 문제다.
  - prior–posterior에 없음 무리의 시험을 더할지.

## 7. 수치 확인

`python agents/adaptive_buckets/aswiss/proof_experiments/delta_split_checks.py`
- 보조정리 A: 무작위 표본 2만 묶음에서 $\lvert\sum M(C_\ell)-\sum M(r_s)\rvert\le1.4\times10^{-14}$.
- 보조정리 3: 라벨이 맞는 무작위 무리 20만 묶음에서 "없음 포함 시험 합 − 다중 분할 이득"의 최솟값이 0이다. 없음을 빼면 최솟값이 −9.76이다.
- 4.3절과 (가-1)의 반례 값.
