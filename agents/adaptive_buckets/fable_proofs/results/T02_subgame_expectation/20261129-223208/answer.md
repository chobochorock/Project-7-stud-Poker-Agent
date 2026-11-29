# 보조정리 S1, 정리 S2, 오차 정의, S3 검토 결과 (BOUND_DIRECTIONS_KO.md 2절)

## 1. 결론

- **S1은 전체 순회와 동시 갱신에서 참이다. [증명]** 다만 문서 2.2절을 세 군데 고쳐야 한다: Bernstein 문턱도 상수배 불변이 아니고, ES에서는 $\Delta_I\to w_j\Delta_I$ 수정을 하면 안 되며, "epoch 일정은 전역이어도 된다"는 방식 E에서만 맞다.
- **S2의 집중 식과 상수 8은 맞다. [증명]** "$j\in S$ 조건 아래 독립"은 S1에서 따라 나오므로 따로 가정하지 않아도 된다. 반면 기댓값 식은 "선형성만"으로는 $\lvert S\rvert=s$ 조건부에서 성립하지 않는다. [반례]
- **오차는 분할과 작은 게임만의 함수여야 한다.** 실행 중에 잰 오차로는 S-b의 마지막 문장이 틀린다. S3은 분해 등식까지만 증명했고, S2에 해당하는 결과는 [미해결]이다.

## 2. 정확한 진술

### 2.1 공통 가정

- **가정 G1.** 뿌리에서 chance가 $j\in\{1,\dots,n\}$을 확률 $w_j>0$로 고르고 그 뒤 $G_j$가 진행된다.
- **가정 G2.** $G$의 모든 정보집합은 하나의 $G_j$ 안에 있다. 각 $G_j$는 perfect recall이다.
- **가정 G3.** 모든 bucket은 하나의 $G_j$ 안에 있다.
- **가정 A1 (학습).** 전체 순회, 동시 갱신, bucket RM($Q\leftarrow Q+r$) 또는 RM+($Q\leftarrow(Q+r)^+$)를 쓴다. $Q=0$에서 시작하고 $\sigma\propto Q^+$, $Q^+=0$이면 균등이다. 연산은 정확한 실수 연산이다.
- **가정 A2 (판정).** 방식 E이고 일정 $(t_k)$가 결정론적이다. bucket $B$의 분할 여부와 자식 구성은 $B$ 멤버들의 구간 자료와 고정 상수만의 함수다. 자식은 $Q=0$에서 시작한다.

### 2.2 보조정리 S1

- **(a) [증명]** G1, G2 아래 $G$의 모든 behavioral 프로필 $\sigma=(\sigma^1,\dots,\sigma^n)$에 대해 $\mathrm{NashConv}_G(\sigma)=\sum_jw_j\,\mathrm{NashConv}_{G_j}(\sigma^j)$다. 영합일 필요는 없다.
- **(b) [증명]** $I\subseteq G_j$이면 $r^{G,\sigma}(I,a)=w_j\,r^{G_j,\sigma^j}(I,a)$다. 따라서 $R_I,R_B,\psi(\cdot),H_B,e_I(\ell),M_I$가 모두 $w_j$배가 되고 확장 argmax는 같다.
- **(c) [증명]** G1–G3, A1, 고정 분할 아래 모든 $t$와 모든 bucket $B\subseteq G_j$에 대해 $\sigma^G_t(B)=\sigma^{G_j}_t(B)$, $Q^G_{B,t}=w_j\,Q^{G_j}_{B,t}$다. 구간 평균 전략 $\bar\sigma^W$도 같다.
- **(d) [증명]** A2에 더해 분할 규칙이 구간 자료의 양의 상수배에 불변이면, $G$의 분할 열을 $G_j$로 제한한 것은 $G_j$를 따로 돌린 분할 열과 같다. 규칙별 판정은 아래 표다.

| 규칙 (수렴 문서 1.3절) | $G$ 안에서 $I\subseteq G_j$의 값 | 불변인가 | 고치는 법 |
|---|---|---|---|
| 라벨 $\hat a_I=\arg\max_a\tilde R_I(a)$ | 같다 | 예 | – |
| 정규 $\theta=z\sqrt{\sum\tilde r^2}$ | $w_j\theta$ | 예 | – |
| Hoeffding $\theta=\Delta_I\sqrt{2n\ln(1/\delta_d)}$ | $\theta$ 그대로 | 아니오 | $\Delta_I\to w_j\Delta_I$ |
| Bernstein $\sqrt{2nV\ln(2/\delta_d)}+\tfrac{14}{3}\Delta_I\tfrac n{n-1}\ln(2/\delta_d)$ | 첫 항은 $w_j$배, 둘째 항은 그대로 | 아니오 | 둘째 항의 $\Delta_I\to w_j\Delta_I$ |
| 여유 라벨 집합 (수렴 문서 Lemma 9)의 $\eta_I$ | $\Delta_I$와 $N_A$에 의존 | 아니오 | 같은 수정, $N_A$는 고정 상수로 |

  - 고치지 않은 Hoeffding은 $G$ 안에서 문턱이 $1/w_j$배 엄격해져 분할이 늦어진다.
  - $w_j$를 따로 알 필요가 없는 수정: $\Delta_I$ 대신 $c_I=\Delta_I\cdot\max_{\sigma_{-i}}\pi^\sigma_{-i}(I)$를 쓴다. 전체 순회에서 $\lvert r_t(I,a)\rvert\le c_I$이므로 조건 (T)가 유지되고, $c^G_I=w_jc^{G_j}_I$다.
- **(e) [증명] 외부 표본추출.** 다음 두 가정을 둔다.
  - **가정 E1.** 반복 $t$마다 뿌리 결과 $j_t$를 한 번 뽑고 두 순회가 그것을 함께 쓴다.
  - **가정 E2.** 판정 시점은 전역 반복 수로 정해진 결정론적 시점이고, 규칙은 A2처럼 멤버 자료만 쓴다.

  $N_j(t)$를 $t$까지 $G_j$가 방문된 횟수라 하자. 뿌리 열 $\nu=(j_t)_t$를 조건으로 두면 다음이 성립한다.
  1. $G_j$들의 표(bucket 표, 분할, 구간 합)는 $j$에 대해 서로 독립이다.
  2. $G_j$의 표를 방문 횟수 순으로 늘어놓은 과정은 $G_j$ 하나에서 돌린 ES 학습과 분포가 같다. 단 판정은 방문 횟수 $N_j(t_k)$ 시점에 일어난다.

### 2.3 정리 S2

$\xi_j=\mathbf 1[j\in S]$로 쓴다. $D_j$는 작은 게임 $G_j$와 그 학습에 쓰인 무작위성을 묶은 것이다.

- **가정 H0.** $\Delta\mathrm{Err}_G=\sum_jw_j\xi_jY_j$. 분할되지 않은 작은 게임은 기여가 0이다.
- **가정 H1.** $(\xi_j,Y_j)$는 $D_j$만의 함수다.
- **가정 H2.** $D_1,\dots,D_n$이 독립이다.
- **가정 H3.** $Y_j$는 길이 $c$인 구간 안에 있다. $\lvert Y_j\rvert\le2\Delta$이면 $c=4\Delta$다.
- **가정 H4.** $\Pr(\xi_j=1)>0$인 모든 $j$에 대해 $\mathbb E[Y_j\mid\xi_j=1]\le\mu<0$이다. 등식 판은 $=\mu$다.

진술은 다음과 같다.

- **(i) [증명]** H0과 H4(등식)만으로 $\mathbb E[\Delta\mathrm{Err}_G]=\mu\sum_jw_j\Pr(j\in S)$다. $w_j\equiv1/n$이면 $\mu\,\mathbb E\lvert S\rvert/n$이다. 독립성은 필요 없다.
- **(ii) [증명]** H0–H2와 H4(등식) 아래 $\mathbb E[\Delta\mathrm{Err}_G\mid S=A]=\mu\sum_{j\in A}w_j$다. $w_j\equiv1/n$이면 $\mathbb E[\Delta\mathrm{Err}_G\mid\lvert S\rvert=s]=(s/n)\mu$다.
- **(ii′) [반례]** H2 없이 "$\mathbb E[Y_j\mid j\in S]=\mu$"만으로는 (ii)가 거짓이다. 3절 S2의 3단계에 $n=2$ 반례가 있다.
- **(iii) [증명]** H0–H4 아래 $\Pr(S=A)>0$인 모든 $A$에 대해
$$\Pr\big(\Delta\mathrm{Err}_G\ge0\mid S=A\big)\le\exp\!\Big(-\frac{2\mu^2}{c^2}\,s_{\mathrm{eff}}(A)\Big),\qquad s_{\mathrm{eff}}(A)=\frac{(\sum_{j\in A}w_j)^2}{\sum_{j\in A}w_j^2}.$$
  - $c=4\Delta$이면 $\exp(-s_{\mathrm{eff}}\mu^2/(8\Delta^2))$다. 문서의 상수 8은 맞다.
  - $w_j\equiv1/n$이면 $s_{\mathrm{eff}}=\lvert A\rvert$이고, 같은 상계가 $\lvert S\rvert=s$ 조건부에서도 성립한다.
  - 동일 분포는 필요 없다. 독립과 H4면 된다.
- **(iii′) [증명] 상수 개선.** 오차가 영합 게임의 NashConv이고 $\Delta$가 작은 게임 보상 폭의 상한이면 $\mathrm{NashConv}\in[0,\Delta]$다. 그래서 $c=2\Delta$이고 상계는 $\exp(-s_{\mathrm{eff}}\mu^2/(2\Delta^2))$다.
- **(iv) [증명] H1, H2가 언제 성립하는가.** S-a, G1–G3, A1, A2가 성립하고 오차가 $(\mathcal P^j,G_j)$만의 결정론적 함수이면 $(\xi_j,Y_j)=F(G_j,w_j)$다. 그래서 H1, H2가 성립하고, $w_j\equiv1/n$이면 독립 동일 분포다.
  - 여기에는 분할 규칙의 상수배 불변성이 필요 없다.
  - 불변성은 "작은 게임을 따로 돌려 잰 $\mu$가 큰 게임 안의 $\mu$와 같다"는 데에만 필요하다.
- **(v) [증명] ES판.** E1, E2 아래에서는 $\nu$를 조건으로 두어야 H1, H2가 성립한다. H4는 "거의 모든 $\nu$에 대해 $\mathbb E[Y_j\mid\xi_j=1,\nu]\le\mu$"로 강화해야 한다. 그러면 (iii)의 상계가 $\nu$ 조건부로, 따라서 $\nu$ 없이도 성립한다.

### 2.4 오차의 정의

- **$\mathrm{Err}^\*(\mathcal P;G)=\min_{\sigma\in\Sigma(\mathcal P)}\mathrm{NashConv}_G(\sigma)$** ($\Sigma(\mathcal P)$는 bucket 프로필의 집합). **[증명]** 세분에 대해 비증가이고 $\mathrm{Err}^\*(\mathcal P;G)=\sum_jw_j\mathrm{Err}^\*(\mathcal P^j;G_j)$다. 이 정의에서는 $Y_j\le0$이 항상 성립해 S2가 자명해진다.
- **$\mathrm{Err}_T(\mathcal P;G)$**: 분할 $\mathcal P$에서 $Q=0$부터 A1의 학습을 $T$반복 돌린 균등 평균 전략의 $\mathrm{NashConv}_G$. **[증명]** $\mathrm{Err}_T(\mathcal P;G)=\sum_jw_j\mathrm{Err}_T(\mathcal P^j;G_j)$이고 H0이 성립한다. $Y_j>0$일 수 있다.
- **[반례]** 실행 중 오차(연속한 epoch 평균 전략의 NashConv 차이)로는 H0, 곧 S-b의 마지막 문장이 틀린다.
- **판단.** 비교는 "같은 예산, 분할 전 분할 대 분할 후 분할"이어야 한다. 3절에 두 가지 방식을 적었다.

### 2.5 S3 (줄기가 있는 경우)

- **가정 T1.** 줄기가 아닌 모든 history는 부분 트리 $x\in X$의 뿌리 집합 $\mathrm{roots}(x)$ 중 정확히 하나에 접두사를 가진다.
- **가정 T2.** 모든 정보집합은 줄기 안에 있거나 하나의 부분 트리 안에 있다. perfect recall이다.
- **가정 T3 (줄기에 사적 정보가 없음).** 각 $x$와 각 플레이어 $i$에 대해 $\mathrm{roots}(x)$의 모든 history가 같은 $i$의 행동 열을 가진다.

진술은 다음과 같다. $\beta_i$는 $\sigma_{-i}$에 대한 $G$의 순수 최선 응답이다.

- **(a) [증명]** T1, T2 아래
$$\mathrm{NashConv}_G(\sigma)=\underbrace{\sum_i\sum_{I\in\text{줄기}}\pi_i^{\beta_i}(I)\,r^\sigma(I,\beta_i(I))}_{\text{줄기 항}}+\sum_i\sum_x\sum_{J\in\mathcal J_i(x)}\pi_i^{\beta_i}(J)\,g_i(J;\sigma).$$
  - $\mathcal J_i(x)$는 $\mathrm{roots}(x)$를 $i$의 행동 열로 나눈 것이다.
  - $g_i(J;\sigma)=\max_{\beta'}\sum_{h\in J}\pi^\sigma_{-i}(h)\big[u_i^h(\beta',\sigma_{-i})-u_i^h(\sigma)\big]\ge0$이고, $u_i^h$는 $h$에서 시작한 기대 보상이다.
  - 줄기 항은 $\mathrm{NashConv}_{G^{\mathrm T}[\sigma]}(\sigma^{\mathrm T})$ 이하다. $G^{\mathrm T}[\sigma]$는 각 뿌리 $h$를 보상 $u^h(\sigma)$인 단말로 바꾼 줄기 게임이다. 줄기 항은 음수일 수 있다.
- **(b) [증명]** T3까지 가정하면 $G_x$(뿌리 분포 $\pi_c(h)/\pi_c(x)$)가 $\sigma$와 무관하게 정해진다. $\mathrm{gap}_i^x$는 $G_x$에서 $i$의 최선 응답 이득이다. 그러면
$$\mathrm{NashConv}_G(\sigma)=\text{줄기 항}+\sum_i\sum_x\omega_i(x)\,\mathrm{gap}_i^x(\sigma^x),\qquad\omega_i(x)=\Pr\nolimits_{(\beta_i,\sigma_{-i})}(x\text{에 도달}),\quad\sum_x\omega_i(x)\le1,$$
$$\sum_x\pi^\sigma(x)\,\mathrm{NashConv}_{G_x}(\sigma^x)\ \le\ \mathrm{NashConv}_G(\sigma)\ \le\ \mathrm{NashConv}_{G^{\mathrm T}[\sigma]}(\sigma^{\mathrm T})+\sum_i\max_x\mathrm{gap}_i^x(\sigma^x).$$
- **(c) [반례]** $\mathrm{NashConv}_G(\sigma)\le\mathrm{NashConv}_{G^{\mathrm T}[\sigma]}(\sigma^{\mathrm T})+\sum_x\pi^\sigma(x)\mathrm{NashConv}_{G_x}(\sigma^x)$는 거짓이다.
- **(d) [증명]** 줄기 전략을 고정하면(학습하지 않으면) 줄기 결정은 chance가 되고, T3 없이도 S1이 $w_x=\pi^{\sigma^{\mathrm T}}(x)$로 그대로 적용된다.
- **(e) [미해결]** 줄기도 학습하는 경우의 S1(c)와 S2.

## 3. 증명 또는 반례

### S1(a)

1. G1로 $u_i^G(\sigma)=\sum_jw_ju_i^j(\sigma^j)$다.
2. G2로 플레이어 $i$의 전략 집합은 $G_j$별 전략 집합의 곱이다.
3. $w_j\ge0$이고 항마다 변수가 갈리므로 $\max_{\sigma_i'}\sum_jw_ju_i^j(\sigma_i'^j,\sigma_{-i}^j)=\sum_jw_j\max_{\sigma_i'^j}u_i^j(\sigma_i'^j,\sigma_{-i}^j)$다.
4. $i$에 대해 더하고 1을 뺀다. □

### S1(b)

1. $r^\sigma(I,a)=\sum_{h\in I}\pi^\sigma_{-i}(h)\big[u_i^h(a)-\sum_b\sigma(I,b)u_i^h(b)\big]$로 쓴다.
2. $h\in G_j$의 chance 도달확률은 $G$에서 $w_j$배다. 플레이어 도달확률과 $u_i^h$는 같다.
3. 그래서 $r$이 $w_j$배다. 합, $\psi$, $\max$, $\min$은 양의 상수배와 교환하므로 나머지 양도 $w_j$배다. □

### S1(c)

1. **상수배 불변성.** $c>0$이면 $(cQ+cr)^+=c(Q+r)^+$, $cQ+cr=c(Q+r)$다. $(cQ)^+=cQ^+$이므로 $\sigma\propto Q^+$가 같고, "$Q^+=0$"도 같이 성립해 균등 규칙이 같이 적용된다.
2. **귀납 가정.** 시각 $t$에 모든 $B\subseteq G_j$에서 $Q^G_{B,t}=w_jQ^{G_j}_{B,t}$다. $t=0$에서는 둘 다 0이다.
3. 1로 $\sigma^G_t$와 $\sigma^{G_j}_t$는 $G_j$ 위에서 같다. (b)와 G3으로 $r^G_t(B)=w_jr^{G_j}_t(B)$다.
4. 1로 $Q^G_{B,t+1}=w_jQ^{G_j}_{B,t+1}$다.
5. 평균 전략의 가중인 자기 도달확률에는 chance가 없으므로 $\bar\sigma^W$도 같다. □

### S1(d)

1. epoch $k$ 시작에 분할과 $Q$의 비례 관계가 맞다고 하자. (c)로 epoch 안의 궤적이 같다.
2. 구간 자료는 $\tilde R_I\to w_j\tilde R_I$, $\sum\tilde r^2\to w_j^2\sum\tilde r^2$, $V\to w_j^2V$로 바뀌고 $n$은 같다.
3. 라벨 조건 $\tilde R_I(\hat a)>\theta_I$는 $\theta^G_I=w_j\theta^{G_j}_I$일 때에만 두 실행에서 같은 조건이다. 2.2절 표의 각 줄은 2를 대입한 것이다.
4. 라벨이 같으면 분할이 같고, 자식은 양쪽 모두 $Q=0$이다. 귀납이 이어진다. □

### S1(e)

1. E1로 $\tilde r^G_t(I,\cdot)=\mathbf 1[j_t=j]\cdot(\text{$G_j$에서의 ES 표본 후회})$다. $w_j$는 곱해지지 않는다. 기댓값은 $w_jr^{G_j}$로 (b)와 맞는다.
2. 반복 $t$의 내부 표본은 $G_{j_t}$의 현재 표에만 의존해 뽑힌다. 그 표는 $j_u=j_t$인 과거 반복들만의 함수다.
3. 그래서 $\nu$ 조건부 결합 분포는 $\prod_j\prod_m\kappa_j(\text{$G_j$의 $m$번째 방문 표본}\mid\text{$G_j$의 직전 표})$로 인수분해된다. $\kappa_j$는 $G_j$ 단독 ES의 전이 확률이다.
4. 인수분해에서 독립과 분포 일치가 나온다. E2로 판정은 $G_j$의 표와 $N_j(t_k)$만의 함수다. □

전체 순회와 달라지는 점은 다음과 같다.
- 시간이 바뀐다. $G_j$의 epoch 길이는 $N_j(t_{k+1})-N_j(t_k)\sim\mathrm{Bin}(L_k,w_j)$다.
- 방문 수 $n$으로 쓴 세 검정(정규, 구현형 Hoeffding, 구현형 Bernstein)은 고치지 않아도 단독 실행과 같다. 여기서 $\Delta_I\to w_j\Delta_I$로 바꾸면 오히려 어긋난다. Bernstein의 $V$는 방문한 반복들만으로 계산한다고 가정했다.
- $N_j$들은 다항분포라 서로 종속이다. 독립은 $\nu$ 조건부로만 성립한다.
- E1이 없으면(두 순회가 뿌리를 따로 뽑으면) $G_j$ 안에서는 한쪽 플레이어만 갱신되는 반복이 섞인다. 독립은 유지되지만 단독 동시 갱신 ES와 같지 않다.

### S2

1. **(i).** $\mathbb E[\xi_jY_j]=\Pr(\xi_j=1)\,\mathbb E[Y_j\mid\xi_j=1]=\mu\Pr(\xi_j=1)$이다. H0과 선형성으로 끝난다.
2. **조건부 독립 (핵심 단계).** H1, H2 아래 $\{S=A\}=\bigcap_{j\in A}\{\xi_j=1\}\cap\bigcap_{j\notin A}\{\xi_j=0\}$이고 쌍 $(\xi_j,Y_j)$들이 독립이다. 그래서
$$\Pr\Big(\bigcap_{j\in A}\{Y_j\in C_j\}\ \Big|\ S=A\Big)=\frac{\prod_{j\in A}\Pr(Y_j\in C_j,\xi_j=1)\prod_{j\notin A}\Pr(\xi_j=0)}{\prod_{j\in A}\Pr(\xi_j=1)\prod_{j\notin A}\Pr(\xi_j=0)}=\prod_{j\in A}\Pr(Y_j\in C_j\mid\xi_j=1).$$
   곧 $S=A$ 조건 아래 $(Y_j)_{j\in A}$는 독립이고 각각의 분포는 $\mathcal L(Y_j\mid\xi_j=1)$이다. 선택이 작은 게임마다 따로 일어나면 선택은 독립을 깨지 않는다.
3. **(ii).** 2에서 $\mathbb E[Y_j\mid S=A]=\mu$($j\in A$)다. $A$에 대해 평균한다.
4. **(iii).** $S=A$ 조건 아래 Hoeffding 부등식(Hoeffding 1963)을 $w_jY_j$(구간 길이 $w_jc$)에 쓴다. $\{\sum_Aw_jY_j\ge0\}\subseteq\{\sum_Aw_j(Y_j-\mathbb EY_j)\ge\lvert\mu\rvert\sum_Aw_j\}$이므로 확률은 $\exp(-2\mu^2(\sum_Aw_j)^2/(c^2\sum_Aw_j^2))$ 이하다. $w_j\equiv1/n$이면 상계가 $\lvert A\rvert$에만 의존하므로 $\lvert S\rvert=s$ 조건부로 평균해도 같다.
5. **(iii′).** 영합이면 $\mathrm{NashConv}(\sigma)=\max_\beta u_1(\beta,\sigma_2)-\min_\beta u_1(\sigma_1,\beta)\le\Delta$다.
6. **(iv).** S1(c), (d)의 귀납은 분할 규칙이 불변이 아니어도 "$G$의 궤적을 $G_j$로 제한한 것은 $(G_j,w_j)$와 일정만의 함수"임을 준다. 규칙이 $B$의 멤버 자료만 쓰기 때문이다. 오차가 $(\mathcal P^j,G_j)$의 함수이므로 $Y_j$도 그렇다.
7. **(v).** S1(e)로 $\nu$ 조건부에서 H1, H2가 성립한다. 4를 $\nu$ 조건부로 쓰고 $\nu$에 대해 평균한다. □

**반례와 선택 편향의 예.**

1. **(ii′)의 반례, $n=2$, $w_j=1/2$. [반례]** 공유된 무작위성이 있어 H2가 깨지는 경우다.
   - 확률 $1/2$: $S=\{1,2\}$, $Y_1=Y_2=+1$.
   - 확률 $1/4$: $S=\{1\}$, $Y_1=-5$. 확률 $1/4$: $S=\{2\}$, $Y_2=-5$.
   - $\mathbb E[Y_j\mid j\in S]=-1=\mu$이고 $\lvert Y_j\rvert\le5$다.
   - $\mathbb E[\Delta\mathrm{Err}_G\mid\lvert S\rvert=2]=+1$인데 문서의 식은 $(s/n)\mu=-1$을 준다.
   - $\Pr(\Delta\mathrm{Err}_G\ge0\mid\lvert S\rvert=2)=1$인데 문서의 상계는 $0.961$이다.
   - 조건 없는 기댓값은 $-3/4=\mu\,\mathbb E\lvert S\rvert/n$으로 (i)와 맞는다.
2. **H1, H2를 깨는 실제 경로.**
   - 방식 G의 게이트는 $\tilde C^W=\sum_jw_j\tilde C^W_j$라는 전역 양을 쓴다. 판정 시점이 모든 작은 게임의 함수가 되어 H1을 보일 수 없다. 작은 게임별 게이트(문턱 $w_j\varepsilon_g$)로 바꾸면 된다.
   - ES에서 $\nu$를 조건으로 두지 않는 경우.
   - 작은 게임의 크기가 무작위인데 문턱에 전역 $N_A$를 쓰는 경우.
   - 전체 분할 수에 전역 한도를 두는 경우.
3. **$\mu$의 선택 편향.** H4의 $\mu$는 "그 규칙이 그 시점에 실제로 분할한 작은 게임"에 대한 조건부 평균이다. 아무 작은 게임이나 강제로 분할해서 잰 평균과 다를 수 있다.
   - 예: 작은 게임의 90%는 강제 분할 시 $Y=-1$이지만 규칙이 분할하지 않고, 10%는 $Y=+1$이고 규칙이 분할한다고 하자.
   - 강제 분할 평균은 $-0.8$이지만 $\mathbb E[Y\mid j\in S]=+1$이다. $s\ge1$이면 큰 게임의 오차는 항상 오른다.

### 오차의 정의

1. **$\mathrm{Err}^\*$의 단조성.** $\mathcal P'$가 $\mathcal P$의 세분이면 $\Sigma(\mathcal P)\subseteq\Sigma(\mathcal P')$다. 더 큰 집합 위의 최솟값은 더 작거나 같다. NashConv는 연속이고 $\Sigma(\mathcal P)$는 compact라 최솟값이 있다. 분해는 S1(a)와 $\Sigma(\mathcal P)=\prod_j\Sigma(\mathcal P^j)$에서 나온다.
2. **$\mathrm{Err}_T$의 분해.** S1(c)로 평균 전략이 같고 S1(a)로 NashConv가 갈린다. 분할이 같으면 $\mathrm{Err}_T$가 같으므로 H0이 성립한다.
3. **ES에서의 $\mathrm{Err}_T$.** 출력이 무작위이고, 큰 게임의 예산 $T$가 $G_j$에는 $N_j(T)$로 들어간다. 분해는 $\nu$ 조건부로 $\sum_jw_j\mathrm{Err}_{N_j(T)}(\mathcal P^j;G_j)$ 꼴이다. 오차를 재는 학습은 전체 순회로 하는 것을 권한다.
4. **비교 방식.** 다음 둘 중 하나로 $Y_j$를 정의해야 H0이 맞다.
   - **새로 돌리기:** $Y_j=\mathrm{Err}_T(\mathcal P^j_{\text{후}};G_j)-\mathrm{Err}_T(\mathcal P^j_{\text{전}};G_j)$.
   - **이어 돌리기:** 같은 실행을 그 판정에서 분할한 것과 분할을 막은 것으로 나눠 같은 길이만큼 더 돌린 출력의 차이. S1(c), (d)로 분할되지 않은 작은 게임의 궤적은 두 실행에서 같으므로 $Y_j=0$이다.
   - 두 정의의 $\mu$는 다른 값이고, 둘 다 예산에 의존한다. 자식이 $Q=0$에서 다시 시작하므로 짧은 예산에서는 $\mu>0$일 수 있다.

### S3

1. **(a).** 수렴 문서 Lemma 7의 합을 줄기 정보집합과 부분 트리 정보집합으로 나눈다.
2. T2와 perfect recall로 부분 트리 $x$ 안 $i$의 정보집합은 하나의 $J\in\mathcal J_i(x)$ 아래에 있다. Lemma 7 증명 1단계의 성능 차이 항등식을 $J$ 아래 숲에 가중 $\pi^\sigma_{-i}(h)$로 쓰면, $J$ 아래 항들의 합은 $\pi_i^{\beta_i}(J)\sum_{h\in J}\pi^\sigma_{-i}(h)[u_i^h(\beta_i,\sigma_{-i})-u_i^h(\sigma)]$다.
3. $\pi_i^{\beta_i}(J)=1$이면 $\beta_i$는 $J$ 아래에서 최적이어야 한다. 아니면 $u_i(\beta_i,\sigma_{-i})$를 올릴 수 있다. 그래서 대괄호 합은 $g_i(J;\sigma)$다.
4. 줄기 항은 $\sum_i[u_i(\beta_i^{\mathrm T}\sigma_i,\sigma_{-i})-u_i(\sigma)]$와 같다. $\beta_i^{\mathrm T}\sigma_i$는 줄기에서 $\beta_i$, 부분 트리에서 $\sigma_i$를 쓰는 전략이다. 이것은 줄기 게임에서의 한 이탈이므로 줄기 게임 NashConv 이하다.
5. **(b).** T3이면 $\pi^\sigma_{-i}(h)=\pi_c(h)\,\pi^\sigma_{\text{상대}}(x)$이므로 $g_i=\pi_c(x)\pi^\sigma_{\text{상대}}(x)\,\mathrm{gap}_i^x$다. $\omega_i(x)$는 한 프로필 아래 서로소인 사건들의 확률이라 합이 1 이하다.
6. 하한: "줄기에서 $\sigma_i$, 부분 트리에서 최선 응답"이라는 이탈의 이득이 $\sum_x\pi^\sigma(x)\mathrm{gap}_i^x$다. 상한: 4와 $\sum_x\omega_i(x)\le1$.
7. **(c)의 반례 (가장 작은 예).** 플레이어 하나. $J$에서 L → 0, R → $K$. $K$에서 c → 1, d → −10. $\sigma$: $J$=L, $K$=d.
   - $\mathrm{NashConv}_G=1$, 줄기 게임 NashConv $=\max(0,-10)-0=0$, $\pi^\sigma(R)\cdot\mathrm{NashConv}_{G_R}=0\cdot11=0$.
   - 올바른 분해는 줄기 항 $-10$ 더하기 $\omega(R)\cdot\mathrm{gap}_R=1\cdot11$이다.
   - 수렴 문서 명제 B4(a)와 같은 현상이다.
8. **결합 항.** $\mathrm{NashConv}_G-\mathrm{NashConv}_{G^{\mathrm T}[\sigma]}-\sum_x\pi^\sigma(x)\mathrm{NashConv}_{G_x}=\sum_i\sum_x(\omega_i(x)-\pi^\sigma(x))\,\mathrm{gap}_i^x-(\text{줄기 게임 NashConv}-\text{줄기 항})$다. 첫 항은 최선 응답이 더 착취하기 쉬운 부분 트리로 도달을 옮기는 효과이고, 둘째 항은 그 대가다.
9. **(d).** 줄기 전략이 고정이면 줄기의 결정 노드는 chance 노드다. T2로 두 플레이어 모두 $x$를 알므로 G1–G3이 성립한다.
10. **(e)에서 막히는 곳.**
    - 가중 $\omega_i(x)$가 최선 응답에 달려 있어 $\mathrm{Err}_G$가 고정 가중 평균이 아니다(H0이 깨진다). 공개 chance가 $x=(a,c)$ 꼴이면 $\omega_i(a,c)=\omega_i(a)\,p(c\mid a)$라서, $a$를 고정한 안쪽 합만 S1 꼴이다.
    - 부분 트리 $x$에서 $i$의 후회에는 $\pi_c(x)\pi^{\sigma_t}_{\text{상대}}(x)$가 곱해진다. 이 값이 $t$에 따라 바뀌므로 S1(c)의 상수배 불변성을 쓸 수 없다. 줄기의 후회는 부분 트리의 현재 가치에 의존한다. 그래서 H1, H2가 깨진다.
    - T3이 없으면(7-stud처럼 줄기에 사적 정보가 있으면) $\pi_i^{\beta_i}(J)$가 $J$마다 달라, 부분 트리 항을 $\sigma$가 만든 뿌리 분포의 부분 게임 NashConv로 묶을 수 없다. $\pi_i^\sigma(J)=0$이지만 $\pi_i^{\beta_i}(J)=1$인 $J$가 있을 수 있다.

### 수치 확인

스크립트는 `s1_s2_checks/`에 있다. 큰 게임은 Kuhn 꼴 작은 게임 3개(3장·ante 1·bet 1, 3장·ante 1·bet 3, 4장·ante 2·bet 1)를 뿌리 chance로 묶었고, 정보집합은 40개다.

- **S1(a).** 무작위 프로필 200개에서 $\lvert\mathrm{NashConv}_G-\sum_jw_j\mathrm{NashConv}_{G_j}\rvert$의 최댓값을 계산했다. $w=(0.5,0.3,0.2)$에서 $4.4\times10^{-16}$이다.
- **S1(b).** 같은 프로필에서 $\lvert r^G-w_jr^{G_j}\rvert$의 최댓값은 $1.1\times10^{-16}$이다.
- **S1(c), 유리수 연산.** $w=(1/2,3/10,1/5)$, RM과 RM+, 분할 두 가지(카드를 모두 묶음 / 낮은 두 카드만 묶음), 7–9반복. $\sigma_t$가 같고 $Q^G=w_jQ^{G_j}$이며 평균 전략의 NashConv 분해가 정확히 맞는다.
- **S1(c), 부동소수.** $w=(1/2,1/4,1/4)$, 3000반복. 비트 단위로 같다. $\mathrm{NashConv}_G(\bar\sigma)=\sum_jw_j\mathrm{NashConv}_{G_j}=0.242601105464$(RM+), $0.255709655082$(RM).
- **S1(d).** $w=(1/2,1/4,1/4)$, 방식 E($L_0=16$, 두 배, 11 epoch). 분할 열을 단독 실행과 비교했다.
  - 정규 검정: 모두 같다.
  - 문서대로의 Hoeffding: epoch 3, 3, 4에서 처음 어긋난다. $G_1$의 bucket 수는 큰 게임 안에서 $[4,4,4,4,4,4,4,4,6,6,7]$, 단독에서 $[4,4,4,6,6,7,7,8,8,8,10]$이다.
  - 문서대로의 Bernstein: epoch 3, 3, 3에서 처음 어긋난다.
  - $\Delta_I\to w_j\Delta_I$로 고친 두 검정: 모두 같다. 보상이 무작위인 작은 게임에서도 같은 결과다.
- **S1(e).** $w=(0.5,0.3,0.2)$, ES 2만 반복, 뿌리 표본 공유. 큰 게임 안 $G_j$의 $Q$, $\tilde R$, $\sum\tilde r^2$, 방문 수가 같은 내부 난수로 $N_j$번 돌린 단독 실행과 비트 단위로 같다. $N_j=9959,5964,4077$이다.
- **S2 상수.** $Y=\pm2\Delta$ 두 점 분포에서 $\Pr(\sum Y\ge0)$을 이항분포로 정확히 계산했다($s\le60$, 49개 평균값). $\exp(-s\mu^2/(8\Delta^2))$를 넘는 경우는 없다. (ii′) 반례의 값들은 유리수로 열거해 확인했다.
- **(iii′).** Kuhn(ante 1, bet 3)에서 무작위 프로필 2000개의 NashConv 최댓값은 4.61이고 보상 폭은 $\Delta=8$이다.
- **$\mathrm{Err}_T$ 분해.** $T=300$에서 $\mathrm{Err}_T(G)=\sum_jw_j\mathrm{Err}_T(G_j)=0.958680555556$이다.
- **실행 중 오차.** $G_0$는 epoch 4 이후 분할이 없는데 epoch 평균의 NashConv가 $0.0169\to0.0110\to0.0043\to0.0026\to0.0023$으로 바뀐다. H0이 깨진다.
- **$Y_j$의 부호.** 보상이 무작위인 Kuhn 꼴 게임 300개에서, 정규 검정으로 첫 판정($L=64$)에 분할된 286개의 $Y_j$를 새로 돌리기($T=512$)로 계산했다. 평균 $-0.109$(표준오차 $0.009$), 표준편차 $0.144$, $Y_j>0$인 비율 $19.9\%$, 최댓값 $+0.342$다.
- **S3.** 줄기(플레이어 1의 공개 선택 2개) + 공개 chance 2개 + 작은 게임 4개인 게임, 무작위 프로필 300개.
  - (b)의 등식 오차는 최대 $2.2\times10^{-16}$이고 (b)의 두 부등식 위반은 0건이다.
  - (c)의 거짓 상계는 103건에서 깨지고 최대 초과는 $0.249$다.
  - 같은 게임에서 bucket RM+ 500반복을 돌리면 부분 트리 전략이 단독 실행과 최대 1.0만큼 다르다.

## 4. 빈틈과 확인하지 못한 것

**첨부 문서에서 고칠 곳.**

| 위치 | 문제 | 근거 |
|---|---|---|
| BOUND_DIRECTIONS 2.2절 S1의 4 | Bernstein이 빠졌다. 둘째 항이 불변이 아니다. | S1(d) |
| 같은 곳 | "$\Delta_I\to w_j\Delta_I$" 수정은 전체 순회에서만 맞다. ES에서는 하면 안 된다. | S1(e) |
| 같은 곳 | "epoch 일정은 전역이어도 된다"는 방식 E에서만 맞다. 방식 G의 게이트는 작은 게임들을 묶는다. | S2 반례 2 |
| 2.2절 ES 항목 | "방문 열을 조건으로 두면 그대로"는 가정 E1이 있어야 하고, 판정 시점이 $N_j(t_k)$로 바뀐다. | S1(e) |
| 2.3절 검토 메모 첫 줄 | "기댓값 부분은 선형성만 쓴다"는 조건 없는 기댓값에만 맞다. | S2 (i), (ii′) |
| 2.3절 가정 S-b | $\lvert Y_j\rvert\le2\Delta$는 맞지만 느슨하다. 영합이면 $\lvert Y_j\rvert\le\Delta$다. | S2 (iii′) |
| 2.3절 가정 S-b 마지막 문장 | 오차가 분할만의 함수일 때만 맞다. 실행 중 오차로는 틀린다. | 오차의 정의 |

**확인하지 못한 것.**

- **부동소수 연산.** S1(c)는 정확한 연산에서만 등식이다. $w=(0.5,0.3,0.2)$와 "낮은 두 카드를 묶은 분할"에서는 부동소수 궤적이 두 번째 반복부터 갈렸다.
  - 원인: 정확한 값이 $Q=0$인 bucket에서 큰 게임 쪽 계산이 $6.9\times10^{-18}$을 냈다. 그래서 균등 대신 순수 전략이 나왔다.
  - 3000반복 뒤 $\mathrm{NashConv}_G(\bar\sigma)=0.227616$, 단독 합은 $0.227585$였다.
  - 구현에서 등식을 기대하려면 $w_j$를 2의 거듭제곱으로 두거나 $Q^+$에 상대 문턱을 둬야 한다.
- **$\mu<0$ 자체는 증명하지 않았다.** H4는 경험적 가정이다. 위 300개 실험은 한 분포, 한 규칙, 한 예산의 값이다.
- **Hoeffding 상계는 그 실험 값에서 거의 공허하다.** $\mu=-0.109$, $\Delta\approx2$이면 지수는 $s\mu^2/(2\Delta^2)\approx0.0015\,s$다.
- **교대 갱신, 선형 평균.** S1(c)의 귀납이 그대로 통한다고 보지만 수치 확인은 하지 않았다. [스케치]
- **방식 G.** 전역 게이트가 H1의 증명을 막는다는 것만 보였다. 그 때문에 S2의 결론이 실제로 깨지는 게임 예는 만들지 않았다.
- **ES판 H4.** "모든 $\nu$에 대해 평균이 $\mu$ 이하"는 강한 가정이다. $N_j$가 작은 $\nu$에서는 깨질 수 있다. 확인하지 않았다.
- **S3 (e).** [미해결]
- **문헌.** S3 10단계의 셋째 항목(믿음이 고정된 부분 게임의 착취 가능성이 전체 게임의 착취 가능성을 묶지 못함)은 부분 게임 풀이 문헌에 알려진 것으로 기억한다: Burch, Johanson, Bowling 2014; Brown, Sandholm 2017 [서지 미확인]. 분할을 세분해도 오차가 오를 수 있다는 것은 수렴 문서 참고문헌의 Waugh 외 2009와 같은 현상이다.

## 5. 다음에 해 볼 것

1. **S2를 분산 기반으로 바꾼다.** 2단계의 조건부 독립은 그대로 쓰고 Hoeffding 대신 Bernstein 부등식을 쓴다. 지수는 $s\mu^2/(2v+\tfrac23b\lvert\mu\rvert)$ 꼴이다($v$는 $Y_j$의 조건부 분산, $b$는 $Y_j-\mathbb EY_j$의 상한). 위 실험 값($v\approx0.021$, $b\approx2.1$)이면 약 $0.06\,s$로 Hoeffding의 40배쯤이다. [스케치]
2. **$\mu$ 실험의 정의를 맞춘다.** 실제 규칙과 판정 시점으로 선택하고, $Y_j$는 새로 돌리기와 이어 돌리기 두 방식으로 재고, 예산 $T$에 대한 곡선을 본다.
3. **S3: 줄기를 epoch 안에서 고정하는 변형을 본다.** 줄기 전략을 epoch 끝에서만 갱신하면 epoch 안에서는 S3(d)로 S1이 정확히 성립한다. 줄기 갱신이 수렴을 유지하는지는 따로 증명해야 한다. [미해결]
4. **방향 B와 잇는다.** 큰 게임에서 $M_I\le w_jL$이므로 U1의 첫 부등식에서 $H_B\le w_jL(\sum_{I\in B}\Delta_I-\max_{I\in B}\Delta_I)$다. 그래서 정리 U3의 $U_\Delta(\mathcal P)$를 $\sum_jw_jU_\Delta(\mathcal P^j)$로 줄일 수 있다. [증명: 대입 한 줄]
5. **방식 G를 작은 게임별 게이트(문턱 $w_j\varepsilon_g$)로 바꾼 판에서 S1(d)를 다시 확인한다.**
