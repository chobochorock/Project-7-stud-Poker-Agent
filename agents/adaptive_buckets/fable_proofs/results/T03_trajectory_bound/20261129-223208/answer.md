# `BOUND_DIRECTIONS_KO.md` 1절(방향 B) 검토와 보강

## 1. 결론

- U1, U2, U3, U4의 증명은 모두 맞다. U1의 상수 1은 더 줄일 수 없다. $H_B=L(\sum_{I\in B}\Delta_I-\max_{I\in B}\Delta_I)$가 정확히 성립하는 게임과 RM+ 궤적이 있다.
- 문서에서 고칠 곳이 두 군데 있다.
  - U3의 마지막 항 $U_\Delta(\mathcal P_k)$는 대개 자명한 상한 $\mathrm{NashConv}\le\Delta_{\text{뿌리}}$보다 크다. Kuhn poker에서 18 대 4다.
  - U5 스케치의 이득 계산이 틀렸다. $\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert=N_A+2>N$이므로 문서의 식으로는 Azuma판보다 작아지지 않는다. "한 번의 순회가 방문하는 정보집합 수의 최댓값" $\nu$를 쓰면 약 $0.63\sqrt{\nu/N}$배가 된다.
- 마지막 분할 시점 $t^\*$에는 게임과 무관한 상한이 없다(하한 $\gtrsim\ln(1/\delta)/\varepsilon^2$). 게임 보수만으로 정해지는 margin 가정 (G) 아래에서는 $t^\*<4\max(L^\circ,L_0)$, $L^\circ\approx2048D_0^2\lambda/\gamma^2$를 증명했다. 다만 (G)는 좁은 가정이고, 일반 게임의 $t^\*$는 여전히 [미해결]이다.

## 2. 정확한 진술

기호는 두 첨부 문서를 따른다. 새 기호는 다음 넷이다.

- $c_I=\Delta_IM_I$, $k_B=\lvert A_B\rvert$, $c_e=e/(e-1)\approx1.582$.
- $\Delta_{\text{뿌리}}$: 게임 전체 보수의 최댓값과 최솟값의 차이.
- $\nu_i$: 플레이어 $i$가 순회자인 ES 순회 한 번이 방문할 수 있는 $i$의 정보집합 수의 최댓값. $\nu=\nu_1+\nu_2$.
- $\lambda(t)=\ln\frac{\pi^2N_A(1+\log_2t)^2}{3\delta}$: 수렴 문서 Lemma 4의 로그 항.

### 2.1 검토 결과 (작업 1)

| 대상 | 판정 | 덧붙일 것 |
|---|---|---|
| U1 | 맞음 [증명] | 1단계의 세 경우 모두 상수 1로 성립한다. 둘째 부등식은 $\sum c-\max c=\min_J\sum_{I\ne J}c_I$이므로 사슬 그대로 성립한다. |
| U2 | 맞음 [증명] | 없음. |
| U3 | 맞음 [증명] | 숨은 조건은 아래 세 가지다. 수치적으로는 대개 자명한 상한보다 크다(3.1절). |
| U4 | 맞음 [증명] | 사건 $\mathcal E_\delta$ 하나가 모든 구간과 모든 정보집합 묶음을 동시에 덮는다. |
| U5 스케치 | 분산 상한은 맞음, 이득 계산은 틀림 | 정리 C로 대체한다. |

U3에 숨은 조건 세 가지:
1. 자식 bucket이 $Q=0$에서 시작해야 한다. 부모 표를 상속하면(수렴 문서 Remark 3.4) $D_B$ 자리에 $\mathcal P_0$의 조상 bucket의 $D$가 들어간다.
2. $\tau$는 "나뉜 bucket의 수"로 세어야 한다. 판정 횟수로 세어도 부등식은 성립하지만 더 약하다.
3. 역치 조건 (T)는 쓰이지 않는다.

### 2.2 새로 증명한 것

**명제 A (U1 보강) [증명].** 임의의 구간, bucket, 궤적에 대해
$$H_B\le\min\Big\{\sum_{I\in B}c_I-\max_{I\in B}c_I,\ \Big(1-\frac1{k_B}\Big)\sum_{I\in B}c_I\Big\}.$$
멤버 수가 행동 수보다 많으면 둘째 항이 더 작다. 이 상한도 세분에 대해 비증가이고 단독 bucket에서 0이다.

**명제 B (U1은 최선) [증명, 계산 확인].** 다음 한 플레이어 게임에서 전체 순회 bucket RM+의 모든 구간에 대해 $H_B=L(\sum_{I\in B}\Delta_I-\max_{I\in B}\Delta_I)$가 등호로 성립한다. 즉 $c=1$이다.
- 게임: 뿌리에서 플레이어가 $j\in\{1,\dots,k\}$를 고르면 정보집합 $I_j$로 간다. $I_j$의 행동은 $k$개이고, 행동 $j$의 보수는 $\Delta$, 나머지는 0이다. $B=\{I_1,\dots,I_k\}$, 뿌리는 단독 bucket이다.
- 멤버가 둘이고 $\Delta_1>\Delta_2$인 변형에서도 $(0,L]$에서 $H_B=L\Delta_2$로 등호다.
- 멤버가 $k$의 배수이면 명제 A의 둘째 항도 등호다.

**정리 C (U5: 분산 적응형 반경) [증명].** 가정은 (S2)뿐이다. 다음을 둔다.
$$Q_{I,a}(t)=\sum_{u\le t}\tilde r_u(I,a)^2,\qquad\bar V_{I,a}(t)=c_e\Big(Q_{I,a}(t)+\Delta_I^2\ln\frac{2N_A}\delta\Big),$$
$$x_{I,a}(t)=\ln\frac{2\pi^2N_A\big(2+\log_2(\bar V_{I,a}(t)/\Delta_I^2)\big)^2}{3\delta},\qquad\varepsilon^F_{I,a}(t)=2\sqrt{\bar V_{I,a}(t)\,x_{I,a}(t)}+\tfrac23\Delta_I\,x_{I,a}(t).$$
그러면 사건 $\mathcal E^F_\delta$ = {모든 $I,a,t$에서 $\lvert\sum_{u\le t}(\tilde r_u-r_u)(I,a)\rvert\le\varepsilon^F_{I,a}(t)$}의 확률은 $1-\delta$ 이상이다.
- 그 위에서 모든 구간 $W=(s,t]$에 대해 $\lvert R^W_I(a)-\tilde R^W_I(a)\rvert\le2\varepsilon^F_{I,a}(t)$다.
- $Q_{I,a}(t)\le\Delta_I^2n_I(t)$이므로 방문 수 $n_I$만으로 쓴 반경도 성립한다.
- U4, U3, 수렴 문서 정리 1·2′는 $\varepsilon_I$를 $\varepsilon^F_I=\max_a\varepsilon^F_{I,a}$로, $\mathcal E_\delta$를 $\mathcal E^F_\delta$로 바꿔도 그대로 성립한다.

**따름정리 C′ (크기) [증명].** $x_{\max}=\ln\frac{2\pi^2N_A(2+\log_2(c_e(t+\ln(2N_A/\delta))))^2}{3\delta}$로 두면
$$\frac1L\sum_I\varepsilon^F_I(t)\le\frac{\Delta_{\max}}L\Big[2\sqrt{c_e\,x_{\max}\,N\big(\nu t+N\ln\tfrac{2N_A}\delta\big)}+\tfrac23Nx_{\max}\Big].$$
- $t\le2L$이고 $L\gg(N/\nu)\ln(N_A/\delta)$이면 주항은 $2\Delta_{\max}\sqrt{2c_e\,x_{\max}\,N\nu/L}$다.
- Azuma판은 $\Delta_I\equiv\Delta$일 때 $4N\Delta\sqrt{2\lambda(t)/L}$다. 비는 $\frac{\sqrt{c_e}}2\sqrt{\nu/N}\approx0.63\sqrt{\nu/N}$이다(로그 항의 비는 1에 가깝다).
- 요청한 변수로 쓰면 $\nu\le\min(N,\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert)=N$뿐이라 비가 $0.63$ 이상 $1$ 근처다. **$\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert$로는 이득을 적을 수 없다.** $\delta$는 로그 안에만 들어간다.

**명제 D (멤버 표본만 볼 때) [증명].** 구간 $W=(s,t]$와 bucket $B$를 고정하고 다음을 가정한다.
- (가정 M1) 시점 $s$에 정해진 확률 $p_I>0$($\sum_{I\in B}p_I=1$)로 멤버 $J_1,\dots,J_n$을 독립 복원 추출한다. 추출 난수는 학습 난수와 독립이다. 뽑힌 멤버의 $p_I$를 안다.
- (가정 M2) 뽑힌 멤버의 $\tilde R^W_I$를 구간 전체에서 추적한다. 추적은 학습에 영향을 주지 않는다.
- (가정 M3) 뽑힌 멤버의 $\Delta_I$와 $\varepsilon_I(t)$를 계산할 수 있다.

$g_I(\ell)=\min\{\tilde e_I(\ell)+4\varepsilon_I(t),\ \Delta_IL\}$, $\hat G(\ell)=\frac1n\sum_{j=1}^n g_{J_j}(\ell)/p_{J_j}$, $w=L\max_{I\in B}\Delta_I/p_I$로 두면, 확률 $1-\delta-\delta'$ 이상으로
$$H_B\le\min_{\ell\in A_B\cup\{\varnothing\}}\hat G(\ell)+w\sqrt{\frac{\ln((k_B+1)/\delta')}{2n}}.$$
- 모든 epoch $k$와 모든 bucket에 동시에 쓰려면 $\delta'$를 $6\delta'/(\pi^2(k+1)^2\lvert\mathcal P_k\rvert)$로 바꾼다.
- $w\ge L\sum_{I\in B}\Delta_I$이고 등호는 $p_I\propto\Delta_I$일 때다.
- $n=16$, $k_B=3$, $\delta'=0.05$이면 반경이 $0.37\,L\sum_{I\in B}\Delta_I$ 이상이다. 표본 16개로는 U1보다 크게 좋아질 수 없다.

**명제 E ($t^\*$의 하한) [증명].** 게임 $G_\varepsilon$($0<\varepsilon\le\frac12$): 한 플레이어가 뿌리에서 $I_1$ 또는 $I_2$를 고른다. 각 정보집합의 행동은 a, b다. 행동 뒤 chance가 보수 1 또는 0을 준다. 보수 1의 확률은 $I_1$에서 a가 $\frac12+\frac\varepsilon2$, b가 $\frac12-\frac\varepsilon2$이고 $I_2$에서는 반대다. $B=\{I_1,I_2\}$, $\Delta_I=1$, $N=3$이다.
1. (E1) 정확한 regret(전체 순회)과 역치 $\theta=\Delta_I\sqrt{2L\ln(1/\delta_d)}$를 쓰면, $L_d\le8\ln(1/\delta_d)/\varepsilon^2$인 모든 판정에서 분할이 없다. 그동안 $H_B/L=\varepsilon$, $\mathrm{NashConv}(\bar\sigma)=\varepsilon/2$다.
2. (E2) ES에서, "공통 확장 argmax가 있는 bucket을 확률 $1-\delta$로 나누지 않는" 모든 분할 규칙은 $T\le\frac3{16\varepsilon^2}\ln\frac1{4\delta}$이면 $\Pr_{G_\varepsilon}(T\text{까지 }B\text{가 나뉘지 않음})\ge\delta$다.

따라서 $N$, $\Delta$, $\delta$만으로 된 $t^\*$ 상한은 없다.

**정리 F (게임 보수 margin 아래의 $t^\*$ 상한) [증명].** 다음을 가정한다.
- (S1)–(S3), RM+(자식은 $Q=0$), 방식 E, $L_k=2^kL_0$.
- (가정 R) 분할 규칙은 수렴 문서 Lemma 9의 여유 라벨 집합이고 $\eta_I=2\varepsilon_I(t_{k+1})$이다. 대표 라벨은 행동을 먼저, $\varnothing$을 마지막에 두는 순서로 고른다.
- (가정 G) 어떤 $\gamma>0$가 있다. $\mathcal P_0$에서 단독이 아닌 bucket의 모든 멤버 $I$에 행동 $a^\*_I$가 있어서, $G$의 모든 행동 전략 프로필 $\sigma$와 모든 $b\ne a^\*_I$에 대해
$$\sum_{h\in I}\pi^\sigma_{-i}(h)\big(q^\sigma(h,a^\*_I)-q^\sigma(h,b)\big)\ge\gamma.$$
  이것은 게임만의 조건이다. 궤적에 대한 조건이 아니다.

$D_0=\max_{B\in\mathcal P_0}\sum_{I\in B}\Delta_I$, $L^\circ=\min\{L\ge1:\ L>2048\,D_0^2\,\lambda(2L)/\gamma^2\}$로 두면 $\mathcal E_\delta$ 위에서 다음이 성립한다.
1. 멤버들의 $a^\*_I$가 모두 같은 bucket은 어느 epoch에서도 나뉘지 않는다.
2. $t^\*<4\max(L^\circ,L_0)$다. 그 뒤의 분할은 각 초기 bucket을 $a^\*_I$ 값별로 나눈 것이다.
3. 모든 판정 시점 $T=t_{k+1}$에서
$$\mathrm{NashConv}(\bar\sigma^{(k)})\le\frac{2\sum_{B\in\mathcal P_k}D_B\sqrt{\lvert A_B\rvert}+16\sum_I\Delta_I\sqrt{\lambda(T)}}{\sqrt T}+\mathbf 1\big[T<4\max(L^\circ,L_0)\big]\,U_\Delta(\mathcal P_k).$$

$1/\gamma^2$ 의존은 명제 E(E2)와 맞는다. $G_\varepsilon$는 $\gamma=\varepsilon$으로 (가정 G)를 만족한다.

**명제 G′ (문서 1.4절의 궤적 margin 후보) [증명].** (가정 R)에 더해 다음 궤적 조건을 가정한다: 모든 epoch $k$와 $B\in\mathcal P_k$에 대해 $H^{(k)}_B=0$이거나 $H^{(k)}_B\ge\gamma L_k$다. $L_k\ge L^\circ$이면 $\mathcal E_\delta$ 위에서 다음이 성립한다.
1. epoch 끝에서 bucket이 나뉘는 것과 그 epoch에서 $H_B>0$인 것은 같다.
2. 분할이 없는 epoch는 $H^{(k)}=0$이고 $\mathrm{NashConv}(\bar\sigma^{(k)})\le\frac1{L_k}[\sum_BD_B\sqrt{\lvert A_B\rvert t_{k+1}}+2\sum_I\varepsilon_I(t_{k+1})]$다.
3. $L_k\ge L^\circ$인 epoch 중 분할이 있는 것은 $\tau_{\max}$개 이하다.

문서 1.4절의 "$t^\*\lesssim\tau_{\max}(\Delta/\gamma)^2\log$"는 이 가정만으로는 나오지 않는다. [미해결]

## 3. 증명 또는 반례

### 3.1 U1–U4 검토

1. **U1 1단계.** $r_u(I,a)=\pi_u\big(q_u(a)-\sum_b\sigma_u(b)q_u(b)\big)$이고 $q_u(I,\cdot)$의 값과 볼록 결합은 모두 $I$ 아래 보수 범위 안에 있다.
   - $\max_bR_I(b)\ge0$, $\ell=a$: $e_I(a)=\sum_u\pi_u(q_u(b^\*)-q_u(a))\le\Delta_IM_I$.
   - $\max_bR_I(b)<0$, $\ell=a$: $e_I(a)=\sum_u\pi_u(\sum_b\sigma_u(b)q_u(b)-q_u(a))\le\Delta_IM_I$.
   - $\ell=\varnothing$: $e_I(\varnothing)=\psi(R_I)=\max(0,\max_aR_I(a))\le\Delta_IM_I$.
   - $M_I\le L$은 $\pi_{-i}(I)=\sum_{h\in I}\pi_{-i}(h)\le1$에서 나온다. 이것은 플레이어 $i$의 perfect recall을 쓴다.
   - 계산 확인: 임의 보수 2인 게임 20개와 Kuhn poker에서 bucket RM+ 궤적과 임의 전략 열을 돌렸다. 3,455개 (정보집합, 구간) 쌍에서 $\max_\ell e_I(\ell)/(\Delta_IM_I)$의 최댓값은 1.0이었다. $\max_aR_I(a)<0$인 경우 73개가 포함된다.
2. **U3.** $C$ 항은 Lemma 4의 $\psi(R_B)\le\psi(\tilde R_B)+2\sum_{I\in B}\varepsilon_I$와 Lemma 3의 $\psi(\tilde R_B)\le D_B\sqrt{\lvert A_B\rvert t_{k+1}}$이다.
   - Lemma 3이 쓰는 것은 세 가지다: 같은 반복에서 멤버들이 같은 $\sigma_u(B)$를 쓴다(S1), $B$의 멤버가 생성 시점부터 $t_{k+1}$까지 바뀌지 않는다, 생성 시 $Q=0$이다.
   - 방식 E에서는 분할이 epoch 끝에만 있으므로 끝에서 분할이 있든 없든 세 조건이 성립한다.
3. **U3의 크기.** 영합이므로 $\mathrm{NashConv}(\sigma)=\max_{\beta_1}u_1(\beta_1,\sigma_2)-\min_{\beta_2}u_1(\sigma_1,\beta_2)\le\Delta_{\text{뿌리}}$다.
   - $\Delta_I\equiv\Delta$이면 $U_\Delta(\mathcal P_k)=\Delta(N-\lvert\mathcal P_k\rvert)$다. 이 값은 0이거나 $\Delta_{\text{뿌리}}$ 이상이다.
   - 그러므로 $f(\tau)=1-\tau/\tau_{\max}$ 구조는 맞지만, 끝까지 세분하기 전에는 자명한 상한보다 나은 값을 주지 않는다.
   - Kuhn(4개 bucket)에서 $U_\Delta=18$, $c_I=\Delta_IM_I$판이 4.67, 명제 A판이 4.33, $\Delta_{\text{뿌리}}=4$였다. 실제 $H/L$은 0.667이었다.
4. **U4.** Lemma 2는 임의의 정보집합 묶음에 대한 대수 항등식이다. Lemma 4의 합집합 상계는 $(I,a,t)$에 대한 것이고 분할과 무관하다.
   - 그래서 $\mathcal E_\delta$ 위의 부등식은 모든 구간(끝점이 무작위여도), 모든 묶음, 모든 $\ell$에 대해 성립한다. $\min_\ell$를 자료로 골라도 된다.
   - $\ell=\varnothing$에서는 여유가 $2\varepsilon_I$로 충분하다.

### 3.2 명제 A

1. $\psi(R_I)=R_I(b^\*)\ge0$이면 $\sum_{a\in A}e_I(a)=\sum_u\pi_u\sum_{a\ne b^\*}(q_u(b^\*)-q_u(a))\le(k-1)\Delta_IM_I$다.
2. $\max_aR_I(a)<0$이면 $\sum_ae_I(a)=\sum_u\pi_u\sum_a(\sum_b\sigma_u(b)q_u(b)-q_u(a))\le\sum_u\pi_u\sum_a(\max q_u-q_u(a))\le(k-1)\Delta_IM_I$다.
3. 라벨 항등식으로 $H_B\le\min_{a\in A}\sum_Ie_I(a)\le\frac1k\sum_a\sum_Ie_I(a)\le(1-\frac1k)\sum_Ic_I$다.
4. 단조성: 자식들의 상한의 합은 $\sum_j(S_j-\max_{B_j}c)$ 이하이면서 $(1-\frac1k)\sum_jS_j$ 이하다($S_j$는 자식의 $c$ 합). □

### 3.3 명제 B

1. 상대와 chance가 없으므로 $\pi_{-i}(I_j)=1$, $M_{I_j}=L$이고 ES는 전체 순회와 같다.
2. 균등 전략에서 $r(I_j,j)=\Delta(1-\frac1k)$, $r(I_j,a)=-\Delta/k$($a\ne j$)다.
3. bucket 합은 $r_B(a)=\Delta(1-\frac1k)-(k-1)\frac\Delta k=0$이다. 그래서 $Q_B=0$이 유지되고 전략은 계속 균등이다(귀납).
4. $\psi(R_{I_j})=L\Delta(1-\frac1k)$, $\psi(R_B)=0$이므로 $H_B=L\Delta(k-1)$이다. U1의 우변도 $L(k-1)\Delta$다.
5. 멤버 둘, $\Delta_1>\Delta_2$인 경우: 첫 반복 뒤 $Q=((\Delta_1-\Delta_2)/2,0)$이라 전략이 a에 고정된다. 직접 더하면 $\psi(R_{I_1})=\Delta_1/2$, $\psi(R_{I_2})=(L-\frac12)\Delta_2$, $\psi(R_B)=(\Delta_1-\Delta_2)/2$이고 $H_B=L\Delta_2$다.
6. 계산 확인: $L=1000$으로 RM+를 돌렸다.
   - $k=2,3,4$에서 $H_B=1000,2000,3000$으로 U1과 같았다.
   - $\Delta=(1,0.3)$에서 $H_B=300$이었다.
   - 멤버 10개에 $k=2$이면 $H_B=5000=(1-\frac12)\sum c$, 멤버 9개에 $k=3$이면 $6000=(1-\frac13)\sum c$였다.
7. 주의: 이 게임에서 $\mathrm{NashConv}(\bar\sigma)=\Delta(1-\frac1k)$이고 $H_B/L=(k-1)\Delta$다. 느슨한 것은 Lemma 1이지 U1이 아니다. □

### 3.4 정리 C

$(I,a)$를 고정하고 $X_u=\tilde r_u-r_u$, $S_t=\sum_{u\le t}X_u$, $V_t=\sum_{u\le t}\mathbb E[X_u^2\mid\mathcal F_{u-1}]$, $c=2\Delta_I$로 둔다.

1. **분산.** $\mathbb E[X_u^2\mid\mathcal F_{u-1}]=\mathrm{Var}(\tilde r_u\mid\mathcal F_{u-1})\le\mathbb E[\tilde r_u^2\mid\mathcal F_{u-1}]$이다.
   - 문서의 상한 $\Delta_I^2\pi^{\sigma_u}_{-i}(I)$는 여기에 "방문 확률 $=\pi_{-i}^{\sigma_u}(I)$"를 더한 것이다. 이 사실은 (S2)의 진술이 아니라 그 근거 항목에 있다.
   - 정리 C는 방문 확률을 쓰지 않는다.
2. **지수 초마팅게일.** $\lambda\in(0,3/c)$에 대해 $\exp\big(\lambda S_t-\frac{\lambda^2}{2(1-\lambda c/3)}V_t\big)$는 초마팅게일이다.
   - $(e^y-1-y)/y^2$는 증가함수이고 $y!\ge2\cdot3^{y-2}$이므로, $y\le\lambda c<3$에서 $e^y\le1+y+\frac{y^2}{2(1-\lambda c/3)}$다.
   - $y=\lambda X_u$를 넣고 조건부 기댓값을 취한다. $X_u\le c$, $-X_u\le c$ 둘 다 성립한다.
3. **Ville 부등식.** 음이 아닌 초마팅게일이 $1/\alpha$를 한 번이라도 넘을 확률은 $\alpha$ 이하다. 그래서 $v>0$, $x>0$을 고정하고 $\mu=\sqrt{2x/v}$, $\lambda=\mu/(1+c\mu/3)$로 두면, 확률 $1-e^{-x}$ 이상으로 모든 $t$에서 $S_t\le\frac\mu2V_t+\frac x\mu+\frac{cx}3$다. $V_t\le v$인 $t$에서는 $S_t\le\sqrt{2vx}+\frac{cx}3$다.
4. **이차 변동의 2의 거듭제곱 블록.** $v_j=\Delta_I^22^j$, $x_j=\ln\frac{2\pi^2N_A(j+1)^2}{3\delta}$로 3을 $j=0,1,\dots$와 양쪽 꼬리에 쓴다.
   - 실패 확률의 합은 $(I,a)$마다 $2\sum_j\frac{3\delta}{2\pi^2N_A(j+1)^2}=\frac\delta{2N_A}$다.
   - $v_{j-1}<V_t\le v_j$이면 $v_j<2V_t$이고 $j+1<2+\log_2(V_t/\Delta_I^2)$다.
   - 그래서 모든 $t$에서 $\lvert S_t\rvert\le\sqrt{2\max(2V_t,\Delta_I^2)\,x_j}+\frac23\Delta_Ix_j$다. 시간 블록은 필요 없다.
5. **$V_t$를 관측량으로.** $Y_u=\tilde r_u^2/\Delta_I^2\in[0,1]$이다.
   - 볼록성으로 $e^{-y}\le1-(1-e^{-1})y$이므로 $\exp\big(-\sum_{u\le t}Y_u+(1-e^{-1})\sum_{u\le t}\mathbb E[Y_u\mid\mathcal F_{u-1}]\big)$는 초마팅게일이다.
   - Ville 부등식($\alpha=\delta/(2N_A)$)으로 모든 $t$에서 $V_t\le\sum_u\mathbb E[\tilde r_u^2\mid\mathcal F_{u-1}]\le\bar V_{I,a}(t)$다.
6. **합치기.** $\bar V\ge\Delta_I^2$이므로 $\max(2V_t,\Delta_I^2)\le2\bar V$, $j+1\le2+\log_2(\bar V/\Delta_I^2)$다. 4에 넣으면 $\varepsilon^F_{I,a}(t)$다. 전체 실패 확률은 $N_A(\frac\delta{2N_A}+\frac\delta{2N_A})=\delta$다.
7. 구간 합은 두 누적합의 차이이고 $\varepsilon^F$는 $t$에 대해 비감소다. □

**따름정리 C′.**
1. ES 순회는 순회자의 노드에서만 갈라진다. 방문된 순회자 노드는 서로 다른 자기 행동열에 대응하므로 $\sum_{I\in\mathcal I_i}n_I(t)\le\nu_it$가 모든 경로에서 성립한다.
2. Cauchy–Schwarz로 $\sum_I\sqrt{\bar V_I}\le\sqrt{c_e}\,\Delta_{\max}\sqrt{N(\nu t+N\ln\frac{2N_A}\delta)}$다.
3. **문서의 오류.** perfect recall에서 $\lvert\Sigma_i\rvert=1+\sum_{I\in\mathcal I_i}\lvert A(I)\rvert$이므로 $\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert=N_A+2>N$이다.
   - 1.3절 마지막 항목의 "$\sqrt{(\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert)/N}$배 작다"는 1보다 큰 수를 말한다.
   - 1.1절 검토 메모의 $\sum_IM_I\le L(\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert)$도 자명한 $\sum_IM_I\le LN$보다 약하다.
   - 맞는 식은 $\sum_IM_I\le L\nu$다.
4. Kuhn에서는 $N=12$, $\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert=26$, $\nu=2+1=3$이다. 예측 비는 $0.63\sqrt{3/12}=0.31$이다. □

### 3.5 명제 D

1. $\mathcal G$를 시점 $t$까지의 학습 궤적 전체로 둔다. (M1), (M2)에 의해 $\mathcal G$를 조건으로 두어도 $J_j$는 $p$에서 독립으로 뽑힌 것이다. $g_I(\ell)$와 $w$는 $\mathcal G$로 정해진다.
2. $\mathcal E_\delta$ 위에서 U4의 증명과 U1의 1단계로 $e_I(\ell)\le g_I(\ell)$다. 그래서 $F(\ell):=\sum_{I\in B}e_I(\ell)\le G(\ell):=\sum_{I\in B}g_I(\ell)$다.
3. $g_{J_j}(\ell)/p_{J_j}\in[0,w]$이고 조건부 평균이 $G(\ell)$이다. Hoeffding 부등식(1963)으로 라벨마다 $\Pr\big(G(\ell)>\hat G(\ell)+w\sqrt{\ln(1/\alpha)/(2n)}\mid\mathcal G\big)\le\alpha$다.
4. $\alpha=\delta'/(k_B+1)$로 라벨에 대한 합집합 상계를 쓴다. 모든 라벨에서 동시에 $G(\ell)\le\hat G(\ell)+\text{반경}$이면 $H_B=\min_\ell F(\ell)\le\min_\ell G(\ell)\le\min_\ell\hat G(\ell)+\text{반경}$이다.
   - min이 아래로 치우치는 문제는 이 합집합 상계가 처리한다.
5. 계산 확인: 멤버 200개, 행동 3개, $L=512$, 정확한 regret인 한 플레이어 게임에서 20,000번 재추출했다($H_B/L=9.35$, U1 $=22.5$).

   | 추출 확률 | $n$ | $\min_\ell\hat G/L$ 평균 | 상한 평균$/L$ | 상한이 $H_B$보다 작았던 비율 |
   |---|---:|---:|---:|---:|
   | $p\propto\Delta_I$ | 16 | 8.40 | 17.0 | 0 |
   | $p\propto\Delta_I$ | 256 | 9.35 | 11.5 | 0.0002 |
   | 균등 | 16 | 7.26 | 69.1 | 0 |

   - $n=16$에서 $\min_\ell\hat G$가 $H_B$보다 작은 경우가 68%였다(치우침 확인).
   - 균등 추출의 상한은 U1보다 크다. □

- 표본을 반으로 나눠 한쪽으로 라벨을 고르고 다른 쪽으로 평가하면 반경이 $w\sqrt{\ln(1/\delta')/n}$이다. $k_B+1<1/\delta'$이면 합집합 상계 쪽이 더 작다.
- 경험적 Bernstein(Maurer–Pontil 2009, 정리 4 [서지 미확인])을 쓰면 $w\sqrt{\cdot}$ 자리에 표본 분산이 들어간다. 대신 $\frac{7w\ln(2/\alpha)}{3(n-1)}$ 항이 붙어서 $n=16$에서는 더 나쁘다.

### 3.6 명제 E

1. **(E1)** 임의의 $p=\sigma(B,a)$에서 $r(I_1)=((1-p)\varepsilon,-p\varepsilon)$, $r(I_2)=(-(1-p)\varepsilon,p\varepsilon)$이고 합은 0이다. 그래서 $Q_B=0$, $p=\frac12$가 유지된다.
2. $R^W_{I_1}=(L\varepsilon/2,-L\varepsilon/2)$, $R^W_{I_2}$는 그 반대다. 두 라벨은 $L\varepsilon/2>\sqrt{2L\ln(1/\delta_d)}$일 때만 a, b가 되고, 아니면 둘 다 $\varnothing$이다.
3. 계산 확인: $L_k=2^k$, $\delta_k=0.05/(k+1)^2$로 돌렸다. $\varepsilon=0.2,0.1,0.05,0.025$에서 첫 분할이 $t^\*=4095,\ 16383,\ 65535,\ 262143$이었다. $\varepsilon$를 반으로 줄일 때마다 4배다.
4. **(E2)** $G'$를 $I_2$의 두 확률을 맞바꾼 게임으로 둔다. $G'$에서는 모든 궤적에서 두 멤버의 확장 argmax가 a이므로 $H_B=0$이다.
5. 한 반복의 관측은 Bernoulli 표본 4개이고 전략과 무관하다. 두 게임은 $I_2$의 2개에서만 다르다.
   - $\mathrm{KL}(\mathrm{Bern}(\tfrac12-\tfrac\varepsilon2)\,\Vert\,\mathrm{Bern}(\tfrac12+\tfrac\varepsilon2))=\varepsilon\ln\frac{1+\varepsilon}{1-\varepsilon}\le\frac83\varepsilon^2$($\varepsilon\le\frac12$).
   - $T$ 반복의 KL은 $\frac{16}3T\varepsilon^2$ 이하다.
6. Bretagnolle–Huber 부등식 $P(A)+Q(A^c)\ge\frac12e^{-\mathrm{KL}(P\Vert Q)}$를 $A$ = {$T$까지 분할}에 쓴다 [서지 미확인: Tsybakov 2009의 2장 보조정리로 기억].
   - $\Pr_{G'}(A)\le\delta$이면 $\Pr_{G_\varepsilon}(A^c)\ge\frac12e^{-16T\varepsilon^2/3}-\delta\ge\delta$다. □

- 고정 수준 정규 검정($z$ 고정)은 E2의 전제를 만족하지 않는다. 이 검정에서는 가짜 라벨 때문에 일찍 나뉠 수 있다. 이 예는 그 규칙의 하한이 아니다.

### 3.7 정리 F

$I$는 $\mathcal P_0$의 단독이 아닌 bucket의 멤버, $W$는 길이 $L$의 구간이다.

1. (가정 G)에서 $r_u(I,a^\*_I)-r_u(I,b)\ge\gamma$이므로 $R_I(a^\*_I)-R_I(b)\ge\gamma L$이다.
2. $r_u(I,a^\*_I)=\sum_b\sigma_u(b)\big(r_u(I,a^\*_I)-r_u(I,b)\big)\ge\gamma(1-\sigma_u(I,a^\*_I))\ge0$이다.
3. 그래서 $\psi(R_I)=R_I(a^\*_I)$이고 $a^\*_I$는 확장 argmax다. $e_I(b)\ge\gamma L$, $e_I(\varnothing)\ge\gamma\sum_u(1-\sigma_u(I,a^\*_I))$다.
4. **결론 1.** 멤버들의 $a^\*_I$가 모두 같으면 그것이 공통 확장 argmax다. Lemma 9(iii)으로 $\mathcal E_\delta$ 위에서 나뉘지 않는다.
5. **$H_B\ge\gamma L$.** $B$에 $a^\*_I\ne a^\*_J$인 멤버 $I,J$가 있고 epoch 동안 $B$가 고정이라 하자.
   - 행동 라벨 $b$: 둘 중 하나는 $a^\*\ne b$이므로 $\sum e\ge\gamma L$이다.
   - $\varnothing$: 같은 $\sigma_u(B)$를 쓰므로 $\sigma_u(a^\*_I)+\sigma_u(a^\*_J)\le1$이고 $e_I(\varnothing)+e_J(\varnothing)\ge\gamma L$이다.
6. **분할되는 epoch.** $\gamma L_k>8\sum_{I\in B}\varepsilon_I(t_{k+1})=4\sum_{I\in B}\eta_I$이면 Lemma 9(iv)의 대우로 5의 $B$는 나뉜다.
   - 이때 각 멤버에서 $e_I(b)\ge\gamma L_k>4\eta_I$이므로 Lemma 9(ii)의 대우로 $b\notin\hat M(I)$다.
   - Lemma 9(i)로 $a^\*_I\in\hat M(I)$다.
   - 그래서 $\hat M(I)\subseteq\{a^\*_I,\varnothing\}$이고, 행동이 먼저인 순서에서 대표 라벨은 $a^\*_I$다. 자식은 $a^\*_I$ 값별 묶음이다.
7. **$L^\circ$.** $t_{k+1}\le2L_k$이므로 $8\sum_{I\in B}\varepsilon_I(t_{k+1})\le32D_0\sqrt{2L_k\lambda(2L_k)}$다.
   - $\gamma L_k$가 이것을 넘는 조건은 $L_k>2048D_0^2\lambda(2L_k)/\gamma^2$이다.
   - $\lambda(2L)/L$은 $L\ge1$에서 감소하므로 이 조건은 $L_k\ge L^\circ$와 같다.
8. **결론 2.** $k_0$를 $L_k\ge L^\circ$인 첫 epoch라 하자. 6으로 epoch $k_0$ 끝에서 모든 bucket이 $a^\*_I$ 값별로 나뉘고, 4로 그 뒤에는 분할이 없다. $L_0<L^\circ$이면 $L_{k_0}<2L^\circ$이므로 $t^\*\le t_{k_0+1}<2L_{k_0}<4L^\circ$다.
9. **결론 3.** $k>k_0$이면 3과 4로 모든 bucket에서 $H_B=0$이다. $k\le k_0$이면 U3을 쓴다. $T=t_{k+1}$, $L_k\ge T/2$, $\varepsilon_I(T)=4\Delta_I\sqrt{T\lambda(T)}$를 U3의 식에 넣으면 진술의 식이다. □

- 계산 확인: $G_\varepsilon$형 게임(차이 1과 0.5, $D_0=2$, $\delta=0.05$)에서 ES와 여유 라벨 규칙을 5개 seed로 돌렸다.
  - 차이 1: $t^\*=65535$(모두), 상한 $4L^\circ=388{,}084$.
  - 차이 0.5: $t^\*\in\{131071,262143\}$, 상한 $1{,}578{,}480$.
  - 자식 라벨은 모두 $(a,b)$였다.
- (가정 G)는 좁다. 멤버의 반사실 도달이 상대 전략과 무관하게 $\gamma/\Delta_I$ 이상이어야 하고, 한 행동이 이후 전략과 무관하게 우월해야 한다. 혼합 균형을 가진 포커형 정보집합은 해당하지 않는다.
- 증명은 실제 반복 $\sigma_u$에서만 부등식을 쓴다. "실행된 모든 반복에서 성립"으로 약하게 하면 궤적에 대한 조건이 된다.

### 3.8 명제 G′

1. $\mathcal E_\delta$ 위에서 Lemma 9(iii)으로 $H_B=0$인 bucket은 나뉘지 않는다.
2. 나뉘지 않은 bucket은 Lemma 9(iv)로 $H_B\le8\sum_{I\in B}\varepsilon_I(t_{k+1})<\gamma L_k$이다. 가정으로 $H_B=0$이다.
3. 분할 횟수는 Lemma 6으로 $\tau_{\max}$ 이하다. 2의 식은 Lemma 1, 3, 4에 $H=0$을 넣은 것이다. □

- 빈 곳: 어떤 epoch에서 $H_B=0$이던 bucket이 다음 epoch에서 $H_B>0$이 되는 것을 이 가정은 막지 않는다. 그래서 "분할 하나의 감지 시간 × $\tau_{\max}$"로 $t^\*$를 묶는 문서의 논증은 닫히지 않는다.
- 이 가정만으로 얻는 명시적 결과는 약하다. $L_k\ge L^\circ$인 연속 $\tau_{\max}+1$개 epoch 중 하나는 분할이 없다. 그래서 "인증값이 가장 작았던 epoch"의 출력은 $O(\sqrt{2^{\tau_{\max}}\lambda(T)/T})$다. [증명, $\tau_{\max}$에 지수적]

### 3.9 작은 수치 확인 (작업 6)

Kuhn poker에서 카드를 합친 4개 bucket(플레이어 × 베팅 상황, 멤버 3개씩)으로 동시 갱신 bucket RM+를 돌렸다.

**정확한 regret, epoch $L=2048$($t=4032$).** 각 bucket의 실제 $H_B$, U4($\varepsilon=0$), U1의 두 형태를 $L$로 나눈 값이다.

| bucket | $H_B/L$ | U4($\varepsilon=0$)$/L$ | U1, $c_I=\Delta_IM_I$ | U1, $c_I=\Delta_IL$ |
|---|---:|---:|---:|---:|
| 선수 1, 첫 결정 | 0.000 | 0.000 | 2.000 | 6 |
| 선수 2, 체크 뒤 | 0.000 | 0.000 | 0.000 | 4 |
| 선수 1, 체크–베팅 뒤 | 0.333 | 0.333 | 1.333 | 4 |
| 선수 2, 베팅 뒤 | 0.333 | 0.333 | 1.333 | 4 |

- 같은 epoch 평균 전략의 정확한 NashConv는 0.6667, $(C+H)/L$도 0.6667이었다.
- U4($\varepsilon=0$)은 라벨 항등식이라 $H_B$와 같다.

**ES, 구간 $(0,65536]$, $\delta=0.05$.**

| 계산한 것 | 값 |
|---|---:|
| $\sum_I\varepsilon_I$, Azuma(수렴 문서 Lemma 4) | 125,681 |
| $\sum_I\varepsilon^F_I$, 방문 수 $n_I$판 | 37,103 (0.30배) |
| $\sum_I\varepsilon^F_I$, $\sum\tilde r^2$판 | 18,322 (0.15배) |
| 실제 $\sum_I\max_a\lvert\tilde R_I-R_I\rvert$ | 1,348 |

| bucket | $H_B/L$ | U4 Azuma$/L$ | U4 정리 C$/L$ | U1($\Delta_IM_I$)$/L$ |
|---|---:|---:|---:|---:|
| 선수 1, 첫 결정 | 0.109 | 2.36 | 0.24 | 2.00 |
| 선수 2, 체크 뒤 | 0.039 | 1.84 | 0.10 | 0.16 |
| 선수 1, 체크–베팅 뒤 | 0.219 | 2.02 | 0.64 | 0.88 |
| 선수 2, 베팅 뒤 | 0.294 | 2.10 | 0.78 | 1.18 |

- 정리 C의 사건 확인: 200개 seed, $t\le2048$, 2의 거듭제곱 시점에서만 검사했다. 위반은 0건이었고 $\lvert\text{편차}\rvert/\varepsilon^F$의 최댓값은 0.38이었다.
- $\varepsilon=0$으로 $\tilde R$만 넣은 값은 실제 $H_B$보다 작을 수 있다($t=4096$에서 0.101 대 0.108). 이 값은 상한이 아니다.

## 4. 빈틈과 확인하지 못한 것

- **인용.** Ville 부등식은 표준 결과로 썼다. Bretagnolle–Huber 부등식과 Maurer–Pontil의 상수는 기억으로 적었다. [서지 미확인]
- **정리 C의 크기.** $\nu$는 Kuhn에서만 계산했다. mini-stud의 $\nu$를 모르므로 수렴 문서의 "$7.7\times10^5$"이 얼마로 줄어드는지 말할 수 없다. 저차항 $\frac23Nx_{\max}\Delta/L$은 $N$에 비례한 채 남는다.
- **명제 D와 순수 ASWISS의 차이.** 같은 구간 안에서 방문에 비례해 뽑는 저수지 표본은 세 가지로 (M1), (M2)를 어긴다.
  - 뽑힐 확률을 모른다.
  - 뽑힌 뒤부터만 추적한다.
  - 뽑힘이 그 구간의 궤적에 달려 있다.
  
  이 경우의 상한은 [미해결]이다. $p_I=0$인(이전에 방문되지 않은) 멤버의 몫도 다루지 못했다.
- **$t^\*$.** 정리 F는 (가정 G)에 한정된다. 혼합 균형이 필요한 게임, 도달 확률이 상대 전략에 따라 0으로 가는 멤버, 문서 1.4절의 궤적 margin만 있는 경우는 [미해결]이다. 고정 수준 정규 검정의 $t^\*$ 하한도 얻지 못했다.
- **정리 F의 상수.** 실험에서 $t^\*$는 상한의 $1/6$–$1/12$이었다. Azuma 대신 정리 C의 반경을 넣으면 $L^\circ$가 줄 것이다. 계산하지 않았다. [스케치]
- **범위.** 모든 결과는 동시 갱신과 epoch 균등 평균 기준이다. 교대 갱신과 선형 평균은 다루지 않았다.
- **수치 확인의 한계.** 사건 확인은 200개 seed, 정리 F의 시뮬레이션은 5개 seed다.

## 5. 다음에 해 볼 것

1. 문서를 고친다.
   - 1.3절 마지막 항목과 1.1절 검토 메모 마지막 항목의 $\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert$를 $\nu$로 바꾼다.
   - U3에 "자식은 $Q=0$"과 "$U_\Delta\ge\Delta_{\text{뿌리}}$이면 자명한 상한보다 약함"을 적는다.
   - U1을 명제 A로 바꾼다.
2. mini-stud에서 $\nu$와 $\sum_I\sqrt{Q_I}$를 재서 정리 C로 정리 2′의 샘플 오차 항을 다시 계산한다.
3. 분할 중 epoch의 상한은 $U_\Delta$ 대신 U4(정리 C 반경)를 기본으로 쓴다. Kuhn에서 이쪽만 자명한 상한 아래였다.
4. $t^\*$ 대신 "분할이 없는 판정에서의 인증값"을 목표로 삼는다. 명제 E의 게임에서 분할이 늦는 동안 NashConv는 $\varepsilon/2$로 이미 작았다.
5. 명제 D를 이전 epoch의 방문 수로 $p_I$를 정하는 두 단계 추출로 구현할 수 있는지 본다. 멤버별 방문 수 계수기가 필요하다.
