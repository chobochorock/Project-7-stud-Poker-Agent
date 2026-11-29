# 분할 횟수에 대해 줄어드는 상한과 부분 게임 기댓값: 진술과 검토 (2026-11-29)

사용자 요청: "첫번째 제시한 방법(부분 게임 기댓값 방법)과 이 방법에 대해서 둘 다 검토를 진행해 보고, 지금 api에게 그 내용을 증명할 수 있도록 만들어 줘."

이 문서는 두 방향의 진술을 정확히 적고, 내가 검토한 결과를 붙인 것이다. Fable 5.2 증명 작업(`fable_proofs/tasks/T02_*`, `T03_*`)의 첨부 문서로 쓴다.

**상태 표기**
- **[증명]**: 이 문서 안에서 끝까지 증명했다. 다른 사람의 검토는 아직 없다.
- **[스케치]**: 뼈대만 있다.
- **[미해결]**: 하지 못했다.

기호는 `ASWISS_CONVERGENCE_KO.md`(아래 "수렴 문서")를 따른다.
- 구간 $W=(s,t]$, 길이 $L=\lvert W\rvert$. 정보집합 $I$의 구간 누적 반사실 후회 $R_I(a)=\sum_{u\in W}r_u(I,a)$, $r_u(I,a)=\pi^{\sigma_u}_{-i}(I)\big(q_u(I,a)-\sum_b\sigma_u(I,b)q_u(I,b)\big)$.
- $\psi(x)=\max(0,\max_ax_a)$. "없음" 라벨 $\varnothing$에 $x(\varnothing)=0$을 두면 $\psi(x)=\max_\ell x(\ell)$.
- bucket 합 $R_B=\sum_{I\in B}R_I$, 숨은 후회 $H_B=\sum_{I\in B}\psi(R_I)-\psi(R_B)$, 라벨 비용 $e_I(\ell)=\psi(R_I)-R_I(\ell)\ge0$.
- 라벨 항등식(수렴 문서 Lemma 2): $H_B=\min_\ell\sum_{I\in B}e_I(\ell)$.
- $\Delta_I$: $I$ 아래 부분 트리의 보상 최댓값과 최솟값의 차이. 그래서 $\lvert q_u(I,a)-q_u(I,b)\rvert\le\Delta_I$.
- 반사실 도달 질량 $M_I=\sum_{u\in W}\pi^{\sigma_u}_{-i}(I)\le L$.
- NashConv 분해(수렴 문서 Lemma 1): 동시 갱신이면 $L\cdot\mathrm{NashConv}(\bar\sigma^W)\le\sum_B\psi(R_B)+\sum_BH_B$.

## 0. 요약

| 결과 | 내용 | 상태 |
|---|---|---|
| 보조정리 U1 (궤적과 무관한 숨은 후회 상한) | $H_B\le\sum_{I\in B}\Delta_IM_I-\max_{I\in B}\Delta_IM_I\le L\big(\sum_{I\in B}\Delta_I-\max_{I\in B}\Delta_I\big)$ | [증명] |
| 보조정리 U2 (분할에 대한 단조 감소) | $U(\mathcal P)=\sum_B\big(\sum_{I\in B}c_I-\max_{I\in B}c_I\big)$는 세분에 대해 비증가. 자식 $m$개로 나누면 $(m-1)\min_Ic_I$ 이상 줄고, 모두 단독이면 0 | [증명] |
| 정리 U3 (분할 중 epoch 포함 모든 epoch의 상한) | 사건 $\mathcal E_\delta$ 위에서 $\mathrm{NashConv}(\bar\sigma^{(k)})\le\frac1{L_k}\big[\sum_BD_B\sqrt{\lvert A_B\rvert t_{k+1}}+2\sum_I\varepsilon_I(t_{k+1})\big]+\sum_B\big(\sum_{I\in B}\Delta_I-\max_{I\in B}\Delta_I\big)$ | [증명] |
| 정리 U4 (궤적으로 계산하는 확률적 상한) | $\mathcal E_\delta$ 위에서 $H_B\le\min\big(U_B,\ \min_\ell\sum_{I\in B}(\tilde e_I(\ell)+4\varepsilon_I)\big)$, $\tilde e_I(\ell)=\psi(\tilde R_I)-\tilde R_I(\ell)$ | [증명] |
| U5 (분산 적응형 집중 반경) | Freedman 부등식으로 $\varepsilon_I\approx\Delta_I\sqrt{M_I\log}+\Delta_I\log$ | [스케치] |
| U6 (마지막 분할 시점과 margin) | margin $\gamma$ 아래 분할 하나의 감지 시간과 $t^\*$의 상한 | [미해결] |
| 보조정리 S1 (병렬 부분 게임 분해) | chance가 처음에 부분 게임을 고르고 정보집합·bucket이 부분 게임을 넘지 않으면, NashConv와 CFR 궤적이 부분 게임별로 갈라진다 | [증명] (뼈대 확인, 세부는 작업 T02) |
| 정리 S2 (동시 분할 수와 감소 확률) | 부분 게임이 독립 동일 분포이고, 분할된 부분 게임의 오차 변화 평균이 $\mu<0$이면, 동시에 분할된 부분 게임 수 $s$에 대해 $\Pr(\text{전체 오차 증가})\le\exp(-s\mu^2/(8\Delta^2))$ 꼴 | [스케치] |
| S3 (공개 chance가 중간에 있는 경우) | 줄기(trunk) 결정이 있으면 분해에 결합 항이 생긴다 | [미해결] |

## 1. 방향 B: 분할 횟수에 대해 줄어드는 상한

### 1.1 궤적과 무관한 상한

**보조정리 U1 [증명].** 임의의 구간 $W$, bucket $B$, 학습 궤적에 대해 다음이 성립한다.
$$H_B\le\sum_{I\in B}\Delta_IM_I-\max_{I\in B}\Delta_IM_I\le L\Big(\sum_{I\in B}\Delta_I-\max_{I\in B}\Delta_I\Big).$$

*증명.*
1. **멤버 하나의 라벨 비용.** 모든 $I$와 모든 라벨 $\ell$에 대해 $e_I(\ell)\le\Delta_IM_I$다.
   - $\ell=a\in A$이고 $\max_bR_I(b)\ge0$이면 $e_I(a)=\max_bR_I(b)-R_I(a)=\sum_u\pi^u_{-i}(I)\big(q_u(I,b^\*)-q_u(I,a)\big)\le\Delta_IM_I$다. $b^\*$는 $R_I$의 argmax다.
   - $\ell=a$이고 $\max_bR_I(b)<0$이면 $e_I(a)=-R_I(a)=\sum_u\pi^u_{-i}(I)\big(\sum_b\sigma_u(I,b)q_u(I,b)-q_u(I,a)\big)\le\Delta_IM_I$다. 볼록 결합과 $q_u(I,a)$의 차이가 $\Delta_I$ 이하이기 때문이다.
   - $\ell=\varnothing$이면 $e_I(\varnothing)=\psi(R_I)\le\max_aR_I(a)^+\le\Delta_IM_I$다. 같은 볼록 결합 논증이다.
2. **라벨 고르기.** $I^\*=\arg\max_{I\in B}\Delta_IM_I$로 두고 $\ell^\*$를 $R_{I^\*}$의 확장 argmax로 고른다. 그러면 $e_{I^\*}(\ell^\*)=0$이다.
3. 라벨 항등식으로 $H_B\le\sum_{I\in B}e_I(\ell^\*)\le\sum_{I\ne I^\*}\Delta_IM_I$다.
4. $M_I\le L$이고 $\sum_{I\ne I'}\Delta_I\le\sum_I\Delta_I-\max\Delta_I$를 $I'=\arg\max\Delta_I$로 쓰면 둘째 부등식이다. 둘째 부등식에서는 $I^\*$ 대신 $\Delta_I$가 가장 큰 멤버의 라벨을 고르면 된다. □

- 앞선 채팅(2026-11-29)에서 나는 상수를 2로 적었다. 1단계처럼 쓰면 상수는 1이다.

**보조정리 U2 [증명].** 음이 아닌 가중 $c_I$에 대해 $U(\mathcal P)=\sum_{B\in\mathcal P}\big(\sum_{I\in B}c_I-\max_{I\in B}c_I\big)$로 두자.
1. $\mathcal P'$가 $\mathcal P$의 세분이면 $U(\mathcal P')\le U(\mathcal P)$다.
2. bucket $B$ 하나를 자식 $B_1,\dots,B_m$($m\ge2$, 모두 비지 않음)으로 나누면 $U$는 정확히 $\sum_j\max_{B_j}c-\max_Bc\ge(m-1)\min_{I\in B}c_I$만큼 준다.
3. 모든 bucket이 단독이면 $U=0$이다. $c_I\equiv c$이면 $U(\mathcal P)=c\,(N-\lvert\mathcal P\rvert)$다.

*증명.* 2만 보이면 1과 3은 따라 나온다. 분할 전 $B$의 몫은 $\sum_Bc-\max_Bc$, 분할 뒤 자식들의 몫의 합은 $\sum_Bc-\sum_j\max_{B_j}c$다. 차이는 $\sum_j\max_{B_j}c-\max_Bc$다. $B$의 최댓값을 가진 자식 하나가 $\max_Bc$와 같고, 나머지 $m-1$개 자식의 최댓값은 각각 $\min_Bc$ 이상이다. □

**정리 U3 [증명].** 수렴 문서 1.2절의 (S1)–(S3), RM+ bucket 학습, 방식 E(epoch $k$ 동안 분할 $\mathcal P_k$ 고정)를 가정한다. 사건 $\mathcal E_\delta$(수렴 문서 Lemma 4, 확률 $\ge1-\delta$) 위에서, 끝에서 분할이 있든 없든 **모든** epoch $k$에 대해 다음이 성립한다.
$$\mathrm{NashConv}(\bar\sigma^{(k)})\le\frac1{L_k}\Big[\sum_{B\in\mathcal P_k}D_B\sqrt{\lvert A_B\rvert\,t_{k+1}}+2\sum_{I\in\mathcal I}\varepsilon_I(t_{k+1})\Big]+U_\Delta(\mathcal P_k),\qquad U_\Delta(\mathcal P)=\sum_B\Big(\sum_{I\in B}\Delta_I-\max_{I\in B}\Delta_I\Big).$$
$\mathcal P_k$가 $\tau$번 분할한 결과라면 $U_\Delta(\mathcal P_k)\le U_\Delta(\mathcal P_0)-\tau\min_I\Delta_I$이고, $\Delta_I\equiv\Delta$이면 $U_\Delta(\mathcal P_k)\le U_\Delta(\mathcal P_0)\,(1-\tau/\tau_{\max})$, $\tau_{\max}=N-\lvert\mathcal P_0\rvert$다.

*증명.* NashConv 분해에서 bucket 항은 수렴 문서 정리 1 증명의 "$C$ 항"과 같다(Lemma 3, 4; 분할이 없다는 조건을 쓰지 않는다). 숨은 후회 항에 U1의 둘째 부등식을 쓴다. 감소량은 U2다. $\Delta_I\equiv\Delta$이고 $\lvert\mathcal P_k\rvert\ge\lvert\mathcal P_0\rvert+\tau$이므로 $U_\Delta(\mathcal P_k)=\Delta(N-\lvert\mathcal P_k\rvert)\le\Delta(\tau_{\max}-\tau)$다. □

**검토 메모.**
- 이것이 사용자가 원한 "곱해지는 $f(\tau)\to0$" 구조다. $f(\tau)=1-\tau/\tau_{\max}$.
- 궤적을 보지 않는 상한으로는 상수 배 이상 줄이기 어렵다. 멤버들의 regret이 서로 반대 방향이면 $H_B$가 실제로 이 크기에 가까워진다. 작업 T03에서 이 하한 예를 만들게 한다.
- 이 상한은 끝까지 세분해야 0이 된다. ASWISS가 일찍 멈추는 경우에는 U4의 궤적 상한이 실제로 일을 한다.
- $c_I=\Delta_IM_I$를 쓰면 더 작다. 한 반복에서 $\sum_{I\in\mathcal I_i}\pi_{-i}(I)\le\lvert\Sigma_i\rvert$이므로(`TOPOLOGY_TOOLS_KO.md` 정리 3의 4단계) $\sum_IM_I\le L(\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert)$다. 대신 $M_I$가 궤적에 따라 바뀌므로 $\tau$에 대한 단조성은 같은 epoch 안에서만 말할 수 있다.

### 1.2 궤적으로 계산하는 확률적 상한

**정리 U4 [증명].** $\mathcal E_\delta$ 위에서 모든 구간 $W=(s,t]$, 모든 bucket $B$에 대해 다음이 성립한다.
$$H_B\le\min\Big(U_B,\ \min_{\ell\in A_B\cup\{\varnothing\}}\sum_{I\in B}\big(\tilde e_I(\ell)+4\varepsilon_I(t)\big)\Big),\qquad\tilde e_I(\ell)=\psi(\tilde R_I)-\tilde R_I(\ell).$$
$U_B$는 U1의 우변이다.

*증명.* $\mathcal E_\delta$ 위에서 $\lVert R_I-\tilde R_I\rVert_\infty\le\eta_I:=2\varepsilon_I(t)$다(수렴 문서 Lemma 4). $\psi$가 sup 노름에 대해 1-Lipschitz이므로 $e_I(\ell)=\psi(R_I)-R_I(\ell)\le(\psi(\tilde R_I)+\eta_I)-(\tilde R_I(\ell)-\eta_I)=\tilde e_I(\ell)+2\eta_I$다. 라벨 항등식에 넣고, U1과 작은 쪽을 고른다. □

- 분할이 있는 epoch에서도 성립한다. 분할이 없는 epoch에서는 수렴 문서 Lemma 5(멤버 라벨이 모두 같을 때 $\theta_I+4\varepsilon_I$)가 이것의 특수한 경우다.
- 모든 멤버의 $\tilde R_I$를 추적해야 계산된다. 순수 ASWISS처럼 멤버 표본 16개만 보면 라벨마다 중요도 가중 추정을 하고 $\lvert A_B\rvert+1$개 라벨에 합집합 상계를 써야 한다. 라벨마다는 불편추정이지만 min을 취하면 아래로 치우친다. [미해결]
- 보고값을 $\tau$에 대해 단조로 만들고 싶으면, 지금까지 인증값이 가장 작았던 epoch의 $\bar\sigma^{(k)}$를 출력으로 유지한다. 보고되는 상한은 정의상 비증가다.

### 1.3 분산 적응형 집중 반경 [스케치]

- 문제: 지금의 $\varepsilon_I(t)=4\Delta_I\sqrt{t\ln(\cdot)}$(Azuma)를 정보집합 전체로 더하면 mini-stud에서도 실제 NashConv의 수십만 배다(수렴 문서 정리 2′ 아래 기록).
- 착안: $X_u=\tilde r_u(I,a)-r_u(I,a)$의 조건부 분산은 $\mathbb E[\tilde r_u(I,a)^2\mid\mathcal F_{u-1}]\le\Delta_I^2\Pr(I\text{ 방문})=\Delta_I^2\pi^{\sigma_u}_{-i}(I)$ 이하다(방문하지 않으면 $\tilde r=0$, 방문하면 $\lvert\tilde r\rvert\le\Delta_I$). 그래서 예측 가능한 이차 변동은 $V_t\le\Delta_I^2M_I(t)$다.
- Freedman 부등식을 $t$와 $V$의 2의 거듭제곱 블록에 나눠 쓰고 합집합 상계를 쓰면, 시간 균일하게 대략 $\varepsilon_I(t)\approx\sqrt{2V_t\log(\cdot)}+\tfrac43\Delta_I\log(\cdot)$를 얻을 것이다.
- $M_I$는 관측되지 않는다. 방문 횟수 $n_I$가 $M_I$의 불편추정량이고 증분이 $[0,1]$이라 같은 방식으로 묶을 수 있다. 또는 $\sum_u\tilde r_u^2$(경험적 이차 변동)를 쓰는 경험적 Bernstein판을 쓴다.
- 그러면 Cauchy–Schwarz로 $\sum_I\varepsilon_I/L\lesssim\Delta_{\max}\sqrt{N\sum_IM_I\log/L^2}\le\Delta_{\max}\sqrt{N(\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert)\log/L}$가 된다. Azuma판의 $\sum_I\Delta_I\sqrt{\log/L}$보다 $\sqrt{(\lvert\Sigma_1\rvert+\lvert\Sigma_2\rvert)/N}$배 정도 작다.

### 1.4 마지막 분할 시점 [미해결]

- 게임과 무관한 $t^\*$ 상한은 없을 것이다. 두 행동의 보수 차이가 $\varepsilon$인 멤버의 라벨은 대략 $1/\varepsilon^2$ 반복 뒤에야 갈릴 수 있다. 작업 T03에서 이 하한 예를 확인하게 한다.
- 후보: margin 가정. 예를 들어 "끝에서 라벨이 다른 두 멤버가 있으면 그 구간에서 $H_B\ge\gamma L$"을 가정하면, 분할 하나가 감지되는 데 걸리는 epoch 길이가 $L\gtrsim(\Delta/\gamma)^2\log$로 묶일 것이다. 그러면 $t^\*\lesssim\tau_{\max}(\Delta/\gamma)^2\log$이고, U3과 합쳐 시간에 대한 명시적 곡선이 나온다. 가정이 궤적에 대한 조건이라는 점을 밝혀야 한다.

## 2. 방향 A: 부분 게임 기댓값

사용자 원래 생각(2026-11-29): "'작은 게임들의 분포'에 대해서 분할 이후의 추상화 오차가 기댓값적으로 감소하는 경향을 보인다면, 여러개의 작은 게임들을 가지고 있는 큰 게임에 대해서도 추상화의 오차가 기댓값적으로 감소하는 경향을 보일 수 있다는 의미였다."

### 2.1 설정

- 큰 게임 $G$: 뿌리에서 chance가 $j\in\{1,\dots,n\}$을 확률 $w_j$로 고르고, 그 뒤 작은 게임 $G_j$가 진행된다. 두 플레이어 모두 $j$를 안다. 즉 $G$의 정보집합은 하나의 $G_j$ 안에 있다.
- 분할 $\mathcal P$의 bucket도 하나의 $G_j$ 안에 있다. $\mathcal P=\bigsqcup_j\mathcal P^j$.
- "추상화 오차" $\mathrm{Err}(\mathcal P^j;G_j)$는 분할과 작은 게임만의 함수로 정해진 값이다. 예: 고정된 학습 절차(예산 포함)를 $\mathcal P^j$에서 돌린 출력의 $\mathrm{NashConv}_{G_j}$. 학습 절차의 무작위성은 따로 둔다.

### 2.2 분해

**보조정리 S1 [증명, 세부는 작업 T02].**
1. 모든 프로필 $\sigma=(\sigma^1,\dots,\sigma^n)$에 대해 $\mathrm{NashConv}_G(\sigma)=\sum_jw_j\,\mathrm{NashConv}_{G_j}(\sigma^j)$다.
   - $u_i(\sigma)=\sum_jw_ju_i^j(\sigma^j)$이고, 최선 응답도 $j$마다 따로 고를 수 있기 때문이다.
2. $G$의 정보집합 $I\subseteq G_j$에서 반사실 후회는 $G_j$에서의 값의 $w_j$배다.
3. RM과 RM+는 bucket마다 후회 입력의 양의 상수배에 대해 불변이다($\sigma\propto Q^+$, $(wQ+wr)^+=w(Q+r)^+$). 그래서 전체 순회와 동시 갱신에서 $G$의 bucket CFR 궤적은 $G_j$들을 따로 돌린 궤적과 같다.
4. 분할 규칙이 같은 불변성을 가져야 분할 결정도 갈라진다. 라벨 argmax와 정규 검정 $\tilde R>z\sqrt{\sum\tilde r^2}$는 불변이다. $\Delta_I$로 정한 Hoeffding 문턱은 불변이 아니다($\Delta_I$를 $w_j\Delta_I$로 바꾸면 불변). epoch 일정은 전역이어도 된다.

- 외부 표본추출(ES)이면 $G_j$가 방문되는 반복이 무작위로 정해진다. 방문 열을 조건으로 두면 갈라짐은 그대로다. 세부는 T02에서 확인한다.

### 2.3 동시 분할 수와 감소 확률

**정리 S2 [스케치].** S1의 설정에 더해 다음을 가정한다.
- (가정 S-a) $G_1,\dots,G_n$이 분포 $\mathcal D$에서 독립으로 뽑힌다.
- (가정 S-b) 어떤 판정에서 분할이 일어난 작은 게임의 집합을 $S$라 하자. 분할된 작은 게임의 오차 변화 $Y_j=\mathrm{Err}(\mathcal P^j_{\text{후}})-\mathrm{Err}(\mathcal P^j_{\text{전}})$는 $j\in S$라는 조건 아래 평균 $\mu<0$이고, $\lvert Y_j\rvert\le2\Delta$다. 분할되지 않은 작은 게임은 오차가 바뀌지 않는다($\mathrm{Err}$가 분할만의 함수이므로).

그러면 $w_j\equiv1/n$일 때 $\lvert S\rvert=s$라는 조건 아래 다음이 성립한다.
$$\mathbb E\big[\Delta\mathrm{Err}_G\mid\lvert S\rvert=s\big]=\frac sn\mu<0,\qquad\Pr\big(\Delta\mathrm{Err}_G\ge0\mid\lvert S\rvert=s\big)\le\exp\!\Big(-\frac{s\mu^2}{8\Delta^2}\Big).$$
가중이 다르면 $s$ 자리에 유효 개수 $(\sum_{j\in S}w_j)^2/\sum_{j\in S}w_j^2$가 들어간다.

*증명 뼈대.* S1의 1로 $\Delta\mathrm{Err}_G=\sum_{j\in S}w_jY_j$다. 조건부로 $Y_j$들이 독립 동일 분포라면 Hoeffding 부등식이다.

**검토 메모.**
- 기댓값 부분(첫 식)은 기댓값의 선형성만 쓴다. 독립성은 집중(둘째 식)에만 필요하다.
- **가장 약한 곳은 "$j\in S$라는 조건 아래 독립 동일 분포"다.** $S$는 각 작은 게임 자신의 학습 자료로 정해진다. S1의 3이 성립하면 $j\in S$는 $G_j$만의 사건이라 조건부 독립이 유지될 것이다. ES처럼 방문이 공유된 무작위성에 달려 있으면 다시 확인해야 한다.
- **"분할만의 함수인 오차"의 선택이 중요하다.**
  - "그 분할에서 얻을 수 있는 가장 좋은 bucket 프로필의 NashConv"를 오차로 잡으면 세분에 대해 자명하게 단조다(거친 분할의 프로필은 고운 분할의 프로필이기도 하다). 하지만 알고리즘이 그 프로필을 찾지 않으므로 의미가 약하다.
  - 사용자가 말하는 오차는 "알고리즘이 그 분할에서 수렴한 결과의 NashConv"다. 불완전 기억 분할에서는 이 극한이 정의되지 않을 수 있다. 그래서 고정 예산 학습의 출력으로 정의하는 것을 제안한다.
- **포커에 쓰려면 S3이 필요하다.** 7-stud처럼 공개 카드가 중간에 나오면, 공개 chance 뒤의 부분 트리들은 정보집합을 공유하지 않는다. 그러나 그 앞의 줄기 결정이 부분 트리에 도달하는 가중을 정하고, 최선 응답이 줄기에서 다른 부분 트리로 갈 수 있다. 수렴 문서 Lemma 7($\mathrm{NashConv}=\sum_i\sum_I\pi_i^{\beta_i}(I)r(I,\beta_i(I))$)로 줄기 항과 부분 트리 항을 나누는 것이 출발점이다. [미해결]
- 사전 증거: `ASWISS_PROOF_OUTLINE_KO.md` 4–5절의 작은 게임 실험(완전 회복 97.9%, 순수 ASWISS 규칙에서 상한이 오른 게임이 약 절반)은 (가정 S-b)의 $\mu<0$을 보는 실험과 같은 꼴이다. 다만 그 실험의 "오차"는 상한(인증값)이고 정확한 NashConv가 아닌 경우가 섞여 있으니 정의를 맞춰야 한다.
