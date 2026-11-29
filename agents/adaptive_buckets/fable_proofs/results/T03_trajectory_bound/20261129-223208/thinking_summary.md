

---
I'm going to plan this carefully: review U1 through U4, construct a lower-bound example, turn U5 into a theorem, bound member sampling, pin down the last split time, and then verify the numbers. First up is the U1 step 1 check, the bound that the per-item error is at most the item weight times the maximum.

I'm checking the bound on the per-item error for the split case, where the best response differs from the action a. The difference in conditional expected rewards across the subtree is at most the item weight times the maximum, since each node's value sits within the subtree's range. If the best response has no reach, the error reduces to the negative of the action's reward, which is still bounded the same way.

I'm checking the last case, where the best response is the empty action. The value there is just the positive part of the best action's regret, and each action's regret is bounded by the item weight times the maximum. Step 2 picks the information set with the largest product of weight and maximum, along with the extended action that achieves it.

I'm checking that the per-item error stays within the item weight times the maximum, and the last case, where the best response is the empty action, also holds. Step 3 then bounds the total by summing the errors over every information set except the chosen one. The remaining question is whether the second inequality still holds when the member with the largest product is picked instead of the single best set.

I'm checking that the middle expression equals the sum minus the largest term, which is the same as the minimum over leaving out one index. Dropping the member with the largest Δ gives an upper bound, and each remaining term is at most L times its Δ, so the chain holds. The doc's remark is unnecessary but harmless.

I'm bounding the mass on each information set by noting that the opponent's reach probabilities there sum to at most one. Player i's perfect recall guarantees the histories in that set share one sequence of i's actions, so that sum is at most one, and the lifted opponent strategy is a valid behavioral strategy in the original game.

I'm also checking whether the bucket lifting affects the Δ_I term, and it doesn't. I'm considering a tighter bound that keeps the Δ_I·M_I structure, though I haven't settled on one yet. Next I'm verifying the U2 split: breaking a bucket B into parts B_1 through B_m reduces the total by at least (m−1) times the smallest c in B, so the claim holds.

I'm checking the item-three claim that the sum over the remaining information sets, minus the largest term, stays within the bound. Next I'm turning to the U3 check, where the aim is to bound NashConv in each epoch by a regret-based term plus the sum of the per-set errors, and I'm starting with how the C term relates to the bucket's psi value.

I'm checking the bucket bound for U3: each member's contribution to the regret term is at most twice its epsilon, and the regret of the bucket's own value is controlled by the norm of its accumulated Q. Children of a split start with Q at zero or inherit a norm-satisfying value, so the bound still holds once the partition is fixed for the epoch.

I'm checking the hidden conditions in Lemma 3: the orthogonality step needs every member of the bucket to use the same strategy in each iteration, and the norm bound needs the bucket's membership to stay fixed from its creation onward. Both hold, since buckets only split and children are new buckets, and the per-iteration bound on the payoff differences gives the needed squared norm.

Checking the lemmas for the epoch bound, I'm confirming that Lemma 1's NashConv decomposition only needs simultaneous updates and the uniform sequence-form average, so it holds for any sequence of profiles. The partition has to stay fixed during the epoch only for the definition of the bucket regrets and for Lemma 3. Next I'm looking at the estimator in Lemma 4, where the bound on the sampled reward term and its unbiasedness are what I need to confirm.

Next I'm checking how the partition's measurability interacts with the splits, and whether the threshold condition (T) is needed for the U3 bound. It isn't, so that hypothesis can be dropped from the statement. I'm also applying U1's second inequality to divide through by L_k, which gives the U_Δ term for the current partition.

I'm checking the remaining U2 claim: if the bucket splits are counted as τ, each one lowers U_Δ by at least min Δ, so the bound holds whenever min Δ is positive and is trivial when it is zero. When all the Δ_I are equal to Δ, U_Δ at the current partition is Δ(N − |P_k|), which is at most Δ(τ_max − τ), and that equals U_Δ(P_0)(1 − τ/τ_max).

I'm checking whether the U3 bound is even meaningful, since the extra term U_Δ(P_k) isn't scaled down by L_k and could be much larger than the trivial bound of about twice the root Δ.

I'm noticing that the bound from the first inequality is only useful while $U_\Delta(\mathcal P_k)$ stays below about $2\Delta_{\text{root}}$, since the trivial NashConv bound is twice the root range. With equal Δ's that means almost every bucket has to be a singleton before the result says anything. I want to state that limitation explicitly in the write-up.

I'm weighing whether the reach-weighted version of the U3 bound is actually useful. The summed counterfactual reaches at each depth layer are capped by the number of the player's sequences, so the bound grows with game depth rather than being trivially large, though it's still often no better than the trivial bound of twice the root range. I want to flag that limitation in the write-up.

I'm working through the lower-bound example now, checking that H_B can stay large while NashConv stays small, since Lemma 1 only gives an upper bound. For the lower bound to reach c·L·(ΣΔ − maxΔ), every member needs counterfactual reach close to L, which means the bucket's infosets have to be reached with near-certainty by the opponent.

I'm working through the single-player lower-bound example: a root with several actions, each leading to its own infoset in one bucket, where the opponent's reach stays at one so each member's counterfactual reach equals L. The idea is to set the bucket's strategy so the regret term stays large even though NashConv is small.

I'm working out a lower-bound example where the bucket's counterfactual reach is near one for every member, so the bound from the first inequality is nearly tight. With a single player and m infosets, each preferring a different action, the regret term stays zero and the uniform strategy gives a ratio of m/(2(m−1)), which is at least one half. I'm now asking whether using more actions per infoset pushes that constant closer to one.

Checking the uniform strategy with k actions: each infoset's best action gives regret Δ(1−1/k), so the bucket's total regret comes out to exactly L(k−1)Δ, which matches the upper bound from Lemma 1. That makes the constant tight at 1 when m equals k. For the two-action case with two infosets, the same calculation gives LΔ, again matching the bound. I still need to see whether the bound stays tight when m grows beyond k.

I'm testing whether the bound can be tightened for two actions with many infosets, where the labelling argument gives H_B at most a fraction of the sum of Δ's. The two-action case is where the constant is still uncertain, so I'm trying to see whether the ratio stays at one half or improves.

I'm weighing whether a trajectory-free bound for H_B could beat the constant when the bucket has many more members than actions. The idea is to average the min over the k+1 labels to get a fraction of the summed per-infoset terms, though I haven't confirmed the signs needed for that step yet.

I'm bounding the bucket's total regret using the per-infoset terms: for each infoset, the smallest of the label errors is at most the average over the action labels plus the empty label. Since at least one label gives zero error, this average comes to at most k/(k+1) of Δ_I times the counterfactual reach, which gives a trajectory-free bound of |A_B|/(|A_B|+1) times the summed terms.

I'm checking whether the two-action bound can beat the 2/3 fraction: comparing e(a) + e(b) against ΔM, using the sign of the summed difference between the two action payoffs.

Working out the two-action case now: for each infoset, the error terms for the two actions sum to at most Δ times the reach. That gives a bound of half the summed terms, which the example already matches exactly.

I'm working out the general-k case: summing the per-action errors over all actions, and bounding it by using the fact that the best label always gives zero error for the infoset.

I'm bounding the sum over actions of the per-action errors: for a fixed infoset, summing e_I(a) over all actions gives at most (k−1) times the term Δ_I M_I, by comparing the best action against the average. That lets me bound the bucket's regret by an average over actions, and I'm about to carry that through to the final constant.

I'm working out a tighter bound: summing the per-action errors gives at most (1 − 1/k) times the summed Δ·M terms, and that is exactly tight when the members split evenly across the actions. Now I'm checking when this refined bound beats the trivial one, which comes down to whether the member count is at most the number of actions.

I'm testing whether a two-player version works, where a dummy opponent is added so the game is zero-sum, and I'm noting that full traversal with no sampling makes the trajectory exact.

I'm checking the special case where all members share one action count: the bound is tight there, and the NashConv comes out to Δ(1−1/k) while the bound gives Δ(k−1), so the lemma is loose by a factor of k. I'm also thinking about whether unequal per-member Δ values would be needed to show the summed form matters.

I'm checking a uniform-strategy example where each infoset prefers a different action, with payoffs that differ across infosets. Then the average regret no longer cancels out, so the regret would have to be computed numerically along the RM+ trajectory. For a constant lower bound, the equal-payoff case already suffices.

I'm setting up a two-member example with unequal payoffs, where the first infoset prefers action a and the second prefers action b. Under the bucket strategy the regret on a comes out as the gap between the two payoffs times the total unplayed weight, so it is nonnegative, and RM+ should push the strategy toward a almost immediately.

I'm working through a two-member example with unequal payoffs, where the first infoset favors action a and the second favors b. The bucket's regret on b comes out negative, so the strategy should shift toward the larger-payoff infoset, and the leftover bound lands at the sum of the smaller payoffs, which matches the trivial bound.

I'm working through two examples to show the bound is tight: one with equal payoffs where the member count matches the action count, giving exact equality with constant 1, and one with two members and unequal payoffs, where the bucket's regret comes out to roughly the smaller payoff. I'll also check the refinement for larger member counts, where the factor drops to one minus one over k, and I still want to verify the second example numerically before trusting it.

I'm now checking the U4 bound on the event where the estimates are accurate: the reward gap is at most twice the sampling error, so the per-item error can be compared against the smoothed estimate plus a slack of four times the error.

Checking the U4 claim that the bound holds for every bucket and every interval at once: the label identity is purely algebraic, so it applies to any set of infosets, and the event covers all infosets, actions and times together. Since R_I is defined at each node from the current strategy, nothing depends on how the partition is fixed during the window, so the bound is uniform.

I'm checking the concentration constant in the Azuma bound for the sampling error, with increments bounded by 2Δ over a window of length 2^{j+1}, to confirm the exponent works out.

Checking the Azuma constant now: with increments bounded by 2Δ over a window of 2^{j+1} steps, the exponent comes out to 16·2^j·Δ², and the choice of λ_j makes the failure probability per window δ_j/N_A.

I'm checking the sampling-error step for the estimator: the per-action error is bounded by the reward gap, which follows from the uniform event, so the argument holds for every choice of ℓ without extra conditions. Next I'm turning to the U5 variance bound and how the conditional second moment of the estimator error is controlled.

I'm checking the variance bound for the estimator error: the conditional second moment is at most Δ_I² times the probability that infoset I is visited on that step. Under external sampling, that probability is the opponent-and-chance reach π_{-i}(I), since each infoset is visited at most once per traversal, so I'm taking that as the assumption to state explicitly.

I'm checking the predictable quadratic variation for the estimator error, where each step's conditional second moment is bounded by Δ_I² times the opponent-and-chance reach probability of I, so summing over the window gives a bound in terms of Δ_I² times the accumulated reach M_I(t).

I'm setting up a time-uniform concentration bound on the visit-weighted sampling error, starting from a Freedman-style inequality for martingales with bounded increments and a predictable quadratic variation.

I'm now working out the time-uniform concentration step, taking Freedman's inequality in its original form for one-sided bounded increments: the tail probability of the martingale reaching a level a while its predictable variance stays at most b falls off like exp(−a²/(2(a+b))).

I'm settling on the version of Freedman's inequality with the plain constant, without the 1/3 refinement, and I'll note the bibliographic detail. I could also prove the bound directly from the exponential supermartingale, which keeps the argument self-contained.

I'm checking the variance process for the estimator error, where the bound on the predictable quadratic variation goes through the opponent reach M_I(t), and I'm weighing whether a peeling argument can turn that into something expressed in the observed visit count.

I'm now checking the bound on the empirical side: $n_I(t)-M_I(t)$ is a martingale with bounded increments and conditional variance at most the reach, so Freedman's inequality should give $M_I(t)$ in terms of the observed visit count $n_I(t)$ plus a logarithmic slack. Solving that quadratic bound would let me replace the unobserved reach with $n_I(t)$, and I'm considering whether a direct self-normalized argument would avoid this two-step route.

I'm setting up the variance bound for the estimator error with a fixed infoset and action, writing the visit indicator and its conditional probability, and noting that the reward term is bounded by the same probability times the payoff range.

I'm bounding each increment by twice the reward scale, since the estimate and the true reward are both at most Δ in absolute value, and the true reward is also damped by the opponent-and-chance reach. Next I'm stating the standard Freedman-type supermartingale: with increments capped at c and a predictable variance sum, the exponential of λ times the partial sum minus a variance term stays a supermartingale for λ below 3/c.

I'm bounding the conditional expectation of the exponential of the increment using a Bernstein-type inequality, since each increment is capped above at c. That yields a factor in terms of the predictable variance, which is what the supermartingale argument needs.

I'm working out the exponential supermartingale step: for a fixed λ small enough relative to the increment cap, the exponential of λ times the partial sum minus a variance term stays a supermartingale. Next I'm choosing λ as a function of the target variance so the resulting bound takes the familiar square-root form.

I'm working through the scaled Freedman bound by setting λ = μ/(1 + cμ/3) with μ = √(2x/v), which makes the exponent collapse to √(2vx) + cx/3.

I'm now setting up a peeling argument over geometrically growing variance levels, so that on the good event the bound holds for every time step with the variance replaced by a constant multiple of the actual variance, with the log-factor slack assigned per level.

I'm settling on a two-step route: first peel the variance process and then use the unobserved reach, and I'm weighing whether to work with the martingale in its raw form instead, since the peeling would have to run on a quantity I can't observe.

I'm bounding the martingale $D_u = p_u - Z_u$, whose conditional variance is at most $p_u$, using a Freedman-style supermartingale with $\lambda = 3/4$. That should turn the gap between the reach $M_I(t)$ and the observed count $n_I(t)$ into a bound where $M_I(t)$ is at most twice $n_I(t)$ plus a logarithmic slack.

I'm tightening the bound on the visit count: the martingale gap between the reach and the observed visits gives M(t) ≤ 2n(t) + (8/3)x with no peeling. I'm also checking a sharper Bernoulli exponential bound, where λ = 1 yields M ≤ (n + x)/(1 − 1/e), roughly 1.582 times (n + x).

I'm working out a tighter constant by using the Bernoulli exponential bound directly: the exponential of the visit count's negative multiple, plus the reach term, forms a supermartingale. Applying Ville's inequality at λ = 1 turns that into a bound on the reach in terms of the observed visits plus a log slack, with the factor e/(e−1) in front.

I'm now going to turn the peeled Freedman bound into something I can actually compute, substituting the observable visit-count bound in for the variance term.

I'm now turning the peeled Freedman bound into something observable: the unknown variance gets replaced by an upper bound built from the visit count, with the max-level clipped at one. I'm checking that the bound is monotone in the variance term, so substituting that upper bound is valid.

I'm settling the final error term: a peeled Freedman bound whose variance is replaced by the observable upper bound $\bar M_I(t)$, with the peeling index capped at about $1+\log_2\bar M_I(t)$. That gives the per-infoset bound $\varepsilon_I(t)=2\Delta_I\sqrt{\bar M_I(t)\ell_I(t)}+\tfrac23\Delta_I\ell_I(t)$, with the logarithmic slack $\ell_I(t)$ absorbing the union over levels and actions.

I'm now doing the union bound over all the events: the peeled Freedman tail for each infoset and action, plus the reach-versus-visits event for each infoset. I'm choosing the per-level and per-infoset failure probabilities so that their sum stays within δ, and solving for the log-slack x_j that results.

Now I'm checking the peeling step: with a fixed level j, the Freedman bound holds with high probability, and when the variance is at most v_j, the deviation is at most √(2v_j x_j) plus a cx_j/3 term. I'm sorting out which level each time step falls into, so that the bound applies at the right j for the variance V_t.

I'm checking the per-level peeling bound, where the variance is at most twice the level's cap, and the level index is at most two plus the log of the variance ratio. Substituting the observable upper bound for the variance keeps the bound valid because it's monotone in that term.

I'm settling the final constant for the per-infoset error bound, with the log-slack depending on the current visit-count estimate.

I'm checking the last piece: with ε monotone in t, the interval error is at most ε(s) + ε(t), which I can cap at 2ε(t). I'm also noting that restarting the martingale at a random split time would be less safe, so the cumulative version is the one to keep, even though it leaves some slack.

I'm thinking about the interval case, where the radius depends on visit counts from the start up to time t rather than only within the interval. For mode E with fixed epoch boundaries, I could restart the martingale at each boundary and union-bound across epochs, which should tighten things. Last, I'm confirming the two-sided bound holds, since the lower deviation is also at most 2Δ.

I'm now summing the per-infoset errors over all infosets, bounding the sum of square roots with Cauchy–Schwarz, and I'm about to express the total visit count through the deterministic identity for the sum of visits.

I'm now counting how many of the traverser's infosets one traversal can touch, and I'm checking whether each visited infoset corresponds to a distinct own sequence, which would bound the total by the number of sequences.

I'm checking whether two different infosets of the traverser can share the same own-sequence, since if the opponent and chance outcomes are fixed, playing that sequence should lead to one deterministic path and so one infoset.

I'm checking whether two different infosets of player i can share the same own sequence. If the opponent and chance outcomes are fixed, following that sequence gives a single deterministic path, so it reaches at most one infoset of player i.

I'm checking that each visited node of the traversal corresponds to a distinct own sequence, since branching only happens at the player's own decision nodes and perfect recall makes each infoset map to one sequence, so the count of visited infosets is bounded by the number of the player's sequences.

Now I'm bounding the total visit count: each visited infoset of player i corresponds to a distinct own sequence, so the sum of visit counts is at most t times the number of sequences. Plugging that into the sum of the variance proxies gives the bound on the total.

I'm now collecting the per-infoset errors into a single bound over the average, using Cauchy–Schwarz on the square-root terms and the deterministic count of visited infosets against the number of sequences. That leaves a constant-times-square-root expression in the total visit budget, plus a linear term in the sum of gaps.

I'm comparing the result against the Azuma bound, which scales with the sum of the per-infoset gaps times the square root of t. With equal gaps, Freedman's leading term picks up a factor of about 0.63 times the square root of Σ/N relative to Azuma.

Now I'm checking the claimed gain: the square-root ratio comes out as √((|Σ₁|+|Σ₂|)/N), and since each infoset has at least one action, the sequence count exceeds N, so that ratio is greater than one, not a saving.

I'm checking the comparison with Azuma, and the claimed saving looks backwards: the ratio Freedman over Azuma comes out to √(Σ/N), where Σ = |Σ₁|+|Σ₂| counts sequences and N counts infosets. Since every infoset has at least one action, the sequence count is larger than N, so that ratio is above one, not a gain.

Now I'm seeing that the crude bound on the sum of visit probabilities, using the sequence count |Σ_i|, doesn't actually help. Each visit probability is at most 1, so the sum is trivially at most the number of infosets, which is smaller than |Σ_i|, so the sequence-based bound is weaker than the trivial one.

I'm noticing that the bound via the sequence counts is weaker than the trivial bound, since the number of infosets is below the number of sequences. The sharper way to control the sum is to group infosets by their parent sequence, because each group's opponent-reach probabilities sum to at most one. That makes the total at most the number of distinct parent sequences.

I'm now looking at how many infosets share one parent sequence, since that grouping is what would actually tighten the sum. In poker-like games, the player has many infosets that differ only by private or public cards, so their own parent sequences collapse onto far fewer distinct values.

I'm now seeing that the count of distinct parent sequences can be much smaller than the number of infosets, since many infosets share the same own parent sequence and differ only by what the opponent or chance does afterward. So the gain depends on the average branching of opponent and chance moves between the player's own decisions, and I'm looking for a sharper bound on the sum than this counting argument gives.

Now I'm trying a depth-based split instead: group the player's infosets by how many own actions precede them. At depth zero the opponent-reach probabilities sum to at most one, and at depth d they're bounded by the number of own sequences of that length.

I'm now realizing that the per-infoset reach probabilities don't simply count sequences: each private card's chance probability is folded into the opponent-reach term, so the sum over infosets at a given depth stays near one rather than growing with the number of own sequences. The real quantity is the expected number of the player's decision nodes visited in one traversal, which is bounded by the largest number of own decision nodes on any path in the traversal tree, not by the raw sequence count.

I'm defining a quantity Λ_i as the largest number of player i's infosets visited in a single traversal, taken over all opponent and chance outcomes. That count doesn't depend on the private cards, so it could be far smaller than the raw sequence count. I'd then bound both the deterministic sum and the expected sum by Λ_i, which is the tighter gain I'd been looking for.

I'm now checking the claim about the |Σ₁|+|Σ₂| bound against N, and it does exceed the infoset count, so the gain I was looking for doesn't come from sequence counts. The tighter quantity is the largest number of the player's infosets visited in a single traversal, which should be far smaller than the raw count.

I need to check what the task asks for: the comparison with the Azuma bound expressed in N, |Σ₁|+|Σ₂|, L and δ. Since |Σ₁|+|Σ₂| exceeds N, the claimed saving turns into a loss, so I'll restate the result with the per-traversal count Λ instead.

Checking the leftover term next: the additive piece of order (2/3)·x·Σ_I Δ_I/L decays like 1/L instead of 1/√L, but it carries a factor of N, so I'll compare it against the Azuma term to see which dominates at the sample sizes that matter.

Now I'm writing the combined bound, with the leading term scaling as the square root of Λ·t over L and a separate lower-order term scaling as N over L.

Still working out the bound on the weighted sum, where the cross term needs to be handled with Cauchy–Schwarz on the per-infoset gaps.

Checking the numerical coverage of the Freedman radius is the next step, to catch any error in the bound on the predictable variance.

I'm checking the per-infoset bound: the error in each term is at most its weight times the maximum, and that tail piece still has to be paired with the predictable-variance estimate. The conditional second moment is bounded by Δ² times the opponent-reach probability, which is what the (S2) condition needs. I also want to confirm that the supermartingale for the difference between the sampled and full quantities holds, because the conditional expectation of each update has to match the reach term.

I'm bounding the remaining sum with an empirical Bernstein variant based on the squared rewards rather than the count, and I'm checking whether that can be done directly or needs a separate self-normalized argument.

I'm now working out the variance bound for the empirical quadratic variation, using the same exponential supermartingale argument since each squared reward lies in [0, Δ²]. That should give the same constants as the Freedman-style bound, with the sum of squared rewards in place of the predictable variance.

I'm settling on a variance bound that holds for each sampled infoset and action: the sum of the squared rewards, Q, can replace the count of visits, since every squared reward lies in [0, Δ²]. Taking a union bound over the action pairs rather than the infosets gives a confidence term with ln(2N_A/δ), and the resulting quantity is tighter than the count-based version, with the two differing only in that logarithm.

I'm now setting the confidence radius for each infoset and action pair: the variance term uses the squared-reward sum, with a union bound over the action pairs and a log term that depends on the total number of actions.

I'm checking the Freedman radius constants now: the variance bound is at least Δ²/2, so the factor of two absorbs the leftover term, and the log-of-count correction in the radius comes out to a single clean expression.

I'm verifying the per-action Freedman radius by simulating Kuhn poker with external sampling, checking that the cumulative error stays within the bound, and comparing the summed radius against the Azuma-style bound. Once that holds, I'll update the member-sampling step so the per-action radius feeds into the convergence argument for the bucket.

Now I'm working on the member-sampling step: I want an importance-weighted estimate of the bucket's total error for each candidate action, plus an upper confidence bound on it. The simple route to an upper bound on the bucket's minimum is to check that the bound holds at whichever candidate currently looks best.

Now I'm settling on the union bound over the labels: if every per-label upper bound holds at once, the minimum of those bounds still sits above the true minimum of F, so I get the bound on H_B. I'm also noting the alternative of splitting the sample, picking the label on one half and evaluating it on the other, which avoids the union factor.

I'm settling on how to sample the members: a fixed distribution over the bucket that favors frequently visited infosets and stays positive for every one, drawn independently of the regret trajectory. I'm also keeping in mind that each e_I(ℓ) is only known up to its estimate plus a 4ε_I margin, so the estimator has to carry that uncertainty along.

I'm settling on how to draw the sample: the distribution over the bucket's members mixes visit counts from the previous epoch with a uniform part, so no member gets zero probability and the importance weights stay bounded. I'm also deciding to fix the sampling distribution at the start of the interval, so the tracked regrets accumulate over the whole interval rather than depending on which visits occur during it.

I'm now setting up the member-sampling estimator: each tracked member's regret is bounded on the concentration event, so its contribution to the bucket's total error can be capped at the smaller of its estimate plus the 4ε margin and the trivial bound Δ_I·L. The remaining question is whether the sampling randomness stays independent of the regret trajectory, since tracking itself doesn't alter the play during the interval.

I'm now checking the importance-weighted estimator for the bucket's total error: conditional on the trajectory, the sampled members are still i.i.d. from the fixed distribution, and each tracked quantity is nonnegative and bounded, so the estimate can be analyzed directly.

I'm writing out the upper confidence bound for the member-sampling estimator: a Hoeffding-style deviation term, with each sampled term bounded by its importance-weighted maximum, so the estimate of the bucket's total error stays above the true value with high probability.

I'm settling on the confidence bound for the sampled estimator: either a Hoeffding-style term scaled by the maximum importance weight, or an empirical Bernstein bound that uses the sample variance and gives a tighter correction.

I'm weighing whether to use Hoeffding as the main bound, since I can prove it directly, and keep empirical Bernstein as an alternative with its citation. With sampling probabilities proportional to each member's gap, the per-sample weight collapses to a constant times the sum of gaps, so the radius reduces to a clean expression.

I'm working out the Hoeffding and empirical Bernstein radii for the member-sampling estimator at n=16 and k=3: Hoeffding comes out near 0.37 of the trivial bound, while empirical Bernstein is worse, around 0.79, so with so few samples the bound gets only modest help.

I'm weighing a sampling design where visit-proportional weights could give huge importance weights for rarely visited members, so I'm considering capping by the per-member error bound instead. That only works if the sampling distribution depends on something known at the start of the interval, and I'm not sure it can be done without the tracked regrets themselves.

I'm weighing a different sampling design: instead of sampling members in proportion to visits during the interval, I could do reservoir sampling over visit events, but then tracking would only start after a member is included, so its regret wouldn't cover the whole interval. A two-phase scheme fixes that, selecting the sample from the previous epoch and tracking during the current one, which is the design I'm assuming.

I'm checking whether the visit-proportional weights can be computed at all, since each member's prior-epoch count is only known once it has been sampled. That leaves the Hansen–Hurwitz estimator without a usable p_I, so I'm considering estimating the probabilities from something else.

I'm weighing a hash-based design instead: each member is included independently with a fixed probability by hashing its key, so the inclusion probability is known in advance and tracking can start at the beginning of the interval.

I'm now looking at the unvisited members: their tracked regret is zero, but the uncertainty margin 4ε still enters their term, so I need to check how much that inflates the estimate when the member set isn't fully enumerated.

Next I'm checking the unvisited members: their tracked regret is zero, but the uncertainty margin still contributes to the total, and I need to handle that term exactly rather than guess which members never got visited. I'm settling on stating the sampling assumptions explicitly, including that the sample's randomness is independent of the trajectory and that tracking doesn't alter the learning dynamics during the interval.

I'm working through which sampling designs satisfy the assumptions: fixed, known inclusion probabilities, tracking that covers the whole interval, and independence from the trajectory. Enumerating members with probability proportional to their gaps works for small games, and a hash-based uniform inclusion works without enumeration. The visit-proportional reservoir breaks all three conditions, so I need a variant that keeps the probabilities known.

I'm settling on stating the sampling assumptions outright: known inclusion probabilities, tracking over the whole interval, and independence from the trajectory. The visit-proportional variant breaks these, since its probabilities can't be known before a member is sampled, and the nonlinear regret term can't be recovered from visit events. So I'll go with assumption-based designs and leave the exact reservoir case as an open question.

I'm drafting the formal statement for this sampling estimator: fix the interval and bucket, define a capped per-member gap term, and draw the sample i.i.d. from the chosen probabilities with importance weights.

I'm stating the concentration result for the sampled estimator: conditional on the trajectory, a one-sided Hoeffding bound on each candidate's estimate, with a union bound over the labels, gives a radius scaled by the largest importance weight.

I'm checking the union bound over the buckets and decision indices, so the confidence level gets split across them, and I'm also verifying that the minimum over the labels still carries through the concentration step.

I'm considering a sample-splitting variant: pick the candidate label on one half of the samples, then evaluate its estimate on the other half, so the radius only needs to cover a single fixed label rather than a union over all of them.

I'm checking the union bound against a split-sample alternative: the split only helps when the action set is very large, so for small action sets the union bound is the better choice. Next I'll run a quick coverage simulation on the sampled bound in a small example, then move on to constructing the last-split-time example for Task 5.

I'm working out a concrete example for the last split time: two members in one bucket, each with a tiny payoff gap, plus chance noise in the sampled payoffs. The gap is too small to tell apart early on, so the label test needs on the order of 1/ε² iterations before it settles.

I'm now weighing whether a spurious label difference from noise could trigger the split early, which would make the last split time arbitrarily small for a noisy test. So a 1/ε² lower bound can only hold for tests that control false label differences, not for every possible rule.

I'm arguing the lower bound with a two-point comparison: one game where the two members differ by ε, and one where they don't. A rule that reliably splits in the first but not the second has to tell their observation distributions apart, and the divergence up to time T grows roughly like Tε², which gives T on the order of log(1/δ)/ε². I'm still checking whether the argument needs the rule to avoid splitting the consistent game at all.

I'm testing whether a deterministic statement holds with exact regrets and no sampling, where the labels are argmax values and the split should come quickly when the threshold is zero. A threshold that scales with the gap and the square root of the horizon might still delay the split, and I need to check that case.

I'm checking whether the Hoeffding-style threshold can delay the split: with exact regrets, I_2's regret grows like Lε/2 while the threshold grows like Δ√(L ln(1/δ)), so I_2 only gets a label once L is on the order of ln(1/δ)/ε². Meanwhile I_1 already has label a, so the labels differ as soon as I_2 gets any label, which means the early split is the one to watch.

I'm noticing that the label rule counts ∅ as its own label, so one member with a label and another without already forces a split, and that would settle things early. To keep the split from happening quickly, I'd have both members weakly prefer different actions, with I_1 favoring a and I_2 favoring b, each by a small margin ε. In the exact-regret case the bucket's mixing probability then stays at one half, and I_1's regret for a works out to about Lε/4.

I'm working out the threshold for this game: both members stay at an empty label until the regret gap of about Lε/4 clears the Hoeffding radius, which pushes the split to roughly 16Δ² ln(1/δ)/ε² iterations.

I'm working through the example for the last split time: two members in one bucket whose preferences differ only by a small margin ε, with the payoff noise set so the label test needs many iterations before it can separate them. With the Hoeffding-style threshold, both members stay unlabeled until their regret gap clears the radius, which pushes the split out to roughly 16Δ² ln(1/δ)/ε² iterations. So no single game-independent bound on the last split time holds.

I'm now checking how the sampled regret for I_1 behaves under the per-visit noise. Each term has a conditional mean of at most ε, so the total drift is bounded by nε, and an Azuma bound on the martingale part should show the label stays empty unless nε is on the order of √(n ln(1/δ)).

I'm settling on the deterministic version of the example: both members slightly prefer different actions by the same margin, so the exact-regret label stays empty until the gap clears the Hoeffding radius, which pushes the split out to about 16Δ² ln(1/δ)/ε² iterations.

I'm seeing that the deterministic version with a payoff range of ε gives a threshold that scales with ε too, so the delay disappears. To keep the gap small while the range stays at 1, I'd need payoffs after the action that are spread across the full range but only slightly different in mean between a and b.

I'm now trying a third dominated action c with payoff −1 to inflate the payoff range to about 1 while keeping the gap between a and b at ε, so the threshold doesn't shrink with ε. I still need to check whether the three-action dynamics push c's weight to zero quickly.

I'm working through the three-action version now: with a dominated action c at payoff −1, the range stays near 1 while a and b differ by ε. After the first round the bucket settles on p=(½,½,0), so I_1's per-iteration regret for a comes out to about ε/4.

I'm settling on a concrete example for the exact-regret case, with a Hoeffding-style threshold, and then deciding whether ES sampling needs a separate argument. The clean route is to prove the statement for full traversal first, and only then handle the noisier sampled version, probably through an Azuma-type bound.

I'm switching to a cleaner lower-bound setup where the root player picks which of two information sets to enter, so both get visited every iteration and the sample count is fixed at L. At each of them, the two actions pay out with a small edge in opposite directions, and I'm working out how the threshold then gates the split.

Now I'm working out the sampled version: each visit's difference between the two actions is random with mean ε, so the sum of the weighted differences stays close to Lε, and I'm bounding the martingale part with an Azuma-style argument.

I'm bounding the sampled regret for the first information set with an Azuma-Hoeffding argument, since each sampled difference has range 2. The radius then reads as a threshold that only gets crossed when the drift term Lε is at most half of θ, which is the condition I'd need to keep the label empty.

I'm checking whether the Azuma-based tail bound for the sampled regret still sums over the rounds. Taking the split threshold at η = 1/4 gives an exponent of 9/16 on δ_d, and the resulting series over d has a Riemann zeta sum that I still need to evaluate.

Tidying up the constants is getting messy, so I'm considering a cleaner route: an information-theoretic lower bound that doesn't depend on the splitting rule. The idea is that any rule which reliably avoids splitting consistent buckets must spend on the order of ln(1/δ)/ε² iterations before it can separate two hypotheses differing by ε.

I'm bounding the KL divergence between the two games' trajectory laws. Only I_2's two Bernoulli observations differ, and I'm estimating their per-sample KL as roughly 2ε²/(1−ε²) for ε ≤ ½.

I'm bounding the KL divergence across T iterations by the per-iteration two-Bernoulli term, giving roughly 16Tε²/3, and plugging that into the Bretagnolle–Huber inequality to relate the false-split and detection probabilities.

I'm settling on the rule-independent route: a Bretagnolle–Huber style bound on the KL between trajectory laws gives a lower bound on the iterations needed to split, so it doesn't depend on the splitting rule. That leaves the precise claim to pin down: for rules that are δ-valid, that lower bound applies, while the actual algorithm's z-test may not be valid.

I'm checking whether the normal test stays valid in this game: under ES the sampled regret is a weighted sum of bounded differences, and its squared sum is roughly L/8, so a fixed z-threshold would be crossed after a number of iterations that doesn't depend on ε.

I'm checking whether the split in the game with a slight edge still gets called early by chance, since the labels can differ on noise alone at each decision even though the true split is right only in one of the two games.

I'm weighing whether a game-independent bound on t* can exist for the fixed-level z-test. The key point is that a bucket whose members are all rarely reached keeps returning empty labels, so the wait before a split depends on how often those members are visited, which varies from game to game.

I'm adding a second mechanism for a slow split: if a bucket's members are reached only with small probability ρ, the first visit alone takes roughly 1/ρ iterations, so any rule that treats unvisited members as empty labels can't split before then.

I'm dropping the idea of a second mechanism, since unvisited members get labeled ∅ and split off, so the last split can still happen early. That leaves only the question of whether a fixed-level z-test can have a game-independent bound on the number of decisions, which may be possible through geometric-style arguments.

I'm noting that the lower bound only covers rules that control false splits, so for the fixed-level normal test this example doesn't give a bound yet. Then I'll go back to the exact-regret version with a Hoeffding threshold, where full traversal and symmetry give uniform play, and check the per-action regret values under the own-action-root convention.

I'm working out when the first split happens in the exact-regret version: the label stays empty while the sampled regret L·ε/2 is at most the threshold, which bounds the split time from below by about 8 ln(1/δ)/ε². Over that stretch, the total Hamming-style gap H_B/L sits at ε, since the two members each contribute ε/2. Next I'll compare this with the NashConv of the averaged strategy, where the best response is ½ + ε/2.

I'm checking the KL calculation for the game G_ε, where one information set's action has its probability shifted by ε, and I'll confirm the resulting bound on the number of iterations before a split.

I'm now checking the game G′, where both information sets prefer action a by the same margin, so the bucket is consistent and any split there would be a false one. I want a δ-valid rule to stay unsplit in G′ with high probability, and I'm starting to count the Bernoulli observations each iteration provides.

I'm checking the KL between the two Bernoulli leaves: with p = ½ − ε/2 and q = ½ + ε/2, the divergence simplifies to (q − p)·ln(q/p), which is ε·ln((1+ε)/(1−ε)).

I'm bounding the KL term: the log ratio comes out to at most 8ε/3, so the divergence over T iterations is at most 16Tε²/3. I'm then feeding that into the Bretagnolle–Huber inequality to turn the false-split bound into a lower bound on the time until a split in the ε-margin game.

I'm checking the tail bound: for any T up to (3/(16ε²))·ln(1/(4δ)), the probability of having split by T in the ε-margin game stays at least δ, and that gap grows without limit as ε shrinks. I'm also deciding how to define the split event for the case where no split ever happens.

I'm now moving to the harder part: getting an upper bound on the last split time under a margin assumption. The catch is that the splitting rule can make false splits from noise, which would push the last split later, so I'd rely on the margin label sets from Lemma 9 to keep truly consistent buckets from splitting on the good event.

I'm working through the margin assumption next: if a bucket is not consistent in an epoch, its trajectory-level gap is at least γ times the epoch length. Combined with the Lemma 9 margin sets, that forces any bucket whose gap exceeds the margin threshold to be split, so for long enough epochs every bucket ends up either truly consistent or split.

Here I'm weighing the upper-bound side: the splitting rule can split falsely on noise, so a consistent bucket might still get split late. Margin-based epochs let me say that after some point, each epoch either contains a split or has zero exact disagreement, but consistency doesn't carry over from one epoch to the next, so this alone won't bound the last split time. What it does give is that only a limited number of epochs can contain splits, and the rest have a small NashConv.

I'm looking at whether a game-only margin assumption could guarantee that a bucket which is consistent in one long epoch stays consistent afterward, since that's what would pin down the last split time. For each infoset I'm considering the counterfactual best-response gap as the candidate condition.

I'm now considering a game-only margin condition: for each infoset, one action stays strictly better than the others by at least some fixed γ under every strategy profile. If that held, each infoset's true label would be the same action throughout, which would make the consistency question much easier to settle.

I'm now looking at a game-only margin condition where each infoset has an action that is strictly best by some fixed gap under every profile. Under that condition the best action is always an extended argmax, so a bucket whose members all share the same best action would never be split on the good event. Mixed best actions inside a bucket are the remaining case I still need to handle.

I'm working through the case where two members have different best actions and share a bucket: their combined counterfactual errors against the empty label would have to be bounded below by the margin times the reach probabilities of the actions not chosen.

I'm working out the lower bound on the bucket's total error: the mixed-action case splits into the cases where one member's best action is the other's bucket label, and where the null label gets charged the summed reach-weighted gaps. Each of those is at least the margin times the smaller of the two members' reach masses, so the bucket error is bounded below by that minimum.

I'm checking whether a game-only margin can bound when the last split happens, and it looks like it can't in general: if the opponent's strategy stops reaching an information set, its label doesn't matter, but the bucket could still be split late once the opponent starts reaching it again.

I'm working out a two-part result for the game-only setting: a local dominance margin, plus a reach lower bound that keeps each infoset's counterfactual reach from vanishing. Under the margin-label rule on the good event, buckets whose members share the same dominant action will never be split.

I'm checking whether the game-only margin can pin down the last split time. If each infoset has a locally dominant action and the opponent's reach stays bounded below, members sharing that action never get split, but a bucket mixing different dominant actions can still be split by a representative label that isn't the dominant one, so I need to see whether the rule keeps that from happening.

I'm checking whether the representative-label rule can cause a problem here. If each member's ε-near label set is limited to the dominant action and the empty label, then whichever of those two comes first in the fixed ordering could become the representative, so members of the same bucket might end up in different children.

I'm now checking whether rep(I)=a*_I holds once the threshold is met: if the label order puts actions ahead of ∅, any bucket with at least two distinct best actions should break apart into single-action children on a large enough epoch.

I'm checking whether each bucket must be split: the members' shared mass intersection leaves only the null label, so if the total error bound exceeds the threshold from the splitting rule, the bucket gets split, and I'm going to check each child next.

I'm now checking how the bucket-splitting argument closes out: grouping by the representative a*_I works once the margin threshold is met, so after that epoch every bucket is pure in its dominant action and never splits again. That gives a bound on the last split time, t* ≤ t_{k_0+1}, where k_0 is the first epoch whose margin term beats eight times the summed confidence widths over the bucket. I'm about to plug in the Azuma bound on those widths to make the threshold explicit.

I'm settling the last-split bound: with the reach lower bound and Azuma widths, the threshold on L gives t* ≤ 2L_{k₀}, and the first epoch past the threshold has length under twice that, so t* ≤ 4L°.

I'm weighing whether the game-only assumptions are natural enough: requiring a strictly dominant action at every infoset would make the game nearly trivial, since play would be pure and determined by backward induction. I'm asking whether a weaker assumption could still support a trajectory-independent conclusion, or whether this is the only form the margin argument can take.

I'm now considering whether the regret-based labels could flip forever at mixed-equilibrium infosets. If two members of a bucket need different mixing probabilities, the bucket can't stay shared, yet the regrets may all stay small enough that the labels never separate them.

I'm now setting up a general theorem under a trajectory margin condition: for each epoch and bucket, the bucket is either interval-consistent or its inconsistency term is at least a fixed multiple of the epoch length. That covers the general case, while the game-only dominant-action version stays as a special case, and I'll be upfront that the general-game question is still open.

I'm settling the final form of the result: a threshold on the epoch after which no bucket can still be split wrongly, and a count of how many epochs past that point can still show inconsistency.

I'm now writing out the two parts of the final result: the trajectory-margin theorem, with its bounds on the number of inconsistent epochs and the NashConv once no splits happen, and a note that the bound on the last split time doesn't follow from that assumption alone.

I'm weighing how to state the result in terms of the NashConv bound: among the epochs after k₀, at most τ_max can contain a split, so I could output the averaged strategy from whichever certified epoch has the smallest bound so far, rather than relying on the final iterate.

I'm considering whether a simple averaged output could work, since the worst-case bound from picking the best certified epoch grows exponentially in the number of split epochs and is too weak to be useful.

I'm now weighing whether a trajectory assumption that is natural enough could still give a bound on the last split time. The game-only version gives a clean result but is nearly trivial, since dominant actions mean pure play, while the trajectory margin alone only yields the weaker bound that grows exponentially in the number of split epochs.

I'm now trying a per-infoset version of the margin condition: each infoset has a fixed label, and its top action should lead the others by a regret gap proportional to the epoch length. That might be natural enough to bound the last split time without assuming dominant actions.

I'm now looking at whether a per-infoset margin, where each infoset's best action beats the others by a linear regret gap in every epoch, could be natural enough to bound the last split time without assuming dominant actions. It would be implied by the game-only assumptions with a constant, but it likely fails for off-path infosets whose reach goes to zero, so I still need to restrict the condition somehow.

I'm checking whether a bucket's shared label can be the null label even when its members' R values are negative: if each member's regret against the best action is too negative, the label set collapses to just ∅, so the bucket could look consistent in one epoch and inconsistent in the next.

I'm now checking whether a labelling rule that ignores the null label and uses only an argmax margin over actions can still give a valid bound on the error term for non-split infosets. If a common action lies in every member's margin set and the maximum regret is nonnegative, the error stays within the margin; I still need to see what happens when every regret is negative.

I'm checking whether the null label is really needed: if the argmax-only labelling drops ∅, a bucket could look consistent through a common action even when every member's regrets are negative, so the bound depends on which label set I use.

I'm testing whether the action-only labelling rule, with no null label, still keeps the H bound under control. If every member's regret for the best action is nonnegative, the common-action error is bounded by the margin, but if all regrets are negative the per-member error could grow, so I'm checking whether the sum of positive parts still closes the gap.

I'm checking whether the null label is really needed for the error bound: if every member's regret is negative, dropping ∅ leaves a residual term that the margin argument doesn't control. So I'm working out how large that leftover term can get, and whether I'd have to give up the game-only result to bound it.

I'm now checking whether the game-only assumption can be loosened: I'd need the reach of two infosets in the same bucket with different best actions to stay bounded below across every profile, not just the dominant-action setting.

I'm weighing a candidate direct assumption instead of the pair (G1)+(G2), but I need to check whether dropping the reach condition leaves the bound provable. If a member of an initially mixed bucket has a small margin, it could land in the wrong child, so I'd still need the reach lower bound for every such member.

I'm now stating a single uniform margin assumption instead of the pair of conditions: for each information set there's a fixed best action that beats every other action by at least γ in counterfactual value, across all behavioral profiles. Since it quantifies over every profile, it depends only on the game, and it can be weakened to profiles lifted from the partitions between the initial partition and the discrete one.

I'm checking whether the margin assumption can be limited to infosets that could ever be split, since singleton buckets never split. The root, though, fails the uniform dominance condition in my toy example, because both branches have equal value, so I need to restrict the assumption to non-singleton initial buckets.

I'm stating the theorem under a single uniform margin assumption (G_γ) on the non-singleton initial buckets, since singletons never split. With the actions-first labelling and the doubling schedule, I'm working toward a bound on the last split time t* in terms of the epoch where γL_k exceeds 8E_0 at the next epoch boundary, plus the Azuma-based E_0(t) term.

I'm now re-deriving the bound carefully under the uniform margin assumption: for any non-singleton infoset and any interval of length L, the cumulative regret gap between its labelled action and every other action is at least γL. Then I'll use that to control when the last split can happen.

I'm working through the bound: the regret gap forces the best action's cumulative regret to be nonnegative, so it sits in the member's margin set and the per-member error is controlled by the margin.

I'm now showing that the argument works bucket by bucket: if two members of a bucket want different best actions, the label choice can't fit both, so the error sum is at least γL, whether the label is an action or the null label. The null-label case follows because the two members' σ-weights on their best actions sum to at most one.

I'm checking the split step now: once the epoch's margin exceeds four times the bucket's accumulated η, the mixed bucket has to split, and each member's non-best actions fall out of its margin set, so its representative is its own best action.

Since every bucket of the initial partition gets split only until it is pure, the claim that all buckets are pure after the epoch-k₀ decision holds, and pure buckets stay unsplit on the good event, so the last split time is at most t_{k₀+1}. I'm also noting that earlier splits before k₀ can produce impure children, which is fine for the argument.

Next I'm confirming that once every bucket is pure, the per-epoch error H_B is exactly zero because all members share a common label, so the NashConv bound reduces to the sampling terms alone. I'm also noting that the final bucket count is the minimum possible, since each mixed bucket only splits into its distinct best-action classes.

Now I'm checking the epoch-average bound for the doubling schedule: with epoch lengths L_k and the final time T, the NashConv after k_0 depends only on the sampling term, while the epochs before k_0 still carry the split-error term.

I'm now writing out the NashConv bound for the doubling schedule at T equal to the epoch end, where the sampling term comes to roughly 2ΣD_B√|A_B|/√T and the margin-error term to 16ΣΔ_I times a log factor over √T. I'm also adding the indicator term that switches on while T is at most the last split time T*.

I'm working out a cleaner way to state the bound: I want the first epoch where the margin beats the accumulated error term, and I'm defining the threshold L° as the smallest length beyond which that inequality keeps holding.

I'm checking whether the threshold condition holds for the epoch length: the requirement γL_k > 8E_0 at the next boundary reduces to L_k > 2048·D_0²·Λ(2L_k)/γ². Since Λ grows only doubly-logarithmically, the ratio Λ(2L)/L should shrink as L grows, which would make the condition hold from some point onward.

I'm checking that the log-term ratio shrinks as the epoch length grows: the derivative of the log factor times L stays below the factor itself, so the threshold condition holds beyond some point and defines a clean cutoff.

I'm thinking about whether to sanity-check the whole theorem with a small simulation: a toy game satisfying the margin condition, run with the noisy estimates and Azuma radius, to confirm the split happens no later than the bound and that the resulting children are pure.

I'm sketching the trajectory-margin version of the result as a short second proposition, with a proof of its parts (a) through (c). I'm also considering a weaker explicit bound: over any window of τ_max+1 late epochs, at least one must be a non-split epoch, so the output from that epoch has a controlled NashConv.

I'm now sanity-checking the trajectory-margin remark: if a non-split epoch can be certified from the Lemma 9(iv) condition, a window of late epochs must contain one, giving a bound that is exponentially loose but explicit. Next I want a numeric check on a Kuhn-size game with bucket RM+, comparing the actual per-epoch error against the U1 bound in both forms, and then with exact regrets (where it should match exactly) and with the Azuma and Freedman noise radii.

I'm setting up a Kuhn poker test with buckets, comparing the per-epoch error and the U1 bounds against the exact and sampled regret versions, and checking the Freedman coverage across repeated runs.

I'm checking the Kuhn-style subtree payoff ranges for the Δ_I values, since the range depends on which hands the opponent can hold. I'll have the code compute these directly rather than work them out by hand.

Still writing the Kuhn-style game code...

Still writing the Kuhn game code...

Still writing the best-response computation for the Kuhn test...

Still writing the best-response code for the Kuhn test...

I'm setting up the last numeric checks: a tight lower-bound example for the per-epoch error at a few sizes, a Kuhn-style run with coarse buckets tracking the error bounds against the actual per-epoch error, and then a sampled version comparing the Azuma and Freedman noise radii for coverage.

I'm setting up the last experiments: a tight example in which the member-sampling bound gets checked for coverage against exact regrets, and a margin-threshold test that compares the observed split time with the 8·ln(1/δ)/ε² estimate.

Checking the Kuhn poker counts: player 1 visits at most two infosets per traversal, and player 2 visits one, so Λ₁ = 2 and Λ₂ = 1. With N = 12 and the infoset totals summing to 26, the ratio gives sqrt(Λ/N) ≈ 0.5 against sqrt(Σ/N) ≈ 1.47, which is the tighter sampling term I wanted to confirm.



---
I'm checking whether the uniform-random nashconv of about 0.9167 in Kuhn poker matches the known value, and it does, since OpenSpiel gives roughly 0.91666 for that policy. Next I'm setting up the first experiment, focused on tight examples for player 1.



---
I'm working through a worked example where H_B comes out to exactly 300, checking the first iteration's probabilities and the sum of the ψ terms. Then I'm rechecking the refined bound (1−1/k)ΣΔM and going back over its proof, since I already worked it through earlier.

Now I'm re-verifying the bound on the sum of errors: the ψ ≥ 0 case and the max R < 0 case each come to at most (k−1)ΔM, so taking the minimum over actions gives the (1−1/k) factor.

Now I'm checking that the bound stays monotone when a block is split into children, since the minimum of the children's sums can't exceed the minimum of the whole. Then I'm moving on to the Kuhn exact case, E2.



---
I'm checking whether the bound from the root value, 2×4 = 8, is actually right for NashConv in this zero-sum game, since the 18 I computed already exceeds it.

I'm working out that NashConv in a zero-sum game is bounded by the whole game's payoff range, Δ_root = 4, not by 2Δ, so the 18 I had already overshoots it. Next I'm checking when the U3 bound drops below Δ_root, which only happens when the infoset ranges are small or the tree is fully split, and I'll weigh that with the M-weighted version before moving on to E3.



---
I'm comparing the U4 bounds: Azuma gives 8.9 and Freedman gives 0.81 at t=4096, a ratio of about 11. But the Σε ratio is only 0.155, around 6.5×, so the gap varies by bucket. I'm starting to check the bucket P0 values, where the increments are 3, 4, and 3.

Checking the Azuma figure for U4 gives about 8.8, which matches the earlier 8.9. The Freedman term looks small because its sum of squared regret values is small relative to the squared increments. The plug-in estimate with zero error can land below the true value, so it isn't an upper bound, while U4 is. Next I'll check the member sampling coverage.



---
The estimator re-ran cleanly, and the check holds up: the minimum of the unbiased estimates runs low (8.40 against 9.35 at n=16), while the upper-bound coverage is fine. At n=16 the upper bound of 17.0 sits under the 22.5 from U1, so it is modestly informative, though under a uniform prior it is vacuous at 69. These payoffs assume equal reach. Next I'm moving on to the ε-margin example.

I'm setting up the ε-margin example now: first working out the exact Hoeffding threshold for the first split epoch, then checking the margin-label rule against the bound. For the fan game with two actions per member and gap 0.5, the threshold comes out around 360k samples, so I'll simulate the epochs directly and compare the observed split time against that bound.

Now I'm checking whether a Freedman-style radius could also serve as the bound. The general claim still holds: the split is forced at any epoch where the margin condition is met, even with a data-dependent radius, so the first such epoch bounds the split time.

Next I'm simulating the fan game directly with two members and gap 0.5, sampling both action payoffs each iteration. The threshold comes out to roughly 1.6 million iterations, which a plain Python loop can handle in a few seconds.

Now I'm working out when the bucket's split condition would be met in the observed run. Under the relevant bound, the excluded action drops out once the cumulative gap exceeds four times the radius, which works out to roughly 24.6k iterations. Keeping both actions in the candidate set requires the cumulative payoffs to stay within the radius, which caps things near 98k, so the observed split should land somewhere around 100–200k and I'll compare that against the 4L° bound.

I'm planning the exact Hoeffding check for the first split epoch: I'll build the fan game with chance leaves so the regrets come out exact, then find the first epoch where the confidence radius is beaten by the margin. I'll code both that and the simulation.



---
Checking the gap=1.0 case, the payoffs come out deterministic, which is expected. For case (a), the sample count needed scales as 1/ε², quadrupling with each halving of ε, and it still meets the 8 ln(1/δ)/ε² bound. I also confirm that H_B/L equals ε, which gives H_B = L.

Now I'm checking the hidden conditions behind the bucket term, including whether children inherit state from their parent, since that changes the bound.

Next I'm checking the regret bound's hidden assumptions: children start from zero, so the ancestor's D has to stand in for the current bucket's D. Sampling is simultaneous, and the bucket term needs to be defined for the current bucket's members rather than the whole partition.

I'm checking the claim that NashConv is bounded by Δ_root, since it's zero-sum and the best-response terms split into one max per player. I also see that the bound U_Δ is numerically weak, since it usually comes out larger than Δ_root (18 versus 4 in the Kuhn case), and the bucket-split count τ should be stated in terms of bucket splits.

Checking the uniform-Δ case, the last term of U3 doesn't vanish: with every bucket sharing Δ_root, U_Δ(P_k) comes out to Δ_root·(N − |P_k|), which stays at or above Δ_root until the partition is complete.

I'm working through the uniform-Δ case, where the last term of the bound stays at or above the trivial Δ_root until the partition is fully resolved, so it only becomes informative for non-uniform Δ. I'm also checking the M-weighted version, which gives 4.67 against the trivial 4 in the Kuhn example, and it only beats Δ_root if the deeper Δ values are small.

Now I'm checking the sum over a player's infosets, weighted by the opponent's reach probability, to see whether it stays under the constant Λ_i.

I'm checking that the bound on the sum over a player's infosets, weighted by the opponent's reach probability, stays under Λ_i, the most i-infosets a single ES traversal can visit. I also see that the doc's bound by the number of sequences is weaker than the trivial count of infosets, since the sequence count is at least one plus the number of infosets.

Now I'm writing out theorem U5 precisely, starting from the assumptions (S1) and (S2), and checking whether the visit-probability assumption (S2′) is even needed for the Q-version.

I'm noting that the sample-count argument only needs the conditional-mean and bounded-magnitude assumption, since the supermartingale step and the deterministic bound on the sum of squares already give the Q-version. So the visit-probability assumption isn't needed for validity, only for reading the magnitude through M_I. Now I'm setting up the precise statement of U5 around the cumulative regret quantity for each infoset and action.

I'm writing out the confidence radius for each infoset-action pair: a variance term built from the summed squared rewards plus a log-confidence term, combined into a bound whose failure probability is controlled by δ. Next I'm defining the event that this bound holds simultaneously across all infosets, actions, and times.

I'm now setting out the proof of the concentration statement: first the variance bound from the conditional second moments, then a Freedman-type supermartingale lemma for bounded martingale differences.

Now I'm working through the exponential inequality that the supermartingale step relies on, bounding e^y by a quadratic term when y stays below the 3 threshold.

Now I'm working through the supermartingale step, bounding the exponential term with a quadratic when the scaled variable stays under the threshold, and then applying Ville's inequality to control the failure probability. Next I'm setting up the peeling argument and looking at the variance proxy built from the normalized squared rewards.

I'm writing out the step that turns the Freedman-type bound into a union bound over the two tails, using a peeling schedule where each level gets a budget that shrinks with the square of its index.

Now I'm checking the confidence-radius constants: the union bound over the peeling levels sums to δ/2 per tail, and the variance step adds another δ/2, so the total stays at δ. I also confirm the log-term in the radius matches the peeling index.

I'm checking the peeling step now: for the lowest level, where the variance proxy stays at or below Δ², the bound reduces to a square-root term plus a log term, and the log-confidence index is still large enough to cover that level.

Now I'm checking the peeling step: the index j is bounded by the log of V_t over Δ², so the log-confidence term in the radius covers every level that can occur. Next I'm summing the per-infoset radii over a player's infosets and using the visit-count bound Λ_i to control the total.

Now I'm bounding the sum of the per-infoset variance-based terms, using the visit-count bound and the maximal gap, to get a combined estimate on the averaged quantity.

Now I'm working out the Azuma-style comparison, where the confidence radius scales with the square root of t times Λ. With the Δ values uniform and t large relative to N over Λ, the ratio of the two bounds settles to a constant involving sqrt(e/(e−1)).

Now I'm working out the final bound in terms of the total number of sequences, the number of the player's infosets, the horizon, and δ, which comes to a constant times the largest gap, times the square root of the sequence count times the log term.

Now I'm checking whether the Freedman-style bound for the H_B term can be tightened to the minimum of the two candidate bounds.

Now I'm setting out the Freedman-type bound for the H_B term, taking the minimum over the label-wise error terms and the per-infoset confidence radii, with the max over actions for each infoset.

I'm now setting out the assumptions for the mode-E result: the (S3) condition, RM+ with zero-regret children, epochs doubling as L_k = 2^k L_0, and a split rule based on the Lemma 9 margin set. I'm also noting the representative order that puts actions first and the empty set last.

Now I'm stating the conclusion on the event E_δ: pure buckets are never split, the final partition matches the a*-classes within each initial bucket, and from epoch k₀ on the hazard term vanishes.

Now I'm checking the bound on the last term: the sum over infosets of the per-infoset epsilon terms, scaled by the epoch length, comes to roughly 16 times the gap sum times the square root of the visit-count bound over T, plus a first term from the bucket regret, and the indicator covers the early epochs before the partition stabilizes.

I'm checking the bucket-splitting behavior next: pure buckets can be left alone since their H_B term is zero, so only mixed buckets need counting in the epoch bound. Then I'm pinning down the L° threshold, the smallest epoch length where the gamma margin overtakes the square-root confidence term.

I'm settling on the threshold L° as the smallest epoch length where the margin γL beats the square-root confidence term, and I'm pulling out its rough order in terms of D₀, γ, and δ. I'm also noting that the Freedman-style radius might allow D₀² to be swapped for a smaller sum, which I'll leave for later. Last, I'm defining k₀ as the first epoch whose length reaches L°, since the threshold condition holds monotonically from there on.

Now I'm checking the threshold: if the first epoch already reaches L°, the partition can stabilize immediately, and otherwise the epoch just before the threshold is under 2L°, so the total time stays under 4L°. I'm confirming that against the simulation numbers, where gap=1 gives L°=97021 and the observed stopping time of 65535 falls well below the bound. I'm also noting that the example game with margin ε gives the same 1/ε² scaling as the lower bound, so the 1/γ² dependence looks necessary.

I'm checking whether the lower-bound example game meets the (G_γ) condition, and it does, since the root player's own choice gives a margin of ε for every opponent strategy. Because pure buckets are never split on the good event, the game where both actions are preferred shows the lower bound holds with probability at least 1−δ up to the stated time. I'm also starting to weigh how restrictive (G_γ) is, since it requires counterfactual reach bounded below against every opponent strategy.

Now I'm looking at when the opponent's choices don't affect the reach to an infoset, like those before their first move, and noting that a dominant action there would hold against every continuation. That makes the condition narrow, since poker-style infosets that need mixed strategies fall outside it. I'm also considering a weaker version that quantifies only over profiles lifted from refinements of the initial partition, which still works because the proof only uses those profiles.

Now I'm working through the trajectory version of the margin condition, where the inequality has to hold per iteration along the realized run rather than only as an epoch average. I'm also weighing the candidate that H_B is at least γL whenever two members carry different labels.

I'm now writing up the claim that splitting happens exactly when a bucket is inconsistent, using the Lemma 9 margin with η = 2ε, and I'm bounding the split epochs and the non-split epochs separately.

Now I'm checking whether the claim that a consistent epoch can't be followed by an inconsistent one actually holds. Nothing I've derived rules that out, and I can't quickly build a counterexample either, so that step looks unsupported for now.

Now I'm going back over the U1 review, checking the step where the three cases are handled, and I'm also considering whether the definition of Δ_I holds up when strategies are lifted from an imperfect-recall setting.

I'm going to check the bound numerically by running random games with random bucket partitions and random strategy trajectories, testing whether each infoset's regret quantities stay within the Δ_I M_I limits.

I'm setting up a randomized check of the per-infoset bounds: Kuhn poker with random strategy sequences, plus a small random two-player game with three actions and private signals, to cover the cases where the maximum regret is negative.



---
Checks all pass with the max ratio at 1.0, so that's tight. Next I'm weighing how to handle the reservoir side of task 4, the visit-proportional sampling, and whether I can offer a concrete scheme for the pure-ASWISS case. I'm leaning toward giving the theorem under known inclusion probabilities and flagging the reservoir issues specifically, with a two-phase approach as one feasible option.

I'm working through how reservoir sampling by visit count would pick members, but I can't recover each picked member's epoch-(k−1) visit count, so that route doesn't give the inclusion probability I'd need. Hash-based uniform sampling would need the size of the set to be known, which isn't true for the rest bucket, so I'll flag that. Members never visited in epoch k−1 would be left out, so the theorem should assume every member has a nonzero inclusion probability.

I'm setting the sampling bounds aside for now: the per-bucket confidence level gets a union correction over buckets and epochs, and the certificate will then be combined into one NashConv bound across the sampled buckets. I also want to note the sample-split versus union question. On the numbers, with 16 samples the certificate comes out to roughly 0.37 times the weighted sum of gaps, so the gain over the simpler bound is modest, at most around 2.7 times.

Now I'm writing up the answer in Korean, organized into conclusion, precise statement, proof or counterexample, gaps, and next steps. I'm keeping each claim labeled with whether it's proven or flagged.

I'm now planning the write-up for the sampling part of task 4: I need to state the bounds I'd use, say exactly what must be assumed about each member's inclusion probability, and flag the points I can't resolve yet, in Korean with each claim marked as proven or flagged.

I'm drafting the write-up now, working out how to lay out the sections and keep the proofs concise.

Now I'm checking the results from task 1: the first bound holds, the second bound holds, and the third holds once its conditions are stated, though it turns out to be vacuous in the equal-gap case.

I'm now checking the bounds I can sharpen from the earlier results: a tighter version of the first bound in terms of the per-member capped terms, and an example where that tighter bound is attained. I also need to fix an error in my draft of the sampling bound, where the claimed gain disappears once the counts are added up, so I'll set up the write-up around what actually holds.

Now I'm writing out the proofs for the remaining claims. For the first bound, I'm showing that the total gap is at most the sum of the per-action terms minus the largest one, using the fact that a minimum is at most an average. For the game example, I'm setting up a single-player tree where the player chooses among the k options at the root, each leading to an information set.

Now I'm setting up the single-player example: the root is a chance-free decision with k options, each leading to an information set I_j with k actions, where choosing the matching action pays Δ. Under uniform play every regret for the matching action comes out to Δ(1−1/k), and the bucket's regret sums to zero, so the uniform policy stays put and the bucket's term H_B works out to LΔ(k−1).

Now I'm working through the two-player check: I'm setting the first iteration with uniform play, where the regrets for the first information set come out to half of Δ₁ and the second to half of Δ₂, so the policy starts shifting toward the higher-payoff action.

Now I'm checking the remaining part of the bucket bound: I'm computing the regret terms for both information sets under this policy, and they come to Δ₁/2 and (L−½)Δ₂, with the root's regret balancing against the bucket's.

Now I'm working through the remaining proof for the symmetric game: with the two information sets mirrored, the regret sums to zero for any policy, so the policy stays at one half and the regret for the first set is Lε/2.

Now I'm working through the epoch-one split condition for the two-player example: each information set gets labeled once its regret exceeds the confidence radius, which happens only when the number of decisions passes roughly 8·ln(1/δ_d)/ε². Until that point the average strategy keeps NashConv near ε/2 and no bucket gets split.

Now I'm working through the remaining proofs, starting with the symmetric game case. Since the two information sets mirror each other, the regret sums to zero for any policy, so the policy stays at one half and each regret comes to Lε/2.

Now I'm listing the remaining gaps: the Λ value for the mini-study still needs computing, the reservoir case isn't covered by this task, and the general-game version of the bound is still open.

Now I'm checking the numbers for the Kuhn example: the summed epsilon bounds range from about 125,700 under Azuma down to 1,348 actual, and I'm comparing the per-bucket H, U1 and U4 values for the exact epoch.

I'm now checking the bucket ('P1','c') value, which drops to zero at epoch five because the opponent's check probability goes to zero, and that looks consistent. Next I'm settling on how to name the visited-infoset count so it doesn't clash with the Λ notation, and then I'll start the Korean write-up with short sentences and only a couple of tables.

Now I'm drafting the conclusion section of the answer, which should lead with the verdict and the key numerical results. I'm also settling on notation to avoid clashes: a new count for visited information sets, a log term for the time-dependent bound, and a constant for e/(e−1) instead of the κ already used elsewhere.

Now I'm working through the remaining statements: the bound on the reservoir-side regret and the tight example where it holds with equality. The claimed sampling gain doesn't survive once the counts are added up, so I'm dropping it.

I'm working through the remaining caveats: the Bretagnolle–Huber and Freedman citations are from memory and need checking, and the Ville step is standard. I'm also confirming that the U4 check holds across all epochs and buckets at once, even for random interval endpoints.

Now I'm writing up the member-sampling assumptions for the reservoir case: each member gets drawn independently with a fixed, known inclusion probability at the start of the interval, and I track its tilde regret through the whole interval without that tracking feeding back into learning.

Now I'm writing up the member-sampling assumptions for the bound, and then I'll lay out the numerical results before the caveats.

