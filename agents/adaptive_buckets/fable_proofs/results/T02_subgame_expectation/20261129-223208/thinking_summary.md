

---
I'm planning a Korean proof document that will be checked numerically with Python, so I'll first work out the mathematics. The setup is a root chance move that picks a sub-game j with positive probability, after which both players know which G_j is being played and all information sets stay inside that single sub-game. Next I'm starting on the NashConv decomposition for part S1.1.

I'm checking the NashConv decomposition for the sum over sub-games. Since each player's strategy space splits into a product over the G_j, the maximum of the separable sum equals the sum of the maxima, which needs only w_j ≥ 0. I'm also noting that zero-sum is what matters for the lemma, not for the decomposition itself.

I'm checking that the bucketed regret-matching updates in G scale exactly like those in G_j. Since both the cumulative regrets and the instantaneous regrets pick up the factor w_j, the positive-part update and the normalised strategy come out the same as in the sub-game.

I'm checking that the bucketed regret-matching updates carry over, since the normalised strategy only depends on the positive part of Q, which scales by w_j just like the regrets do. The uniform fallback for zero Q^+ is also scale-invariant. I'll note that this holds exactly in real arithmetic but only up to roundoff in floating point, so I'll check that numerically. Finally, the average strategies match too, because the self-reach probabilities exclude chance.

I'm checking that the epoch schedule lines up as well: under full traversal every sub-game is visited on every iteration, so the iteration count in G matches the count in each G_j. The gating condition is different, though, because it sums the bucket quantities over all of G, and that sum comes out as a weighted total of the per-sub-game values.

I'm now seeing that the gate in method G sums bucket quantities over all of G, so its timing couples the sub-games: a gate that uses a single global threshold would make G_j's trajectory depend on the others. That breaks the claim that the epoch schedule can simply be global, at least for the gated method. I'll look at whether a per-sub-game gate, scaled by w_j, restores the exact match with each G_j run on its own.

I'm checking the split rule next: the labels come from the argmax of the scaled regrets, which doesn't change under a positive factor, so the same decisions follow in each sub-game. I also need to confirm that with a deterministic epoch schedule, a split in one sub-game leaves the others alone, so the trajectories still decouple.

I'm checking the Hoeffding threshold next: its width Δ_I depends only on the payoff range of the subtree, which is not scaled by w_j, so it's the same in G as in G_j. That means the Hoeffding test doesn't scale like the normal one does, and I need to see how that affects the claim that the split decisions match.

I'm checking the Hoeffding threshold in the gated variant, where the width depends on the subtree's payoff range, which isn't scaled by w_j. Under the global scaling that would make the test stricter in G by a factor of 1/w_j, so I'm considering replacing that range with w_j times itself to restore the match with each G_j run on its own.

I'm working through a bound on the chance-reach mass of an information set, c(I) = Σ_{h∈I} π_c(h), and checking whether the opponent-reach term π_{-i}(I) is bounded by it. Since π_{-i}(I) is a sub-sum of that mass, the inequality holds, but I'm not yet sure whether c(I) itself stays at or below 1.

I'm considering that using the full Hoeffding scale w_j Δ_I is both invariant and still a valid bound under full traversal. Under chance sampling, though, the sampled regret is only bounded by Δ_I, not w_j Δ_I, so the threshold would need a different treatment in that setting.

I'm working through the Hoeffding threshold in the gated variant, checking whether δ_d and the visit-count term stay consistent across the separate sub-game runs. The N_A dependence in the analysis epsilon and the η margin for method A don't scale the same way, since both N_A and Δ_I differ between G and G_j, so they won't be invariant.

I'm checking the Bernstein test too: its first term scales with w_j, which is fine, but the second term carries Δ_I unscaled, so it breaks the match. Scaling Δ_I by w_j should fix both the Hoeffding and Bernstein cases. Sets with zero opponent reach give a zero regret and an empty label, which is consistent.

I'm now looking at external sampling, where each iteration draws a single chance outcome j at the root with probability w_j, so a traversal only ever visits one sub-game G_j.

I'm working out how external sampling changes things: each iteration draws one chance outcome j at the root, so G_j only gets updated on iterations where that j is drawn. That makes the sampled regrets unscaled, and the effect is more of a time change than a scale change.

I'm checking the external sampling case, where the two traversers share one root chance draw, so in each iteration G_j only gets updated when the drawn outcome is j. Under that shared-sample assumption, the state of G_j's bucket tables after t global iterations should match a standalone ES-CFR run on G_j after however many iterations drew j, and I'll need to confirm this holds only if the two traversals don't sample independently.

I'm working through external sampling in the per-sub-game setting: conditional on the root draws, each G_j's bucket tables should evolve like a standalone ES-CFR run on G_j, driven by the randomness from only those iterations where j was drawn.

I'm working out the external sampling case in the per-sub-game setting: conditional on the root draws, each G_j's bucket tables should evolve like a standalone ES-CFR run, with decision times mapped to each sub-game's own local iteration count, which differs across sub-games.

Under external sampling the sampled regrets aren't rescaled by w_j, so the tests can't be checked the same way as under full traversal. For the normal test, the interval sums in G just equal the local sums over the sub-game's own epoch, so it matches exactly. I still need to check what the Hoeffding test does with its visit-count n.

Under external sampling the Hoeffding and Bernstein thresholds are already local, since they use the visit count n and Δ_I directly, so scaling Δ_I by w_j would actually break the match there. The fix I planned only applies under full traversal, which means the correction differs between the two regimes.

Under external sampling, the Hoeffding and Bernstein thresholds already work on local quantities like the visit count and Δ_I, so scaling Δ_I by w_j would actually break the match there. The correction I had planned only fits full traversal, so the fix has to differ between the two regimes.

I'm now checking what external sampling does to the Hoeffding and Bernstein thresholds, since they use the visit count rather than the sub-game's total weight. The key point is that the ES regret inputs aren't scaled by w_j, so the fix that works under full traversal doesn't carry over, and I still need to confirm what the Lemma 4 radius does here.

I'm now asking whether the equivalence of the two runs still holds if both traversals share a root draw. It does, provided the decision schedule depends only on the root sequence and the split rule uses only local data: then each sub-game's trajectory is independent across j and matches standalone ES on G_j with a time-changed schedule. I still need to check what happens if each traversal draws its root independently.

I'm checking whether the decoupling across sub-games still holds when each traverser draws its own root sample. Each sub-game's state only depends on its own updates, so conditional on both root sequences the local processes are independent across j. Locally, though, each sub-game sees asynchronous updates rather than a standalone simultaneous run, and since Lemma 1 already holds for G, that doesn't threaten G's guarantees.

Next I'm working through the S2 setup, where the weights are w_j = 1/n and the split set S collects the sub-games that got divided at some decision. The expected change in error then scales with how many sub-games split, so I'm checking whether the conditional mean of Y_j given j∈S really equals μ.

I'm checking whether the expectation formula survives conditioning on both j∈S and |S|=s. By linearity, it only gives s·μ/n if the conditional mean of Y_j given those two events is μ, and merely knowing E[Y_j | j∈S] = μ is not enough to guarantee that.

I'm testing whether a counterexample works: with n=2 and a shared fair coin Z, the conditional mean of Y_j given j∈S can stay negative while the expected error change given |S|=2 comes out positive. That would show the s·μ/n formula needs E[Y_j | j∈S, |S|=s] = μ, not just the unconditional-on-s version.

I'm checking whether a counterexample works with two games: take y = −5 on the branch where only one game splits, so each game's conditional mean given membership is −1, yet the expected error change given two splits comes out +1. That means the formula s·μ/n needs the conditional mean given both j∈S and |S|=s to equal μ, not just the mean given j∈S. I still need to see whether independence across sub-games rules this out.

I'm seeing that the unconditional expectation works out with linearity alone: summing over games gives μ times the expected number of splits, divided by n. The conditional version, given the exact split count, needs the conditional mean of each game's error change to stay μ, which independence across games would guarantee.

Now I'm checking how the sum of the sub-game errors concentrates when conditioned on the split set S of size s. Each Y_j for j in S is independent with mean μ and lies in an interval of width 4Δ, so I'm looking at how the scaled average ΔErr_G = (1/n)·Σ Y_j deviates from its mean.

I'm checking the tail bound on the sum of the sub-game errors, using a Hoeffding-style estimate with the range width of 4Δ. I still need to confirm that each |Y_j| is really at most 2Δ, since that bound sets the constant.

I'm bounding each sub-game's error change more tightly: since NashConv in a zero-sum game is at most Δ rather than 2Δ, each Y_j lies in [−Δ, Δ]. That narrows the range to width 2Δ and improves the Hoeffding exponent to exp(−sμ²/(2Δ²)), a factor of 4 better.

I'm checking the zero-sum bound: NashConv is at most the payoff range Δ, not 2Δ, so the Hoeffding exponent improves to sμ²/(2Δ²), with the constant 8 still valid as a weaker bound.

I'm now applying Hoeffding to the weighted sum, with each game's error change bounded and centered at its mean, so the exponent comes out in terms of the effective number of splits rather than their raw count.

I'm now checking whether the weighted Hoeffding bound holds with the effective sample size (Σ_S w_j)²/Σ_S w_j², and whether the expectation μΣ_{j∈S} w_j needs conditioning on the set S rather than just its size. Since the budgets and so the error distributions depend on each w_j, the means may differ across sub-games, so I'm asking whether an upper bound μ_j ≤ μ is enough, and how the per-game ranges Δ_j enter through Σ w_j²Δ_j².

I'm working out what the decoupling argument needs: each sub-game's trajectory depends only on its own data (G_j and its training randomness), so whether a sub-game splits and its pre/post partitions are functions of G_j and w_j. Whether the split rule is scale-invariant doesn't actually matter for that, since the trajectory decouples for a fixed partition either way.

I'm settling on what the decoupling needs: each sub-game's split decision and its pre/post partitions depend only on that game and its weight, so the trajectory restricted to G_j is a fixed function of G_j. With equal weights 1/n, that function is the same for every j, which gives the i.i.d. structure, while scale-invariance of the split rule matters for matching standalone small-game experiments and for unequal weights.

I'm checking that conditioning on the exact set S = A leaves the Y_j for j in A independent, each with the law of Y_1 given membership. Dividing the joint probability by P(S = A) gives a product of per-game conditional probabilities, so the independence holds. Conditioning on just |S| = s then averages this over all sets of size s.

I'm seeing that the per-game independence carries over to the selected set: conditioning on the exact split set just leaves each selected game's error change with its membership-conditional law, and averaging over sets of size s keeps the Hoeffding bound valid. But selection still matters for how μ gets defined, since it has to be the mean conditional on a game actually being split, not the mean over all games.

I'm now looking at selection bias in μ: the measured mean has to be taken under the same split rule and decision timing used for selection, otherwise it describes a different quantity. I'm also checking the gated case, where the decision time depends on all games at once, so the events j∈S are no longer independent across games.

I'm checking whether the Hoeffding bound still holds when each sub-game's budget depends on the shared root draws, since that makes the games' error changes non-identically distributed. If the conditional mean stays at most μ for every local budget schedule, the bound survives; otherwise μ would have to depend on the budget.

Now I'm considering the Expedited Sampling case: I'd condition on the root draw sequence, then assume the conditional mean of each game's error change stays at most μ for essentially every such sequence. The Hoeffding bound is then uniform, so integrating out the sequence still gives the same tail estimate for a fixed split count. I'm also noting that if the global threshold uses a total that depends on every game's size, the games become coupled, though that is a minor point.

I'm now checking whether the conditioning on the exact split set S=A, rather than on j∈S alone, still preserves the bound. I'm also noting that if game sizes vary, a global margin like the Lemma 9 label η_I couples the games, so I'd use fixed constants there. Any global split budget would couple them too, so the statement only holds as written under per-game selection.

I'm now checking the case where selection is not independent across games. With two games, I want a shared variable Z that makes the conditional mean of each selected game's error change positive even though each game alone looks negative. I'll verify this with a small enumeration in Python before deciding whether a concrete game example is worth building or an abstract probability example is enough.

I'm going to check whether a concrete numerical example can show that refining the partition can increase the fixed-budget NashConv, which would mean μ < 0 is a real assumption rather than a given. I'll try random bucket games, run RM+ for T iterations on both the coarse and refined versions, and compare.

Now I'm checking the monotonicity of the error definition under refinement: a finer partition allows a larger set of lifted profiles, so the minimum over that set can only be lower or equal. I'm also confirming the minimum is attained, since NashConv is continuous in the behavioural strategies over a compact set, so Y_j is never positive and the error change is deterministically nonpositive.

Now I'm checking the fixed-budget error definition next, and I'm noting that the Err* quantity splits cleanly across games because the lifted-profile set is a product and NashConv is separable.

I'm working out how the fixed-budget error behaves under the full bucket RM+ traversal: for a fixed partition and game, it's a deterministic function of the partition, the game, and the iteration count, and it splits across sub-games because the trajectory and averaged strategy are identical. With expedited sampling the error becomes random, so I'd either take its expectation over the training randomness or fold that randomness into the game's data, and the local budget then becomes a binomial count rather than the full T.

I'm now checking the fixed-budget error under expedited sampling, where the local budget is a binomial count, so the decomposition only holds after conditioning on the root sequence and time-changing the budget. For the in-run error at successive epochs, I'm looking at whether a sub-game that isn't split keeps the same error from one epoch to the next.

I'm now weighing the in-run case, where the error is measured at successive epochs: an unsplit game's error still shifts between epochs because training keeps going, so S2 as stated fails for that comparison. One way out is a paired counterfactual, where each sub-game's change is measured as two fresh runs with the same budget, which makes unsplit games contribute exactly zero. That does not match what the algorithm actually does, though, so I'm checking what the algorithm does instead.

I'm weighing a second option for the in-run case: compare the run that splits at decision k with the run that doesn't, using the same seed, and measure both at the next epoch. Under full traversal the unsplit game's trajectory doesn't depend on the other games' splits, so its difference should be exactly zero, which would make the statement hold as written.

I'm settling on the paired-comparison reading: the split has to be measured against the same budget run without the split. I'll note that the fresh-restart option makes unsplit games contribute zero, while the continued option tracks the algorithm more closely but needs a stated rule for initializing the children.

I'm weighing how selection bias enters the first option, since Y_j is conditioned on j∈S while the selection itself runs on in-run data, even though the fresh-run error is still a function of G_j alone. I'm also noting that if the error is random under expedited sampling, selecting on high observed error could bias the measured change, so I'll need to account for regression to the mean.

Now I'm setting up Part 4, the trunk case, where decisions are made in a shared trunk before public chance leads to separate subgames, with information sets kept inside each subgame.

I'm now splitting the NashConv sum for the trunk case: the terms for decisions in the shared trunk go into one piece, and the terms inside each subgame's information sets go into a separate piece for each subgame x.

I'm now setting up the subtree decomposition for S3: I'll define each subgame G_x as a chance-driven start over its roots, weighted by the full-profile reach, but I notice the counterfactual regret for a player's information set depends on the opponent's reach rather than that full reach, so the weighting needs care before the sum splits cleanly.

I'm now working out the trunk case by splitting the performance difference between the shared decisions and each subtree, and checking whether switching to the best response in the trunk first and then in the subtrees gives a clean telescoping sum.

I'm splitting the NashConv sum into trunk terms and subtree terms, and now I'm applying a hybrid comparison where the trunk switches to the best response first and the subtrees switch afterward. The second step then telescopes into per-subtree performance-difference terms, and the first step is what remains to be worked out.

I'm now setting up the subtree term for player i in subgame x, where each root history is weighted by the opponent's reach and the best response's own reach. Next I'm defining the normalized subgame G_x^σ, with chance choosing a root in proportion to the full-profile reach, and I'm starting to write the NashConv of that subgame as a sum of per-player best-response gains.

I'm comparing the weight on each root history in the trunk term, which is the best responder's trunk reach times the opponent's reach, with the weight in the normalized subgame, which uses the full-profile reach of the current strategy. These two weights differ, both in total mass per subgame and in how they spread over private states whenever player i's trunk actions depend on their private information.

I'm defining a reweighted subgame for player i in subtree x, where each root history is weighted by the best responder's trunk reach times the opponent's reach. I'm noting that the best-response gap in that subgame is an upper bound on the subtree term, with equality when the best response is optimal within the subtree under those weights.

I'm working out the trunk case where player i's trunk reach is constant across the roots of a subtree, since then the reach weights don't split by private state. I'm checking whether that constancy makes the weight on each root collapse to a single value.

I'm working out the constant-reach special case, where player i's trunk reach is the same for every root in subtree x. Then the weight on each root factors into a constant times the opponent's reach, so the subtree term reduces to a scaled gap in a subgame whose root distribution is given by the opponent's reach alone.

I'm working out the constant-reach case, where the opponent's trunk reach is also constant over the roots of subgame x. Then the ratio π_{-i}^σ(h)/π_{-i}^σ(x) reduces to the chance ratio π_c(h)/π_c(x), so the subgame's root distribution no longer depends on σ and the per-subgame gap term can be written out explicitly.

Bounding the subtree term: since the best responder's trunk reach is at most 1, each subgame contributes at most its weight times its opponent-side reach, which itself is at most the chance mass of that subgame. That gives a bound by a weighted sum of subgame NashConvs, but the weights π_c(x) across subgames need not sum to 1, so the total cannot simply be read off as a single NashConv.

I'm bounding the subtree contributions: each player's weight on subgame x is the probability that the opponent side and the best responder's own trunk reach together reach x, and I'm writing T_sub as a sum over players and subgames of those weights times each subgame's gap.

I'm comparing the two expressions: the best responder's distribution over public states ω_i versus the profile's own distribution π^σ, and I'm noting that the gap between them is exactly the coupling effect that makes the subtree term differ from the weighted NashConv.

I'm splitting the subtree term by trunk action sequence a and public chance outcome c, so the best responder's weight on each subgame becomes ω_i(a) times p(c|a). That gives a sum over players, trunk sequences and chance outcomes of those weights times each subgame's gap, with the weights set by the best responder rather than fixed in advance.

I'm bounding the subtree term by splitting it into an outer weight on trunk sequences, which the best responder chooses adversarially, and an inner sum over public chance outcomes that is a fixed-weight average like the earlier case. Taking the max over trunk sequences then gives an upper bound on each player's subtree gap.

I'm now checking a lower bound: if player i follows σ_i in the trunk and best responds in each subtree, the total NashConv is at least the weighted sum of subtree NashConvs. That gives a sandwich where the left side is the profile's own weighted subgame NashConv, bounded above by the full NashConv expressed as the trunk term plus the best-responder-weighted subtree gaps.

The trunk term is the gain player i gets from deviating only in the trunk, with subtree continuations fixed at their values under σ, so it depends on the subtree strategies only through those values. Since β_i is the global best response rather than the best trunk-only deviation, this term is at most the trunk-only nashconv, which is what I want to bound next.

I'm noting that the trunk term can be negative, since the best responder's trunk moves may do badly against the current continuations and still pay off against its own. That lets me bound the trunk part by the NashConv of a reduced trunk game where each subtree is replaced by a leaf with its value under σ. The subtree part then becomes a sum over players of expectations of subgame gaps under the best responder's distribution over public states.

I'm checking whether CFR decouples under bucket abstraction, and it doesn't: the subtree's regret weights π_{-i}^{σ_t}(x) change over iterations as the opponent's trunk strategy changes, so RM+ doesn't reduce to a constant scaling, which breaks the S1.3 step. The coupling also runs the other way, since the trunk's regrets depend on the subtree's current values. Under external sampling the visit frequencies to each subgame depend on the trunk strategy, so the same coupling appears there.

I'm seeing that the first part of the argument holds: within each trunk sequence the chance-weighted average over subgames is fixed-weight, but the outer weights depend on the best responder and so can't be averaged the same way. The real obstacle is that all subtrees sharing a trunk sequence a get regrets scaled by the same time-varying opponent reach π_{-i}^{σ_t}(a), so their trajectories aren't independent.

I'm weighing whether conditioning on the trunk trajectory gives independent subtrees, and it doesn't, since that trajectory is itself a function of all the subtrees. A frozen trunk might break the dependence, so I'm considering that as a way forward.

I'm noting that if the trunk strategies are held fixed rather than learning, the trunk acts like chance, so the weights stop changing over time and the setup reduces to the fixed-weight case, where the NashConv decomposition holds exactly within that restricted game.

I'm working through the general case where private information sits in the trunk: the subgame root distribution then depends on the best responder's trunk policy, since that policy decides which private states reach each subgame. So the subgame term can't be written as a fixed multiple of one subgame's NashConv.

I'm bounding the root-level term for player i by a sum over their information states at the subgame roots, where the best responder's reach is fixed on each state. Each bracket compares the best responder's value against the profile's own value at that state, and since the best responder can only gain, every bracket is nonnegative.

I'm working out why the trunk-level term can't be bounded like a subgame gap: each subgame's root is weighted by the player's own reach, which the best responder can make as large as 1 while the profile's reach is tiny. That mismatch between the two weightings means no constant-ratio bound holds.

I'm working through a counterexample: if σ_i never reaches a private state J inside subgame x, then the subgame's NashConv can't see what happens at J's descendants, yet the best responder can go there. So bounding the full-game term by a constant times the subgame's own NashConv fails. This is the known issue that subgame exploitability under the profile's beliefs doesn't control full-game exploitability, which is what safe subgame solving addresses.

I'm writing out the decomposition identity for the trunk and subtree terms, defining a per-subgame gap quantity g_i(J) as a best-response value minus the profile's value at each root information state.

I'm writing up the decomposition identity for the trunk and subtree terms, using each root information state's counterfactual best-response gain. I'm now turning to the special case where no private information sits in the trunk reach.

I'm now fixing the precise setup for the general trunk case: a family of public states, each with a root set, where every history sits either in the trunk or under exactly one subgame root.

I'm defining each player's root information states by grouping subgame roots that share the same player-i sequence, since the best responder's reach depends only on that sequence. Then I'm checking whether the best responder's values decompose over those groups, which hinges on perfect recall keeping each player's information sets from crossing the trunk prefix.

I'm checking that the best responder's reach is constant across histories in an information set, and that the roots of each subgame split cleanly along player i's trunk sequence. The trunk part of each player's sequence should be the same for every history in a given information set, which is what lets the decomposition group roots by their trunk prefix.

I'm checking that the best responder's choices inside each root information state J don't depend on anything outside it, so the total gain splits into one counterfactual term per J. The identity then follows: the trunk-reach weight times each J's gain, with the gain zero wherever the opponent's reach vanishes.

I'm checking that the best responder's gain at each root information state J is exactly what the identity needs: when the best responder reaches J with probability 1, any deviation under J would raise its payoff, so its policy there must be optimal and the bracket equals G_i(J). Then I'm expanding the sum over player i's information sets by grouping them under their root states, so the trunk reach weights can be pulled out in front of each inner sum.

I'm going to check the S3 decomposition numerically on a small trunk game, where player 1 picks a trunk action that player 2 observes, followed by public chance and a matrix game.

I'm setting up a small trunk game to test the decomposition numerically: player 1 picks L or R, and with L the profile is already optimal in that subgame, so I'm checking how the trunk and subtree terms add up against the full NashConv.

I'm checking the single-player counterexample: the trunk-regret term comes out zero, and the σ-weighted subtree term is zero too, yet the full-game NashConv is 1, so the candidate bound fails and the correct weights have to be the ω_i ones. I'll verify this by hand first and then write a small code check on a random instance.

I'm now sketching a numerical check for S1 using a Bayesian matrix game: chance draws a private type for each player, each player picks an action knowing only their own type, and payoffs depend on both types and both actions. Each player's information sets are then just their types, which gives me a way to form nontrivial buckets by partitioning the types.

I'm sketching a numerical check for the trunk-level bound using a one-shot Bayesian matrix game, where each player acts once on a private type and the opponent responds without seeing it. Each player's information sets are then just their types, so the per-type regret and exact best-response values can be computed directly.

I'm now sketching a generic small extensive-form game implementation, with nodes typed as chance, player, or terminal and infosets tracked by id. I want it to handle counterfactual values, exact best responses, and sequence-form averaging, so I can test the bucketing on Kuhn-style variants and a composite game with root chance.

Now I'm setting up a composite test: a root chance draw over three Kuhn-style games with different bet sizes and payoffs, with infoset ids prefixed by game index, so I can check that the NashConv of the combined game equals the weighted sum of the per-game values.

I'm now planning to check the bucketed regret trajectories numerically, comparing each rescaled composite game against its component games. The plan is to confirm that the composite NashConv equals the weighted sum of the component values, and that the regret and average-strategy quantities scale by the root weight.

I'm now planning a split-rule check: running the epoch method with doubling epochs and the label test under a normal test, Hoeffding with the infoset's own range, Hoeffding with the range fixed by the root weight, and Bernstein. I expect the normal and fixed-Hoeffding variants to keep the same partitions in the composite game as in each standalone game, while the plain Hoeffding and Bernstein variants may not.

I'm checking whether the Hoeffding test with the unfixed range actually separates from the fixed-range version, which needs a case where the standalone regret sum clears the threshold but the root-weighted one doesn't. I'm also keeping the empirical Bernstein constant as written in the document and moving on to the Kuhn-style variants where that kind of case should show up.

I'm now setting up a simulation for ES, where the sampled traversal is driven by a shared root draw so that the composite game and each standalone game see the same internal randomness. The check is whether local time in each component matches what the standalone run produces.

I'm setting up the composite test so the ES draws are driven by a shared root sampling stream, with each traversal seeded per iteration so the standalone runs replay the same randomness. I'm also planning to check that the Q tables agree exactly at the matching local times, and to track the local budget each component gets.

I'm now going to simulate ES on the composite game by drawing the root sub-game from a shared stream and then running the traversal inside that sub-game with a per-iteration RNG. That way each standalone run can replay the same internal randomness. I also want to check the error definition directly, by seeing whether the in-run error of the unsplit game changes between epochs.

I'm looking for a case where a partition refinement makes the fixed-budget error worse, and I'll check it numerically in the Kuhn variants. The NashConv minimum over bucketed profiles is nonconvex, so I'm skipping that numerical check and relying on the short proof instead. For the Hoeffding constant, I'm planning a simulation with a two-point variable taking values ±2Δ and comparing the exact tail probability against the bound.

I'm now building the S3 check on a trunk game: Player 1 picks a root action, a public chance move selects the sub-game, and each sub-game is a Kuhn variant. I want to verify numerically that NashConv equals the trunk term plus the weighted per-infoset gaps for random strategy profiles.

I'm now writing the trunk-level check for S3, where the root action and the public chance draw both feed into the composite game. I'll set up the best-response value for the trunk mover and verify the decomposition of NashConv into the trunk term plus the weighted per-infoset gaps.

Next I'm checking the reversed-commitment case, where the composite game's regret should follow the standalone one, and working out whether the rewritten trajectories diverge once the time-varying weights enter.

I'm noting that alternating updates keep the invariance, since the argument runs subgame by subgame, and the same holds for discounted variants like DCFR and linear CFR. Pruning thresholds, RM+ floors, and numerical cutoffs on Q are not homogeneous, so they would break the scaling.

I'm now writing the formal statement of the root-chance setup: weights w_j summing to one, information sets confined to a single sub-game, and buckets that stay within one sub-game. From there I'm working through the NashConv decomposition for arbitrary behavioural profiles, and checking that the regret and bucket quantities scale by the root weight w_j.

I'm now checking the splitting step: if the split rule depends only on scale-invariant statistics of each bucket's members, the composite and standalone partitions should match epoch by epoch. I'm also working through the child-bucket case, where both games restart from zero at the same time, to see whether the scaled trajectories keep lining up.

I'm now working through the formal statement for the fixed-budget version of S2: with n small games and equal weights, each game contributes a random indicator and a bounded error term, and I'm writing out the averaged error difference across the games.

I'm now stating the statistical bounds for the fixed-budget error: first the linear expectation when each game's conditional mean is μ, which doesn't need independence, then the conditional-on-size version, which does. For the concentration part I'll assume independence and bounded differences, so that a Hoeffding-type tail bound applies to the sign of the averaged error change.

I'm now stating the concentration bounds for the weighted sum: with |Y_j| ≤ 2Δ and a negative conditional mean, a Hoeffding-type tail gives an exponential bound in the number of selected games, and the zero-sum NashConv case, where the range is Δ, gives a sharper version of the same bound. I'm also noting that the result extends to the weighted case and that it only becomes useful once the selected set is large enough.

I'm checking the remaining point about the concentration bound: when the selected set is empty the error change is zero, so the bound is trivially one. I'm also noting that the split decisions for each game depend only on that game's own history, so each decision's per-game contributions are still functions of that game alone, and a union bound covers the finitely many decisions. Next I'm starting to write out a minimal two-game counterexample where a shared random variable makes the two error changes dependent.

I'm checking the small two-game example numerically: the conditional mean of the error change given that game 1 is selected comes out to −1, and the conditional expectation given both games are selected is +1, which already breaks the sign pattern the concentration bound would predict. I'm also verifying the unconditional expectation of the error change against μ times the expected selected fraction.

I'm checking a possible mechanism where a global gate triggers splits together when the error is high, but that doesn't clearly follow yet, so I'll frame it as a possibility rather than a claim. A firmer example of selection bias comes from an expert-selection rule that is shared across games, which would make the per-game selections negatively dependent. The key point is that the measured mean has to be conditioned on selection under that same rule.

I'm now asking whether the fixed-budget error definition still works under ES, with the error being a random variable over the run's randomness. I'm considering defining it as an expectation over that randomness, and noting that the in-run splits would then depend on the realized draws, which can still be handled by treating each game's outcome as a function of its own data. I also want to check whether the composite fixed-budget error equals the weighted sum of the per-game errors.

I'm checking that the full-traversal identity holds, so the composite error equals the weighted sum of the per-game errors. That gives the first option, where each game's error change is weighted by w_j and the total change is exactly the sum over the selected games. I'm also setting up a second option, where each decision is evaluated on paired runs: one with the split and one with it suppressed, both measured at the end.

Next I'm writing out the per-game effects for the split decisions, where each game's change is weighted by its root weight and the total is the sum over the selected games. I'm also setting up the code for a generic extensive-form game representation, with nodes, information sets, and chance probabilities.

Still writing the counterfactual value code for the traversal...

Still writing the best-response computation...

Still writing the best-response and bucket CFR code...

Still writing the Kuhn variant builder...

Setting up the Kuhn variants with different bet sizes and deck sizes, plus a random-payoff tree for the pathology search.

I'm now defining the split rule for each bucket at the end of an epoch: buckets with at least two members get split when their members have differing best-response labels, with fresh regret tables for the children while unsplit buckets keep theirs. The threshold test picks the action with the largest interval regret sum and labels it only when that sum clears a normal-based or Hoeffding-based bound.

Now I'm working out the confidence bounds for the bucket split test: a Bernstein-style bound that uses the sample variance of the interval regrets, alongside the Hoeffding and fixed-scale variants. Each bound takes the payoff range of the subtree below the infoset as its scale.

I'm checking how the fixed and unfixed scales compare when the bounds are applied to each subgame. The main risk is rounding at exact ties, such as a zero interval sum against a zero threshold, so I'll run the comparison and see whether any mismatches appear.

I'm now reasoning about using powers-of-two weights, like 0.5 and 0.25, so that scaling by each game's weight stays exact in floating point. The idea is that the weight multiplies through the chance reach, and the sums, products and square roots then scale without rounding, so the threshold comparisons can't drift apart between the composite and standalone runs.

I'm working out the Fraction-based version of the trajectory check, since the RM+ strategies stay rational and I only need the square root for the tests. I'm keeping the code in pure Python so it runs unchanged over floats or Fractions, and a short run of 12 iterations should be fast enough.

I'm working out the size of the rational arithmetic: each iteration's regret r_t multiplies up to three strategy probabilities, so the fractions grow roughly threefold per step. I'll keep the exact Fraction check to about eight iterations and use power-of-two floats for the long runs.

Now I'm setting up the external-sampling traversal, where the traverser's branches each sample chance and opponent moves on the fly, and then computing the sampled counterfactual values and regrets.

Still writing the external-sampling traversal and the regret accumulation...

I'm checking the trunk decomposition next: the root decision a picks between two branches, and the chance move c follows with probability p(c|a). For each subgame I'll compare the best-response value against the strategy's payoff, and then verify that the trunk deviation term equals the weighted difference in payoffs under random strategy profiles.

I'm checking the NashConv identity by comparing the trunk term and the subgame gap terms against the total. I also want a second route through Lemma 7 that splits the trunk infoset from the subtree infosets, using the best-response strategies, the reach probabilities under them, and the counterfactual regrets.

Next I'm writing the trunk-game check, comparing the subtree strategies against their standalone runs, and then searching random typed games for a partition that breaks the budget bound.

Now I'm thinking about a small empirical check on random games: fitting the epoch method with the normal test, and seeing whether the average effect of splitting is negative, since that would be a useful pointer for the next steps.

Still writing the experiment code for the typed games...

Still writing the typed-game builder with the betting tree and the Kuhn payoffs...

Still writing the counterfactual traversal code...

Still writing the best-response and regret code...

Still writing the best-response code, now computing each information set's best action from the weighted values of its children...

Still writing the learner class and the epoch-splitting loop...

Still writing the Learner class and the bucket-split test...

Now I'm working out the Bernstein-style threshold, where the variance estimate takes the sample second moment minus the squared mean over n, and the bound picks up a scale term on top of the square root.

I'm now sketching the epoch schedule: starting at 16 iterations and doubling, with the total capped near 130k, since the split threshold grows with the epoch length and the per-iteration cost on the composite game is small enough to make that feasible.



---
The zero sigma difference and NashConv of 1.0333 look suspicious to me. The coarse bucketing may be making the game degenerate, with strategies collapsing to pure constant actions. I'll try a finer partition, keeping cards 0 and 1 together and card 2 separate, and print some sigma values to see whether the result is less trivial.

The RM+ run lands on the same NashConv as RM, which makes me think the game itself is degenerate and not just the algorithms. Let me look into that.



---
The mid partition makes the floating-point runs diverge, with a maximum sigma difference of 1.0 at weights (.5, .3, .2). My guess is that the trajectories hit a point where Q + r is essentially zero, so tiny rounding errors of around 1e-17 get amplified into a different branch of the projection.

I suspect the divergence is rounding, since exact zeros in the projection could make tiny errors flip branches. To test that, I'll run with power-of-two weights like (0.5, 0.25, 0.25), which should give bitwise-identical results, and compare a Fraction run with the mid partition over a few iterations to find where the divergence first appears.



---
The weights here are (0.5, 0.25, 0.25), so the NC result differs from the (0.5, 0.3, 0.2) case, as expected. The first divergence shows up at t=1 in game 1: in exact arithmetic the regret for one bucket is zero, but the float computation yields a tiny nonzero value, which pushes the strategy to [1, 0] where the standalone run has [0.5, 0.5].

I'm checking whether the float divergence at t=1 is the only source of the difference, and it looks like it is: the exact-zero regret in one bucket becomes a tiny nonzero value under rounding, flipping the strategy from [0.5, 0.5] to [1, 0]. For generic random payoff games, where exact zeros don't arise, the float trajectories should stay close for longer, so that would be a cleaner check with non-dyadic weights.

I'm going to check the float-versus-exact question with random payoff games and non-dyadic weights, since the exact-zero cancellations in the Kuhn setup are what cause the jump. Next I'll run the epoch-split tests with both dyadic weights for clean bitwise comparisons and the (0.5, 0.3, 0.2) weights on random games, comparing each epoch's partition against the standalone run.



---
Checking the coarse partition: each subgame gets four buckets, counting the histories for each player. The earlier figure of twelve was for the other game, G. The normal-form result checks out, the Hoeffding and Bernstein versions fail as written, and the fixed variant holds. The coarse-partition runs show zero mixed information sets, so those trajectories are pure strategies, which is fine.

Next I'm checking the ES variant: both runs share one root draw per iteration, and each subgame's traversal accumulates bucket-level regret before updating. The claim to verify is that Q values match bitwise for the buckets of each subgame at time T, along with the visit count.

I'm now setting up the error-definition checks: first, an epoch run on the Kuhn game to see whether a subgame's bucket count changes between consecutive epochs. Then I'll run a search over random 3-action payoff games to look for a case where splitting a partition increases the error.

Next I'm setting up the numerics for the error-definition checks and the bound: computing the cost per game, then running the Hoeffding constant check with an exact binomial two-point case, a counterexample enumeration, and a NashConv bound check on random profiles in Kuhn games.

I'm checking the Hoeffding bound against an exact two-point case: the sum's tail probability is a binomial tail, and it matches the standard exp(−2s(1/2−q)²) form. I'll verify that numerically over a grid, then test whether the tighter exponent holds when the range is [−Δ, Δ] instead of [−2Δ, 2Δ].





---
I'm checking the Q update in the ES step: I add to Q directly and clip only after both traversals, but the strategy used was computed at the start, so the update is simultaneous and fine. Each traverser also samples its own deal from the same rng in sequence, which I'm treating as acceptable. Now I'm looking at the max P/bound value of 0.74 and trying to pin down which state it occurs at.

I'm checking that the bound on the max P value of 0.74 holds at this state, which it does. Next I'm moving on to the error definition numerics and S3.



---
I'm checking the unsplit game's error changes across epochs, which show the error still moving in-run. Next I'm looking at the split games, where about 20% show a positive Y under the fresh-run definition, and the max of +0.34 at Δ ≤ 2 looks real. With μ around −0.109 and Δ near 2, the term sμ²/(8Δ²) comes out to s·0.

I'm working out the Bernstein version of the bound, since the Hoeffding constant looks loose here. Using the variance estimate sd ≈ 0.144 gives an exponent of about 0.287·s, which needs far fewer samples, around s ≈ 10. I'll note this as the next step and write out the standard Bernstein form.



---
Checking whether P0's subtree buckets decouple, since its own trunk action isn't part of the chance-only π_{-0} that scales their regrets.

The trunk owner's buckets get a constant weight, so they decouple, but P1's buckets are scaled by the trunk strategy, which changes over time. With coarse buckets the strategies are pure and the trajectories happen to match, but if the trunk plays an action with probability zero, P1's regrets freeze and would diverge from the standalone run. I'll rerun with a mid or full partition so the strategies are mixed, since the weight for each player's buckets depends only on the opponent's trunk reach.



---
Confirming the two strategies do differ, since the trunk mover's subtree infosets depend on the opponent's strategy. Next I'm checking the theory behind the S1(a) proof, starting from the NashConv definition as a sum over players of best-response gain.

Now I'm working through the NashConv decomposition for the S1(a) proof: each player's best-response gain splits into a sum over the sub-games j with root-chance weights w_j, since the variables separate once both players know j (G2). The argument also holds for general-sum games, but it would break if one player didn't know j, because the information sets would then cross. Next I'm checking S1(b), where reach probabilities and the related quantities all scale by w_j, so the argmax labels stay the same.

Now I'm checking the S1(d) split, and I'm planning to define a local decision statistic for each member, built from its interval data. I also want to note that the second bound in U1 doesn't scale by w_j, which suggests an improved U_Δ of Σ_j w_j U_Δ(P^j), since each M_I is at most w_j L.

I'm checking the Hoeffding case: its threshold θ = Δ_I·sqrt(2n·ln(1/δ_d)) doesn't scale with w_j, so the label rule isn't invariant there the way it is for the normal threshold, where θ scales with w and the test stays equivalent.

I'm working out how to make the Hoeffding threshold scale correctly: replacing Δ_I with a homogeneous bound c_I = Δ_I · π̄_I, where π̄_I is the maximum opponent reach. That quantity scales with the subgame weight on its own, so the label rule stays invariant without singling out w_j.

Now I'm checking the Hoeffding and Bernstein thresholds: the first term still scales correctly, but the second doesn't, so the same fix applies. I'm also confirming that the decision index δ_d stays the same in both games when the schedule matches. Then I'm looking at the margin in Lemma 9, which is only invariant if η is homogeneous, and η_I depends on Δ_I and N_A, so I'd scale Δ_I by w_j and hold N_A fixed.

Under the ES scheme with a shared root draw, the per-member statistics stay unchanged, so the Δ_I → w_jΔ_I rescaling shouldn't be applied there. What does break under ES is the decision timing, since the local epoch lengths N_j differ, and any threshold that uses the global |W| rather than the per-member visit count.

Now I'm setting up the ES statement: I'll assume the root outcome is drawn once per iteration and shared by both traversals, the internal randomness follows standalone ES on the drawn sub-game, and decisions happen at fixed global times using only each member's local data.

Now I'm verifying the proof that the per-member statistics still decompose under the ES scheme, and how the shared root draw feeds each sub-game's traversal.

Now I'm writing out the per-bucket decomposition for the ES case: the product form gives independence across sub-games, and decisions at global times depend only on each sub-game's local state. The main differences are that no w_j factor appears in the sampled regrets, and the local epoch lengths become random through a binomial clock, so I shouldn't apply the Δ_I → w_jΔ_I rescaling there.

I'm finishing the ES argument: the local epoch lengths differ across sub-games and are only conditionally independent given the root draws. I'm also noting that a rare sub-game with small weight may get zero visits, so it produces no splits, which is fine. Next I'm starting the S2 statement, setting up the probability space over the sub-games.

Now I'm setting up the S2 statement in terms of independent sub-game pieces, where each one contributes a weighted error term and a selection indicator.

Now I'm stating the three claims about the expected error change: under the mean assumption the expectation is μ times the weighted selection probability, the conditional version on a fixed set A gives μ times the sum of weights in A, and a Hoeffding-style bound controls how likely a non-improving outcome is.

Now I'm checking the Hoeffding-style bound for the conditional case: the selected set A has to be split into independent pieces, so the conditional probability factors over the members of A.

Now I'm applying the conditional independence lemma: under the event that exactly the set A is selected, the Y_j for j in A are independent, each with the conditional law and a mean at most μ. Then I'm bounding the sum of the weighted deviations with Hoeffding to control how often the total error change comes out non-negative.

Now I'm checking the conditional Hoeffding bound for the case where a fixed set of sub-games is selected, since each weighted error term has a known mean and bounded width. I'm also noting that the claim that all of these hold depends on the full traversal, simultaneous updates, and a split rule that only uses each bucket's own member data.

Now I'm checking the ES case with the shared root draw: conditional on the sequence of root outcomes, the same Hoeffding bound holds for the weighted error change, and the expectation bound has to be required to hold for almost every such sequence, which then carries over to the unconditional statement. I'm also treating the remaining claim (v) as the last piece to pin down.

Now I'm working through the selection-bias example: the forced-split mean can be negative while the mean among games where the rule actually fires is positive, so the experiment measuring μ has to use the same rule and decision timing.

I'm now reading the selection-bias point: a rule can look harmful on average over all games yet fire only on the cases where it helps, so μ has to be measured under the same split rule and decision timing. I'm also checking that conditioning on the number of splits doesn't introduce bias once the independence conditions hold, and I'll start writing out the error definition for Part 3.

Now I'm defining the best-bucket-profile error, Err*, as the minimum NashConv over the profiles allowed by the partition. It's monotone and decomposes, and it's zero on singletons. With that choice, each Y_j is non-positive, so the error can't increase and the probability of a strict increase is zero.

Now I'm checking the fixed-budget error for the decomposition: the per-bucket errors add up to the total, and I've confirmed that numerically. For games outside the selected set the change is zero, and the bounded-difference conditions still hold through the locality argument. I'm also noting that the change can be positive in some games, so the error definition matters here.

Now I'm comparing the two error definitions, where the in-run version drifts because training keeps going. The fixed-budget paired comparison, with the same budget before and after the partition, is the judgment I'm settling on.

Now I'm settling the two error definitions: the fresh fixed-budget version and the continued paired version, where both give zero change for unsplit games under S1. For the continued version, a child restarts at zero, so the short-term effect of a split can raise the error even when the long-term effect is negative, which means the budget T matters.

Next I'm setting up S3 with a precise definition of the trunk histories and the subtree roots.

Now I'm setting up the S3 decomposition over the subtrees: each player's best-response gain is split by which subtree and which sequence class it falls in, with every class gain kept non-negative.

Now I'm checking whether the trunk term T_trunk is bounded by the NashConv of the trunk game, where each root is replaced by a terminal with payoff u^h(σ), since that bound decides whether the decomposition holds.

Now I'm stating the S3.2 claim: if every root in a subtree shares the same player-i sequence, the subtree's game with the chance distribution renormalized over its roots is fixed regardless of the trunk strategy, and I'm setting up its proof.

Now I'm working out the S3 decomposition: the NashConv splits into the trunk term plus, for each subtree, a weighted gap term that depends only on that subtree's own game, scaled by the trunk-side reach probabilities.

Now I'm working out the lower bound on NashConv: deviating within each subtree's game should give a gain of at least the weighted NashConv of that subtree's game, summed over subtrees.

Now I'm working out the upper bound: the NashConv of the trunk game plus a weighted sum of the subtree gaps, where each subtree's weight is the probability of reaching it under the profile. With the (a,c) structure, those weights factor into a reach probability for the trunk branch a times the conditional chance probability of c, so the inner term is a fixed-weight average over the subtree gaps.

I'm checking whether the subtree term can be bounded by a weighted sum of subtree NashConvs. The weights have to depend on the best response rather than on σ alone, so a bound using σ's reach probabilities fails, and I'm looking at a σ-free alternative where each weight is at most the chance probability of the subtree.

Now I'm writing out the decomposition of NashConv into the trunk term plus the per-subtree weighted gaps, and I'm working on how to group the coupling term so that its two parts each have a clear sign.

Now I'm looking at where the S3 argument stalls: the weights on each subtree's gap depend on the best response, so a bound in terms of the profile's own reach probabilities doesn't hold. I'm also noting that the time-varying weights break the scaling invariance that RM+ relies on.

Now I'm looking at where the argument breaks: the subtree weights depend on the opponent's strategy, so the error isn't a fixed-weight average, and the trajectories are coupled, so the local-error conditions H1 and H2 fail. I'm checking the special case where the trunk is frozen, which makes the trunk nodes chance and lets S1 apply exactly with reach probabilities taken from the fixed trunk strategy.

Now I'm considering a general-case approach: bound the error by taking the worst trunk policy, then applying the S2 argument to each trunk action separately, though the trajectories are coupled so this isn't a clean independent union bound.

Now I'm checking the ES variant of the S1 argument, where the claim that the weights scale uniformly breaks down because the visit-based tests already keep updates local, so I'm flagging that line as an error.

Now I'm checking the proof's claims against the examples: the bound on the sub-game term, the conditional expectation in the S2 step, and whether the constant in the exponent is too loose given that the zero-sum NashConv is at most Δ.

Now I'm going through the last few points on the doc's S2 argument: it never defines Δ, so I'll take it as the payoff range of the small game. I'm also noting that the claim about the last sentence only holds for a partition-only error, not an in-run one. The ES point about the visit-count condition needs shared root draws and local-time rescaling to hold, and unconditional independence fails under multinomial sampling. Finally, the floating-point equality only holds in exact arithmetic or with dyadic weights, since RM+ is discontinuous at zero positive regret.

Now I'm going through the remaining gaps: the note about a "빈틈" (gap) in the proof, and whether the claim that zero-sum NashConv is bounded by Δ holds, with the error and Y terms confined to [0,Δ] and [−Δ,Δ]. I'm also keeping the constraint w_j > 0 explicit, since a zero weight would stop that subgame from updating at all.

Now I'm settling on the answer's format: it will be in Korean with sections for the conclusion, the precise statement, and the proof or counterexample. I'm also keeping the claim about the gate honest: the global gate makes each subgame's decision time depend on all the others, so the local-error condition H1 can't be shown to hold, but I won't claim it actually fails. For the ES case, unconditional independence across subgames doesn't hold under multinomial sampling, though conditioning on the visit counts restores it.

I'm now wrapping up: deciding to export the verification scripts as a deliverable so the checks can be rerun.

Now I'm settling on names for the results and wrapping up the scripts: I'll keep the existing file names so the imports still work, and add a short README to the export.

Now I'm writing up the concrete example to cite: a root chance node choosing among three small Kuhn-style games, with 40 information sets in total. I'm checking the decomposition numerically on random strategy profiles, and the NashConv identity holds to about 4e-16, so the weighted sum matches.

Now I'm checking the float comparisons: with weights like (1/2, 1/4, 1/4) and RM+ the trajectories match bit for bit, and the NashConv totals agree with the weighted sum, but with (0.5, 0.3, 0.2) and the mid partition the iterates split at the second iteration.

Now I'm checking the float explanation directly: I'll print the Q value for that bucket in the big game and in the standalone subgame after the first iteration, to see whether the exact zero is turning into a rounding-sized positive number.



---
I've confirmed that the exact value of Q is 0, and that using floats in G produces an error of about 6.9e-18. Next I'm outlining the final answer: the conclusion first, then the precise statements with assumptions marked, followed by the proof or counterexample, and finally the gaps I couldn't verify and what to fix in the attached document.

I'm now going over the outline's remaining sections: the three statements S1 through S3, the conditions where each holds, and the counterexamples I still need to check.

I'm now going through the assumptions for the lemma S1: the root chance choosing each information set with positive weight, perfect recall within a single information set, buckets staying inside one information set, and the learning and judging setup with exact arithmetic.

I'm checking the rest of the lemma's parts: scaling the game by w_j scales the regrets and the argmax stays the same, and the fixed partition gives the same strategies with Q scaled by w_j. For the judging rule, the label argmax and normalization are unchanged under constant scaling, while the Hoeffding threshold is not and the Bernstein first term is but the second is not, so those need fixing.

I'm now checking the last pieces of the lemma: the argmax and the normalization are unchanged under scaling, but the Hoeffding threshold is not, so I need to change Δ_I to w_jΔ_I for that rule. I'm also laying out a table of each judging rule's value in G, whether it stays invariant, and the fix needed.

Next I'm checking the Bernstein rule: its first term scales with w_j, but the second term doesn't, so the fix is to scale Δ_I in that second term as well. The margin-based label set uses Δ_I and N_A too, so it needs the same fix, with N_A treated as a constant.

I'm now writing out the proofs: the induction for S1(c) and S1(d), the factorization for S1(e), and the cases for S2 and the error definitions. I also still need to note the floating-point caveat, the ES sampling issue, and the method G gate in the gaps section.

I'm checking the remaining uncertainties: the Sum-of-differences estimate that the average payoff is negative, with numbers from 300 random games, and that the Hoeffding bound would need thousands of samples to hold. I'm also noting that S3 is still open, and that the references to Hoeffding and the abstraction-pathology paper are in the document, while the subgame-solving citation still needs its bibliographic details. Finally, I'm deciding how to flag the alternating-update version of the induction, which I've argued for but not yet checked numerically.

I'm noting that the alternating-update and linear-average versions should follow from the same induction, though I haven't checked them numerically. For the Bernstein bound, the sample standard deviation is about 0.144 with mean around −0.109, so the exponent comes out to roughly s·0.0119 divided by a variance-plus-range term near 0.19.

I'm checking the Bernstein exponent now: with the sample variance and range involved, it comes out to about 0.06s, compared with roughly 0.0015s under Hoeffding, so the variance-aware bound is dramatically tighter in this experiment. I'll note these as rough figures from the numbers, and I'll refer to the checking scripts in the s1_s2_checks/ folder.

I'm checking the Kuhn 3-card game with bet size 1, using a z=2 test and starting at L_0=16 with doubling epochs. The NashConv of the epoch averages falls from about 0.017 to 0.002 and stops splitting after epoch 4. For the Hoeffding version with weights (1/2, 1/4, 1/4), I'm comparing how many buckets G_1 gets inside the full game against how many it gets alone, and those counts diverge in the later epochs.

I'm checking the remaining Bernstein figures and the Hoeffding mismatch counts, and they hold up for the corrected version across all 11 epochs. I'll write S3 next, keeping it short and precise, and add the one-line improvement to the U1 bound for large games.

