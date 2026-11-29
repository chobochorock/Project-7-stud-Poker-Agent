

---
I'm going to check Proposition 1 and its proof, verify the example in 1.1, and look at the Blackwell version of Theorem 3 along with the related literature. Before running any computations, I want to think through the proposition itself: a finite perfect-recall game with a partition of information sets, and whether a bucket-constant behavior strategy exists with nonpositive regret for every bucket and action.

Now I'm working through the definitions: the regret term is the opponent-reach-weighted difference between the action's conditional value and the strategy's average value at the information set, and I'm checking that it stays polynomial in σ. Then I'm confirming the orthogonality identity, where the weighted sum of regrets over a bucket splits into the sum over its information sets.

I'm checking the orthogonality step: the weighted regrets across a bucket sum to zero per history, since the baseline uses the same strategy, and that holds whether or not the abstraction is absent-minded. I also want to confirm that the action labels can be matched across the bucket's members, which the setup already assumes.

I'm now checking the fixed-point argument for the Nash map: with a positive regret normalizer s, a strategy that puts weight on an action forces that action's positive regret, and so the weighted regret sum has to come out to zero.

I'm confirming the orthogonality step again: the weighted regrets over the positive-weight actions give a strictly positive sum, which contradicts the identity that makes it zero. I also want to check whether the proof actually needs the original game to have perfect recall, since the abstraction itself may be imperfect.

I'm going through the remaining points: the proof never really uses perfect recall of the original game, since the regret definition and the orthogonality identity hold per history even with absent-mindedness. I also note that the argument doesn't need two players or zero-sum payoffs, so it extends to n-player general-sum games, as the doc says in 1.1.

I'm checking that the baseline term, written as the sum over information sets of the counterfactual value under the strategy, makes the per-bucket identity hold. Under perfect recall, each information set's value decomposes over its first actions, so the difference vanishes term by term.

I'm weighing the two ways to define a counterfactual value at a bucket when absent-mindedness is present: deviating at just one node and then following the strategy, versus deviating at every visit. The doc takes the first reading, which fits the original game's information sets, and that keeps the example consistent with perfect recall. Now I'm setting up the three-crossing example with continuation probability p and its payoffs, starting with the value of passing all the way through.

Now I'm working through the three-crossing example's values: the continuation value at the last crossing is p, and at the middle one it works out to p² + 4 − 4p, with the first crossing's value matching the overall payoff formula.

I'm checking the regret values at the three crossings, which simplify to a common factor of (1−p) times a quadratic, p² − 3p + 1, and that quadratic gives the sign of the exit regret. Its roots in [0,1] are (3−√5)/2 ≈ 0.382, which is where the sign of the example's regret changes.

I'm checking the value at the interior point: the sign condition forces S(p)=0, so the unique candidate is the root p*, and substituting p² = 3p−1 gives u(p*) = 1. Next I'm looking at the maximum of u, where the derivative factors as (3p−2)(p−2), so the critical point sits at p = 2/3.

I'm confirming the exact value (2/3)(4/3)² = 32/27 and that the claim about irrational-only fixed points checks out. Then I'm weighing whether a minimax or LP-duality style argument could establish Proposition 1: those tools hold over any ordered field, including the rationals, but the proposition fails over ℚ. So the proof must use something beyond ordered-field axioms, since the equilibrium point p* is algebraic and only lives in a real-closed setting.

I'm noting that the intermediate value theorem for polynomials, which only needs real-closed field axioms, is enough here, so the claim that the proof needs full completeness is too strong. Since the statement is first-order for a fixed game shape, Tarski transfer would carry it to any real-closed field. I also want to check whether Blackwell approachability, which is an asymptotic statement about averages, still gives the distance going to zero over the rationals even though a limit point may not exist.

I'm weighing whether Blackwell-style dynamics could still get to a solution of Proposition 1: average profiles might be approximate equilibria for every ε, and compactness could then give an exact one. The irrationality argument doesn't rule that out, since the approximation steps never need the limit to be rational, so the real obstacle is that averaging profiles doesn't preserve regret.

I'm checking whether a Blackwell-style argument with a compactness limit could get around the irrationality obstacle, since an averaged sequence over the rationals might still converge to an irrational point. The irrationality point only rules out finite LP-duality arguments, not time-average ones, so I'd soften the claim that the proposition can't be replaced.

I'm checking whether bucket-level regret matching settles the question, since each bucket's cumulative regret stays small even with absent-mindedness, though that alone doesn't make any single profile low-regret. Running the three-crossing example, the regrets flip sign around p*, so I'm guessing the dynamics push p toward the equilibrium point in the one-dimensional case.

I'm flagging that calling the claim that the proof can't be replaced "[증명]" is too strong; it's really a heuristic about proof methods. What I can actually establish is that over the ordered field ℚ the statement fails, so no argument using only ordered-field axioms like LP duality could work, but a limit of a dynamics isn't ruled out by that. I also note that Nash's theorem is the special case with the identity partition, so Proposition 1 would imply n-player general-sum existence.

I'm weighing whether Proposition 1 could be equivalent to a Brouwer-type fixed-point result in the two-player zero-sum case with absent-minded buckets, in the way single-player imperfect-recall complexity results have been studied.

I'm now checking whether the literature has a solution concept that matches Proposition 1, where counterfactual regret is taken to be zero without weighting by the player's own reach probabilities. The IJCAI 2024 work on imperfect-recall equilibria uses own-reach weighting, so it's not an obvious match.

I'm bringing up the literature on imperfect-recall games: Gibson et al. (ICML 2012) on well-formed and skew well-formed games, Kroer and Sandholm (EC 2016) on CRSWF games, and Waugh et al. (SARA 2009). As far as I recall, none of them state Proposition 1 or address existence of fixed points.

I'm also recalling the multiselves approach from Piccione and Rubinstein, where consistent beliefs weight nodes by reach probabilities that include the player's own. Proposition 1 only weights each node by the opponent's reach, and I'm checking whether the absent-minded bucket structure under path separation makes that difference disappear.

I'm working out how the bucket agent's payoff differs from the player's own payoff, since each member's own-reach probabilities can differ under A1. That makes this the "third stationary concept" rather than the standard agent-form equilibrium, which only exists cleanly without absentmindedness.

I'm checking whether the "[증명]" label on the claim that the proof can't be replaced is too strong, and I'm confirming the two-player zero-sum Lemma 7 assumptions. Next I'm looking at whether the bullet saying the error is "정확히" bounded by the hidden regret is an overstatement, since it's really only an upper bound.

I'm checking the remaining wording in the proof: step 2 treats r^σ(B,a) as a polynomial in σ over the product of bucket simplices, with the other buckets included, and the domain covers both players' buckets with chance fixed. Step 3's point about σ(B) being multiplied again when a bucket recurs still holds.

I'm checking whether the bucket requirement for the same action set holds across the member information sets, which looks fine. Proposition 1 seems to hold for any finite extensive game and any number of players, not just two-player zero-sum. I also want to confirm that the existence statement in B3 can be replaced with this one, since it gives the same kind of profile without the path-separation assumption.

Checking the gradient now: differentiating the ex-ante payoff with respect to p gives 3p² − 8p + 4, which matches the derivative I had before. So the maximizer at p = 2/3 isn't the Proposition 1 point, and KKT on the ex-ante objective doesn't produce it either.

Next I'm checking the two-player zero-sum framing: the opponent can be a dummy with no decisions and payoff −u, so the "zero payoff" phrasing in my notes is slightly off. Then I'm turning to the Blackwell version of Theorem 3, starting with the claim that the original game G has perfect recall, so the folk-theorem and regret decomposition should bound T·NashConv(σ̄) by the potential term plus the sum of bucket regrets.

Now I'm checking how the regret bound for the averaged strategy works: the bucket regret sum controls the NashConv of the mixed output, and that mixture is over iterations rather than one bucket table. Next I'm looking at the O(√T) rate for bucket regret matching under exact, simultaneously updated regrets.

Now I'm working through a small counterexample to show that the hidden regret isn't subadditive across members: two members with one action each, regrets that flip sign between two rounds, so each round's hidden regret is zero while the cumulative hidden regret comes out to 2.

Checking the two-action version of the counterexample: with only one action a coordinate's regret is identically zero, so I need at least two actions per member, and the reach-weighted regrets flipping sign between rounds is what produces the nonzero cumulative hidden regret.

I'm working the counterexample with two actions per member, using a mixed strategy of one half on each action. With that setup, the first member's regrets come out to (2, −2) and the second's to (−2, 2), so the cumulative hidden regret is 4 even though each round alone contributes nothing.

Next I'm checking whether the two-action version of the counterexample still shows the gap when the conditional advantages match across members. With reach weights of 2 and a small ε, I get regrets of (2, −2) for one member and (−2, 2) for the other, so the cumulative hidden regret reaches 4 even though each round contributes nothing. I'm not yet sure this pattern can show up in an actual bucket-RM run, so for now I'm treating it as an upper-bound counterexample rather than a NashConv one.

Next I'm working through the proportional-reach case for members in the same cell: if each member's opponent-reach is a fixed constant times a common per-round weight, the cumulative reach-weighted regret factors into that constant times a shared weighted sum, which is what the bucket bound needs.

I'm working out the proportional-reach case in the Lipschitz argument: if a member has zero reach weight, its regret is zero and it can simply be dropped, and I still need a reference member with positive reach to anchor the Lipschitz comparison.

Now I'm checking the averaging step: the Lipschitz bound on the normalized payoff gives the per-member regret bound, and multiplying back by the total reach keeps the inequality valid. Next I'm confirming that each player's info sets sharing a parent sequence can't lie on the same play path, so the reach sum per player is at most the number of sequences.

Now I'm checking the claim that the event of reaching each history with parent sequence s is mutually exclusive, since two such histories can't be prefixes of each other. That would make the opponent-reach probabilities over those info sets sum to at most 1.

I'm confirming that the histories with a given parent sequence are pairwise incomparable, so their opponent-reach probabilities sum to at most 1 per sequence, and counting the parent sequences gives the |Σ_i| bound for step 4 of Theorem 3. The remaining question is the main subtle point I was heading toward.

I'm now turning to the main open question for the Blackwell version: what σ̄ actually is. It's the sequence-form average of the lifted strategies in G, taken info set by info set, and the output is a mixture over the iterations. The remaining piece is checking that ρ^T/T goes to zero, which requires the bucket regret matching to hold.

I'm now checking the regret bound for bucket regret matching: the key step is bounding the bucket regret term using a square-root rate in T, where the gradient norm comes from summing reach probabilities over the info sets in each bucket.

Now I'm checking the averaging argument for the Blackwell version of Theorem 3, and I want to see whether Lemma 1's folk-theorem and CFR decomposition actually carry over to this setting without a hidden gap.

I'm now checking the bound from Zinkevich's Theorem 3, which splits the total regret into a sum of immediate counterfactual regrets over info sets, and I'm confirming it holds for any sequence of behavior strategies in a perfect-recall game, including the lifted ones.

I'm confirming that the proportional-reach assumption makes the Lipschitz comparison hold: wherever a member's reach is zero the regret term vanishes, so only the reference member's positive reach matters, and the remaining concern is whether the Lipschitz condition still applies at the times when some members' reach is zero.

Next I'm checking the cell-specific case: if two members share a public history and their private cards are independent, the opponent-reach for each member factors into a private-card term times a public-action term, so the proportional-reach assumption should hold exactly there.

I'm checking the independence case for a member's info set: the opponent-reach sums to c_I times a weight that depends only on the public history, since the private hand factors out. I still need to keep in mind that public chance events and any later private cards could break that factorization, and that the opponent's strategy has to be included in the sum.

I'm checking whether the opponent-reach term really depends only on the opponent's own information and the public history, so the bucket strategy doesn't need to track anything else. That holds in general, but the public-history case is where it breaks, since reach weights differ across histories in the same bucket. I'm also wondering whether the proportional-reach and Lipschitz assumptions are consistent enough to be non-vacuous, and whether the averaged strategy matches the bucket-constant profile from Theorem 3.

I'm checking that the proportional-reach assumption holds in every cell B at every round, for both players, and that B is a cell of the partition the bucket CFR runs on. Then I want to confirm that the Lipschitz condition on the reach-normalized payoff is consistent with lifting, since members of the same cell share the same σ_t(I).

I'm checking whether the assumption is actually needed: I'd like to see if a bounded-ratio version, without exact proportional reach, could still give a bound, with an extra error term controlled by the deviation from proportionality. That would be a possible next step rather than something I need to prove now.

I'm now checking the other claims in section 1.1, starting with the two-player zero-sum case: in the sequence form the payoff is bilinear, so averaged strategy pairs form an ε-equilibrium, and taking the limit gives existence of equilibrium via minimax. That limit step needs compactness, which holds here. I also want to note a tension: the approachability route to minimax seems to rely on a limit, while the LP route doesn't, so the irrationality argument rules out purely ordered-field proofs but not this one.

I'm going to simulate the bucket regret matching dynamics on this 1D example to see whether the current strategy converges to the equilibrium p*. The time-average regret bounds already guarantee convergence of the averages, so the open question is whether the last iterate itself settles down.

I'm checking the nonuniqueness of the example's equilibrium point, including the endpoints. I also want to see whether the bucket regret matching iterate itself settles on p*, since the averages are guaranteed to converge but the last iterate is not. Then I'll look at the normal-form case as a special instance of Proposition 1, where the sequence-form regret reduces to the usual payoff difference.

I'm now checking the bibliographic details for Bubelis's 1979 result on equilibria in finite games, which I believe shows that algebraic numbers can arise as equilibrium probabilities in three-player games. I'm not sure of the arXiv reference for the irradical-probabilities paper, so I'll mark that citation as unverified.

I'm checking the classic examples now: Nash's 1951 three-player poker game is the usual citation for an irrational equilibrium, though I'm working from memory and will mark it that way. I'm also noting Hart and Mas-Colell's 2003 result that uncoupled dynamics don't lead to Nash equilibrium, and that it is stated for deterministic continuous-time dynamics.

Next I'm going through the citations in this last stretch: McLennan and Tourky's "From Imitation Games to Kakutani" working paper and the 2010 GEB follow-up on imitation games and computation, both from memory. Then the imperfect-recall counterexample by Wichardt (2008), Lanctot et al. (2012) on no-regret learning there, Hart and Schmeidler (1989) on correlated equilibria, and Koller and Megiddo (1992), which I'm still checking for its NP-hardness result.

I'm now looking at the literature on Proposition 1, starting with Tewolde, Oesterheld, Conitzer, and Goldberg's 2023 IJCAI paper on single-player imperfect-recall games. Their equilibria are KKT points of the ex-ante utility, and they weight by visit frequencies, so their setup differs from Proposition 1's. On the example, I'd need to check which stationary points of u(p) survive at the endpoints, since p=0 has positive derivative.

I'm checking the Tewolde et al. 2024 multi-player paper on imperfect-recall games, where Nash equilibria may fail to exist and the paper compares EDT and CDT equilibrium concepts; I'll mark the bibliographic details as unverified. I'm also noting Lambert, Marple, and Shoham's 2019 GEB paper on equilibria under imperfect recall.

I'm looking at how the bucket argument relates to the Lanctot et al. and Kroer and Sandholm regret bounds for imperfect-recall abstractions, and whether a zero counterfactual-regret bucket profile is something those papers actually establish.

Now I'm checking the perfect-recall version of the point: a Nash equilibrium that is also counterfactually optimal at every information set the opponent can reach, which I'd compare to the counterfactual best response in Burch, Johanson, and Bowling (2014). Existence of such a profile looks straightforward via backward induction or the Nash map, but I haven't verified that part yet.

I'm trying to work out whether the Gale–Nikaido–Debreu-style lemma covers the regret field here: if the field is continuous and its inner product with the strategy is zero on the product of simplices, a point with nonpositive regret should exist, so the novelty claim doesn't hold up.

I'm now connecting the proposition to the Gale–Nikaido–Debreu lemma: a continuous field satisfying Walras' law on a product of simplices has a point where it is nonpositive, which is essentially what Proposition 1 requires. I'm marking the specific bibliographic details as unverified, and I'm also noting that the equivalent Hartman–Stampacchia variational inequality formulation is the same idea.

Now I'm checking the Hartman–Stampacchia route: Proposition 1 amounts to a variational inequality over the product of simplices, which has a solution for continuous maps on compact convex sets. I'll also run a quick numerical check on random small games with absent-minded buckets, looking for a point where the bucket regrets are all nonpositive.

Next I'm writing code to generate random small games with partitions, checking the orthogonality of the bucket regrets at random strategies and searching numerically for a point with nonpositive regret. I'll also run the specific example in sympy, check the Theorem 3 step-4 bound on the opponent's reach sums, and simulate bucket regret matching on the driver example.

I'm now checking whether Proposition 1's fixed point survives the case where A1 fails, since the regret formulas still go through there. The "none" label is covered because ψ includes 0, so the sum is zero exactly when every bucket regret is nonpositive. Combined with the orthogonality, that means regret is zero on the support of each strategy. I still need to decide whether that fixed point is necessarily a stationary point of the bucket dynamics.

I'm checking whether the bucket regret fixed point is stationary under regret matching: if the strategy stays at σ*, the cumulative regret only goes more negative off the support and stays unchanged on it, so that works. I also wonder whether there is a simpler proof than Brouwer, but I don't think one is needed, since the example already shows the equilibrium is irrational.

I'm checking whether the Blackwell-style argument can deliver the exact result, and noting that its separating-hyperplane and averaging steps work over any ordered field, but the conclusion it yields is only asymptotic. Getting an exact fixed point from it would require passing to a limit, which is why Blackwell's approach doesn't directly settle the question.

I'm weighing whether the example really rules out an LP-style proof: the conclusion of a Blackwell-type argument is about time averages, and turning that into a single profile would need linearity, which the irrational fixed point here breaks. So the "can't replace it" claim is a statement about proof techniques, not something I've established. I'd label the example as a verified fact and the broader impossibility as only a sketch. I also want to check whether bucket regret matching actually converges to the Proposition 1 point in the driver example, since that would show the example blocks LP arguments but not the dynamics.

I'm going to simulate the bucket regret-matching dynamics on the driver example to see whether the strategy actually converges to the Proposition 1 point, since that would show the example blocks LP-style proofs without blocking the dynamics. The update is Q_C and Q_E driven by the sign of the regret, with p moving toward p* when S is positive, and I expect the regret vector to shrink as p approaches p*.

I'm checking the bucket regret identity: the weighted sum over actions equals the sum over information sets in the bucket of the action-value minus the state-value, which holds because perfect recall makes the reach-weighted value decomposition exact.

I'm checking the absent-minded case too: if the same information set shows up twice on one path, the regret formula still holds as a sum over the histories in the set, though the document assumes perfect recall anyway. Next I want to run some computations: a sympy check of the example's polynomials, roots, and derivatives, plus random small games with absent-minded partitions to test the orthogonality exactly and search numerically for a nonpositive-regret point.

Next I'm planning a synthetic test of the Blackwell-version bound H_B^T ≤ 2LδΣΣπ, with random Lipschitz functions over features in [0,1] standing in for the ĝ_t values, and I'll also check the Σ_I π_{-i}(I) ≤ |Σ_i| inequality and the maximum ratio across random games. The plan is to see whether the bound holds without the proportional-reach assumption, which would show whether that assumption is doing real work.

I'm now thinking about a concrete check of the Blackwell-version bound without the proportional-reach assumption, using a simple two-action example to see whether it actually fails. I'm also wondering whether a small real game running bucket regret matching would show the linear growth in the bound, or whether that pattern only exists in the abstract vector sequence.

I'm working through whether the opponent's choice of history can make the conditional advantage flip sign between rounds at both information sets in the bucket. The reversal would have to come from something later in the game changing, like the opponent's subsequent strategy, so I'm considering a sequence where the opponent alternates between two histories and plays a different continuation each time.

I'm working through the cumulative regret in the alternating-history sequence: the two information sets each pick up positive regret for a different action, so the total grows linearly in T even though each step's bound is zero when the Lipschitz constant is zero. That would mean the bound without proportional reach is violated, but this is still an abstract sequence of profiles rather than actual regret-matching dynamics on the game. I also need to check whether a bucket-level profile with nonpositive regret exists in the original game for that L=0 case.

I'm sketching a small explicit game to test whether the identical-advantage case with L=0 can actually produce linear growth in the cumulative regret bound. The plan is to have the opponent choose between two histories at the root, with a later opponent move at a shared information set deciding which of a or b is better, so the two bucket members see the same advantage.

I'm working through a matching-pennies style payoff for player 1, where P2's later choice between X and Y decides whether a or b is better, so the conditional advantage at each bucket member comes out as a scaled difference between the two actions.

I'm working through the two-round sequence where the opponent's later strategy flips which action is better for player 1, with the conditional advantage identical at both bucket members. In the odd rounds the bucket regret for I1 is (1,−1) and for I2 is zero, and in the even rounds the pattern reverses. Summed over a full cycle, the bucket total stays at zero while the cumulative regret for each member grows with the number of cycles.

I'm listing out the assumptions the proof relies on: a finite perfect-recall game, a partition whose cells have small feature diameter, and a Lipschitz condition on the conditional advantages that only needs to hold along the trajectory within each bucket. I'm checking that the claimed bound still follows from exactly these assumptions.

I'm now pinning down the conclusion: the NashConv of the averaged profile is bounded by the average of the per-bucket regret terms, D_B times the square root of |A_B| times T, plus a Lipschitz term of 2Lδ summed over both players' sequence-form information sets. I also want to check the sup-norm bound on the bucket regret vector, which comes from summing the opponent-reach weights over the information sets in each bucket.

I'm checking the bound on the cumulative regret in terms of the square root of the action count and T, using the standard regret-matching potential argument. Then I'm noting that the Lipschitz term is fine as a limit, and that the proportional-reach assumption interacts with the Lipschitz condition within each bucket, which I still need to check.

I'm going to check whether the non-proportional-reach case really matters by testing a small poker-style game numerically. With independent private draws the reach ratio between two members of a bucket is fixed regardless of the strategy, but once the deck is shared, card removal should make that ratio depend on the opponent's strategy.

I'm checking that the Prop 2(a) argument holds: the sup-norm Lipschitz bound on ψ and the Lδ shift give a difference of at most 2L.

I'm confirming the bound from Theorem 3's third step: the summed bucket terms are controlled by 2Lδ times the opponent-reach totals. Next I'm listing the gaps I found, starting with the wording of Proposition 1, which says the game can have imperfect recall even though G itself is perfect recall. The proof never actually uses two players, zero-sum payoffs, or perfect recall of G, so I'm planning to state that as a remark.

I'm now checking how the regret definition behaves when the opponent's reach is zero, since the ratio form is undefined there and the continuity argument should use the polynomial version instead. Step 3's explanation looks fine as it stands. For the 1.1 example, I'm questioning the "[증명]" label on the claim that the proposition can't be replaced, because what's actually shown is that exactness can't come from ordered-field arguments, not that no-regret dynamics plus a limit fail. I also want to simulate bucket regret matching on this example to see where it converges, and to note that real closedness, not full completeness, is likely all that's needed.

I'm checking that the Tarski transfer argument holds: the statement about existence of a strategy with nonpositive regret is first-order over an ordered field, so if it is true over the reals it carries over to any real closed field. I'm treating that as a remark I can label as proved, relying on the standard Tarski–Seidenberg transfer principle. I'm also reviewing the earlier wording about the "opponent" payoff, which is just the negation of the zero-sum payoff, so nothing substantive there. The subadditivity counterexample needs at least two real actions, since with only one action the regret is identically zero, so I'll replace it with the explicit game version and verify it by direct calculation.

I'm noting that the averaged strategy here is a sequence-form average rather than a bucket-table average, and that the Lipschitz condition only needs to hold along the trajectory. I'm also checking whether the sequence-form average could ever be bucket-constant: the doc's §10.4 says the bucket-table average matches it only when the members' own reach trajectories are proportional, which is a different condition from the opponent-reach proportionality I've been assuming.

I'm checking whether Proposition 1 is exactly a variational inequality: for the fixed point σ*, I'm testing whether each bucket's regret vector is nonpositive on every action, using orthogonality to reduce the inequality bucket by bucket.

I'm writing up the remaining points: I'm fairly confident in the Hartman–Stampacchia existence result, though I'll flag the volume citation as unverified, and I don't know of an identical statement of Proposition 1 in the literature. Next I'm going to run a few small numerical checks.

I'm setting up a small random imperfect-information game generator for the numerical check: each node has an acting player, and the actor sees their own action while the other player sees only a coarse observation of it.

I'm setting up the random game generator for the numerical check: decision nodes with a fixed actor per depth, observations that include each player's own actions so recall is perfect, and random integer payoffs at the leaves. Then I'll group the information sets into buckets, including ones at different depths on the same path, and compute the regret for each bucket.

I'm setting up the regret computation exactly with fractions, then searching numerically for a bucket-constant strategy that gets nonpositive regret everywhere, using a softmax parametrization with restarts.

I'm writing the best-response computation as a recursion over information sets, where each set's value is the maximum over actions of the reach-weighted continuation values.

I'm now working out how to compute the best response for the opponent-side check: each information set's value is the maximum over actions of the reach-weighted continuation values, and the recursion bottoms out at deeper information sets because of perfect recall. I'll memoize it so the unweighted values are computed once per node.

I'm setting up the numerical checks: a random imperfect-information game generator, exact regret computation with fractions, and a best-response routine for testing the NashConv bound at random and fixed-point strategies. After that I'll run the driver example with RM simulation and the Blackwell synthetic check.



---
The bucket RM run still settles on p*, so this example doesn't show that RM dynamics miss the point. It only shows the exact point is irrational. Next I'm checking the random games.



---
I need to make sure both players end up in the actor list. Right now, if player 1 is only in the last slot and player 2 is missing, writing 2 into the last position would overwrite player 1, so I'll fix that case.



---
The run is slow, so I'm going to cut the load: fewer trials, a smaller D, fewer restarts, and faster float regrets. I'll split the work, running the quick exact checks first and handling the fixed-point search separately with a reduced budget.



---
I'm moving on to the fixed-point search and want something faster than the current approach. Since the plain iteration may not converge, I'm weighing a bucketed RM+ variant against an optimization method on smaller games, with a time limit and background runs that print progress as they go.



---
The 38 of 40 cases came in under 1e-6, and the other two landed near 3e-5, which I'm attributing to optimizer tolerance since the squared positive-part least-squares converges flatly. That's enough for a consistency check, though not a proof. Next I'm moving on to the Blackwell synthetic check and an explicit-game counterexample for subadditivity, using the game-independent synthetic setup.



---
Checking the explicit game: the conditional advantages come out identical, so the per-step H is zero and the cumulative H is T. With reach x=1, I2 has zero reach and its ĝ is undefined, so I'll switch to x=0.9/0.1 to keep it nondegenerate.

I'm checking the hand arithmetic for the x=0.9/0.1 mix: each per-step H comes out to zero, and over T=2n the cumulative H works out to 0.8T, the same as the computed version. I'll keep the answer to the x=1/0 case I already worked through and mention the mixed case only briefly.

I'm checking the explicit game: the conditional advantages are identical, so per-step H is zero and cumulative H is T. I'll leave the x=1 case aside and treat the x=0.9/0.1 mix by hand, where per-step H is still zero and the cumulative value over T=2n comes out to 0.8T.

I'm reviewing the conclusion: the first claim holds, and the three proof steps check out. The remaining edits are wording: the Blackwell version needs its assumptions stated explicitly, and the claim that the result can't be replaced by Blackwell should be narrowed to what was actually shown. On the literature, I don't know of this exact statement, but it's a direct instance of the Gale–Nikaido–Debreu lemma and variational inequality results.

I'm moving on to the section on what the Blackwell version needs, and I'll put in the assumptions it rests on.

Next I'm checking that the Tarski transfer argument is properly labeled as proof and cited as a standard result without spelling it out. Then I'm looking at the bucket RM and RM+ simulation: 200,000 iterations with the current iterate matching the target to sixteen digits. That shows the example rules out exact LP-style arguments, but it doesn't settle whether the no-regret-dynamics-plus-limit route is impossible. That's where I'll focus next, starting with the nonlinearity the document cites as the reason.

I'm checking whether the embedding of general n-player games holds here: the buckets group one player's information sets, so each bucket behaves like a separate agent with its own counterfactual-weighted payoff, and I want to see if that structure can encode three-player games.

I'm working through the literature references now: the Gale–Nikaido–Debreu lemma is the fixed-point statement behind Proposition 1, with the product-of-simplices form matching the vector field r, and I'll note the citation details still need checking. Next I'm looking at the Hartman–Stampacchia existence result for variational inequalities and whether the game-specific equilibrium papers from 2023–2024 on imperfect recall use the same structure.

Checking the Tewolde et al. 2023 claim that CDT+GDH equilibria match KKT points of the ex-ante utility. I think I remember that result fairly well, but I'll mark it as unverified until I've confirmed the citation.

Now I'm writing up the proof-status notes: the Blackwell version needs its assumptions spelled out, and I'm going to check the document's locations where wording runs ahead of what was actually verified.

Now I'm going through the list of corrections for the proof section: the unclear subject in the first sentence of the statement, the Proposition 1 continuity step where q is undefined at π=0 and needs to be written as a sum over nodes, the status label on the claim that it can't be replaced by Blackwell, the phrase "real completeness" which should be the real-closed-field property, the "zero-payoff" strawman where the payoff should be −u, and the partial-additivity counterexample with one action versus none, which only gives regret.

I'm going through the remaining corrections: the Blackwell version needs its assumptions listed (the averaged strategy, simultaneous updates, the positive-weight members, and the per-bucket weights), and the bound in the infinite-horizon case should be flagged as holding only for arbitrary profile sequences, not yet shown for bucket RM trajectories.

Now I'm writing out the Blackwell version's assumptions: a two-player zero-sum game with perfect recall, a bucket partition whose diameter is bounded, the trajectory of lifted profiles from the regret-matching updates, and a Lipschitz condition along that trajectory for information sets in the same bucket.

Next I'm writing out the Blackwell version's assumptions: the averaged strategy over the trajectory, the bucket weights, and the Lipschitz condition that ties information sets in the same bucket together. With those in place, I'm checking the regret-matching bound per bucket, which should come to the square root of T times the number of actions.

I'm working through the proof's last steps: the bucket regret bound has to be split by whether each member's weight c_I is zero. Members with zero weight have zero regret, so I only need to handle the bucket's positive-weight members and their Lipschitz-smoothed counterfactual values.

Working out the Blackwell-style bound now: with the bucket regret-matching bound √(T·|A_B|) per bucket, and the Lipschitz smoothing adding a 2Lδ term weighted by each information set's occupancy. Next I'm checking the label identity that turns the per-bucket sums into the final H_B^T estimate, and confirming that each step's occupancy sums to at most |Σ_i|.

