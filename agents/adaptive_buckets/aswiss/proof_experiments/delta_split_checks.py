"""Numerical checks for DELTA_SPLIT_GUARANTEES_KO.md (2026-12-02).

  python delta_split_checks.py

(1) Reading (A-2): routing every sample by its instantaneous argmax (none when its max <= 0) gives
    sum_l psi(C_l) = sum_s psi(r_s) exactly (Lemma A).
(2) Reading (B): for label-consistent groups, sum over ALL groups (none included) of Delta(B; X_g) >= Delta(G) (Lemma 3);
    leaving out the none group can fail (the counterexample of section 4.3).
(3) The counterexample itself and the bucket-level reading (A-1) counterexample.
"""
import itertools
import random

psi = lambda v: max(0.0, max(v))
add = lambda u, v: [a + b for a, b in zip(u, v)]
sub = lambda u, v: [a - b for a, b in zip(u, v)]


def lemma_a(trials=20000, seed=2):
    rng = random.Random(seed)
    worst = 0.0
    for _ in range(trials):
        n = rng.randint(2, 4)
        samples = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(rng.randint(1, 60))]
        C = {}
        for r in samples:
            k = max(range(n), key=lambda a: r[a]) if psi(r) > 0 else "none"
            C[k] = add(C.get(k, [0.0] * n), r)
        worst = max(worst, abs(sum(psi(v) for v in C.values()) - sum(psi(r) for r in samples)))
    return worst


def lemma_3(trials=200000, seed=1):
    rng = random.Random(seed)
    worst_all, worst_actions = 1e9, 1e9
    for _ in range(trials):
        n = rng.randint(2, 4)
        groups = {}
        for a in range(n):
            if rng.random() < 0.6:
                v = [rng.uniform(-5, 5) for _ in range(n)]
                v[a] = max(v) + rng.uniform(0.01, 3)
                if v[a] <= 0:
                    v = [x - v[a] + rng.uniform(0.01, 1) for x in v]
                groups[a] = v
        if rng.random() < 0.7:
            groups["none"] = [-rng.uniform(0, 10) for _ in range(n)]
        acts = [g for g in groups if g != "none"]
        if len(groups) < 2 or not acts:
            continue
        S = [0.0] * n
        for v in groups.values():
            S = add(S, v)
        d_g = sum(psi(v) for v in groups.values()) - psi(S)
        D = lambda g: psi(groups[g]) + psi(sub(S, groups[g])) - psi(S)
        s_act = sum(D(a) for a in acts)
        s_all = s_act + (D("none") if "none" in groups else 0.0)
        worst_all = min(worst_all, s_all - d_g)
        worst_actions = min(worst_actions, s_act - d_g)
    return worst_all, worst_actions


def counterexamples():
    g1, g2, gn = [6, -6], [5, 6], [-6, -6]          # labels 1, 2 and none
    S = add(add(g1, g2), gn)
    D = lambda g: psi(g) + psi(sub(S, g)) - psi(S)
    d_lab = psi(g1) + psi(g2) + psi(gn) - psi(S)
    print(f"section 4.3: S={S} Delta(G)={d_lab} Delta(B;1)={D(g1)} Delta(B;2)={D(g2)} Delta(B;none)={D(gn)}")
    T = 10                                          # reading (A-1): bucket-level argmax, two opposite members
    rB = add([1, -1], [-1, 1])
    G = sum(psi(rB) for _ in range(T)) - psi([T * x for x in rB])
    H = psi([T, -T]) + psi([-T, T]) - psi([0, 0])
    print(f"reading A-1: T={T} G_B={G} H_B={H}")


if __name__ == "__main__":
    print("Lemma A, max |sum psi(C_l) - sum psi(r_s)| =", lemma_a())
    w_all, w_act = lemma_3()
    print("Lemma 3, min of sum_all Delta(B;X_g) - Delta(G) =", round(w_all, 9), "(>= 0 expected)")
    print("         min of sum_actions Delta(B;X_a) - Delta(G) =", round(w_act, 6), "(negative: the none test is needed)")
    counterexamples()
