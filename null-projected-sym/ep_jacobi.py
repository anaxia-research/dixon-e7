"""Checks for the algebras e8^(n) = so(8n+8) + S^+ of exceptional periodicity (complex or compact form).

For N = 8n+8 let gamma_1..gamma_N be the real symmetric Clifford generators of talgebra.py (level n+1),
S^+ the positive half-spin module, M_ab = gamma_a gamma_b / 2 (a<b) the spin action of so(N), and
    [s, t] = sum_{a<b} <s, gamma_a gamma_b t> E_ab ,
the so(N)-equivariant antisymmetric bracket S^+ x S^+ -> so(N) (unique up to a factor).
The Jacobi identity on three spinors reads  J(s,t,u) = sum_cyc sum_{a<b} <s, g_ab t> g_ab u / 2 = 0,
and does not depend on the factor.  Checked: it holds for n = 1 (e8) and fails for n = 2.
Also checked: the five-grading by the grading element h = -i M_12: degrees of so(N) and of S^+.
Double precision; checks of the written proofs, not proofs.
"""
import sys
import numpy as np
from talgebra import clifford_generators

rng = np.random.default_rng(7)


def jacobi(level):
    gens, chir = clifford_generators(level)
    N = len(gens)
    d = chir.diagonal()
    plus = np.where(d > 0)[0]
    G = [g.tocsr() for g in gens]
    pairs = [(a, b) for a in range(N) for b in range(a + 1, N)]
    gab = {}
    for (a, b) in pairs:
        gab[(a, b)] = (G[a] @ G[b]).tocsr()[plus][:, plus]
    dS = len(plus)
    # antisymmetry of <s, g_ab t> on S^+
    s, t = rng.normal(size=dS), rng.normal(size=dS)
    asym = max(abs(s @ (gab[p] @ t) + t @ (gab[p] @ s)) for p in pairs[:20])
    worst = 0.0
    for _ in range(3):
        s, t, u = (rng.normal(size=dS) for _ in range(3))
        J = np.zeros(dS)
        scale = 0.0
        for p in pairs:
            g = gab[p]
            for (x, y, z) in ((s, t, u), (t, u, s), (u, s, t)):
                term = 0.5 * (x @ (g @ y)) * (g @ z)
                J += term
                scale += np.linalg.norm(term)
        worst = max(worst, np.linalg.norm(J) / scale)
    return N, dS, asym, worst


def grading(level):
    """Degrees of the grading element h = -i * (1/2) gamma_1 gamma_2 (spinors) and of ad h on so(N)."""
    gens, chir = clifford_generators(level)
    N = len(gens)
    d = chir.diagonal()
    plus = np.where(d > 0)[0]
    h_sp = (gens[0] @ gens[1]).toarray()[np.ix_(plus, plus)] * 0.5     # real antisymmetric, square -1/4
    ev = np.linalg.eigvals(-1j * h_sp)
    deg_sp = np.round(2 * ev.real).astype(int)                         # degrees = 2 * eigenvalue
    sp_counts = {int(k): int(np.sum(deg_sp == k)) for k in sorted(set(deg_sp))}
    # on the vector module: -i E_12 has eigenvalues +-1 on e1 -+ i e2 and 0 elsewhere; on so(N) = Lambda^2:
    vec = [1, -1] + [0] * (N - 2)
    so_deg = {}
    for i in range(N):
        for j in range(i + 1, N):
            k = 2 * (vec[i] + vec[j])
            so_deg[k] = so_deg.get(k, 0) + 1
    return N, len(plus), sp_counts, dict(sorted(so_deg.items()))


if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]] or [1, 2]:
        N, dS, asym, worst = jacobi(n + 1)
        print(f"e8^({n}) = so({N}) + S+ (dim {dS}): bracket antisymmetric to {asym:.1e}; "
              f"Jacobi on three spinors, relative defect {worst:.2e}")
        N, dS, spc, sod = grading(n + 1)
        print(f"  five-grading by h: degrees on so({N}): {sod}; on S+: {spc}")
