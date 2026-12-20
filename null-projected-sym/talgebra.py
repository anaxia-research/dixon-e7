"""Checks for the section on the rank-three T-algebras of exceptional periodicity.

Level n: V = R^{8n} (Euclidean), S+ and S- the real half-spin modules of so(8n), each of
dimension 2^{4n-1}, gamma(v): S- -> S+ the Clifford action (gamma(v) gamma(v)^T = |v|^2).
The T-algebra T^(n) has elements X = (a1, a2, a3; v, s, c), the matrix
    [[a1, v, s], [v*, a2, c], [s*, c*, a3]],
and the commutative product of Definition "T-algebra" of the paper.

Checked, for n = 1, 2 (and partly n = 3, with sparse matrices):
  (1) Clifford relations of the generators, symmetry, chirality split;
  (2) the Peirce decomposition of E1+E2: eigenvalues 1, 1/2, 0 of L_E with multiplicities
      8n+2, 2^{4n}, 1;
  (3) the vector structure on T_{1/2}: gamma(w) = 2 L_w, tilde gamma(w) = 2 L_{wbar}, with
      gamma(w) tilde gamma(w') + gamma(w') tilde gamma(w) = 2 N(w,w') 1 and N of signature (1, 8n+1);
  (4) the cubic identity (R) on T_{1/2}: the two contractions of the proof of Theorem "vector"
      give N - (d-2) = -2j(d-2) and jN = -(d-2); the least-squares residual of (R);
  (5) the Jordan identity (X o X) o (Y o X) = ((X o X) o Y) o X for random X, Y;
  (6) the composition identity |mu(s,c)|^2 = |s|^2 |c|^2 and the adjoint identity X## = N(X) X.
Everything is in double precision; these are checks of the written proofs, not proofs.
"""
import sys
import numpy as np
import scipy.sparse as sp

rng = np.random.default_rng(20261220)

# ---------- octonions and Clifford generators ----------
# Fano-plane triples for the imaginary octonions e1..e7: e_i e_j = e_k for (i,j,k) in TRI (cyclic)
TRI = [(1, 2, 4), (2, 3, 5), (3, 4, 6), (4, 5, 7), (5, 6, 1), (6, 7, 2), (7, 1, 3)]


def oct_left(i):
    """8x8 matrix of left multiplication by e_i on the octonions (basis e0..e7)."""
    M = np.zeros((8, 8))
    for j in range(8):
        # e_i * e_j
        if j == 0:
            M[i, 0] = 1.0
            continue
        if i == j:
            M[0, j] = -1.0
            continue
        for (a, b, c) in TRI:
            for (x, y, z) in ((a, b, c), (b, c, a), (c, a, b)):
                if x == i and y == j:
                    M[z, j] = 1.0
                if y == i and x == j:
                    M[z, j] = -1.0
    return M


def cl8_generators():
    """Nine real symmetric anticommuting 16x16 involutions A_1..A_9 (Dirac module of Cl(8,0) plus chirality)."""
    I8 = np.eye(8)
    A = []
    for i in range(1, 8):
        L = oct_left(i)
        A.append(np.block([[np.zeros((8, 8)), L], [-L, np.zeros((8, 8))]]))
    A.append(np.block([[np.zeros((8, 8)), I8], [I8, np.zeros((8, 8))]]))
    A.append(np.block([[I8, np.zeros((8, 8))], [np.zeros((8, 8)), -I8]]))
    return [sp.csr_matrix(a) for a in A]


def clifford_generators(n):
    """8n real symmetric anticommuting involutions of size 2^{4n}, and the chirality operator."""
    A = cl8_generators()
    I16 = sp.identity(16, format="csr")
    gens = []
    for level in range(n):
        for i in range(8):
            factors = [A[8]] * level + [A[i]] + [I16] * (n - level - 1)
            g = factors[0]
            for f in factors[1:]:
                g = sp.kron(g, f, format="csr")
            gens.append(g)
    chir = A[8]
    for _ in range(n - 1):
        chir = sp.kron(chir, A[8], format="csr")
    return gens, chir


def check_clifford(gens, chir):
    m = len(gens)
    dim = gens[0].shape[0]
    err = 0.0
    for i in range(m):
        g = gens[i]
        err = max(err, abs(g - g.T).max())
        err = max(err, abs(g @ g - sp.identity(dim)).max())
        err = max(err, abs(g @ chir + chir @ g).max())
        for j in range(i + 1, m):
            err = max(err, abs(gens[i] @ gens[j] + gens[j] @ gens[i]).max())
    return err


class TAlg:
    """The level-n T-algebra in so(8n)-covariant form, with constants (k_vv, k_ss, k_mu, k_cl) = 1."""

    def __init__(self, n):
        self.n = n
        gens, chir = clifford_generators(n)
        self.dimV = 8 * n
        d = chir.diagonal()
        self.plus = np.where(d > 0)[0]
        self.minus = np.where(d < 0)[0]
        assert np.allclose(np.sort(np.unique(d)), [-1, 1])
        # chirality operator is diagonal: the generators map S- to S+
        self.G = [g.tocsr()[self.plus][:, self.minus] for g in gens]   # gamma_i: S- -> S+
        self.cliff_err = check_clifford(gens, chir)
        self.dS = len(self.plus)

    # vectors as tuples (a1,a2,a3,v,s,c)
    def rand(self, scale=1.0):
        return (rng.normal() * scale, rng.normal() * scale, rng.normal() * scale,
                rng.normal(size=self.dimV) * scale, rng.normal(size=self.dS) * scale,
                rng.normal(size=self.dS) * scale)

    def gam(self, v, c):          # gamma(v) c in S+
        out = np.zeros(self.dS)
        for i in range(self.dimV):
            if v[i] != 0.0:
                out += v[i] * (self.G[i] @ c)
        return out

    def gamT(self, v, s):         # gamma(v)^T s in S-
        out = np.zeros(self.dS)
        for i in range(self.dimV):
            if v[i] != 0.0:
                out += v[i] * (self.G[i].T @ s)
        return out

    def mu(self, s, c):           # mu(s,c)_i = <s, gamma_i c>
        return np.array([s @ (self.G[i] @ c) for i in range(self.dimV)])

    def prod(self, X, Y):
        a1, a2, a3, v, s, c = X
        b1, b2, b3, w, t, e = Y
        return (a1 * b1 + v @ w + s @ t,
                a2 * b2 + v @ w + c @ e,
                a3 * b3 + s @ t + c @ e,
                0.5 * (a1 + a2) * w + 0.5 * (b1 + b2) * v + 0.5 * (self.mu(s, e) + self.mu(t, c)),
                0.5 * (a1 + a3) * t + 0.5 * (b1 + b3) * s + 0.5 * (self.gam(v, e) + self.gam(w, c)),
                0.5 * (a2 + a3) * e + 0.5 * (b2 + b3) * c + 0.5 * (self.gamT(v, t) + self.gamT(w, s)))

    @staticmethod
    def sub(X, Y):
        return tuple(x - y for x, y in zip(X, Y))

    @staticmethod
    def norm(X):
        return np.sqrt(sum(np.sum(np.asarray(x) ** 2) for x in X))

    def jordan_defect(self, X, Y):
        XX = self.prod(X, X)
        lhs = self.prod(XX, self.prod(Y, X))
        rhs = self.prod(self.prod(XX, Y), X)
        return self.norm(self.sub(lhs, rhs)) / (self.norm(X) ** 3 * self.norm(Y))

    def cubic_norm(self, X):
        a1, a2, a3, v, s, c = X
        return a1 * a2 * a3 - a1 * (c @ c) - a2 * (s @ s) - a3 * (v @ v) + 2 * (s @ self.gam(v, c))

    def sharp(self, X):
        a1, a2, a3, v, s, c = X
        return (a2 * a3 - c @ c, a1 * a3 - s @ s, a1 * a2 - v @ v,
                self.mu(s, c) - a3 * v, self.gam(v, c) - a2 * s, self.gamT(v, s) - a1 * c)


def peirce_check(T):
    """Eigenvalues of L_E, E = E1+E2, on a basis; returns multiplicities of 1, 1/2, 0."""
    E = (1.0, 1.0, 0.0, np.zeros(T.dimV), np.zeros(T.dS), np.zeros(T.dS))
    mult = {1.0: 0, 0.5: 0, 0.0: 0}
    total = 3 + T.dimV + 2 * T.dS
    # L_E is diagonal in the coordinate basis; check on each coordinate vector
    for idx in range(total):
        x = np.zeros(total)
        x[idx] = 1.0
        X = unpack(T, x)
        y = pack(T.prod(E, X))
        lam = y[idx]
        assert np.allclose(y, lam * x)
        mult[round(lam * 2) / 2] += 1
    return mult


def pack(X):
    return np.concatenate([np.atleast_1d(np.asarray(x, dtype=float)) for x in X])


def unpack(T, x):
    a1, a2, a3 = x[0], x[1], x[2]
    v = x[3:3 + T.dimV]
    s = x[3 + T.dimV:3 + T.dimV + T.dS]
    c = x[3 + T.dimV + T.dS:]
    return (a1, a2, a3, v, s, c)


def vector_structure(T):
    """gamma(w) = 2 L_w on T_{1/2}, tilde gamma(w) = 2 L_{wbar}; returns the Clifford defect, the
    signature of the norm N on W = T_1, and the two contractions of Theorem 'vector'."""
    d = 2 + T.dimV
    N = 2 * T.dS
    # orthonormal basis of W for N(w) = a1 a2 - |v|^2: f0 = (1,1,0), f1 = (1,-1,0), f_i = (0,0,e_i)
    W = [(1.0, 1.0, np.zeros(T.dimV)), (1.0, -1.0, np.zeros(T.dimV))]
    for i in range(T.dimV):
        e = np.zeros(T.dimV)
        e[i] = 1.0
        W.append((0.0, 0.0, e))
    eta = np.array([1.0, -1.0] + [-1.0] * T.dimV)        # N(f0)=1, N(f1)=-1, N(f_i)=-1

    def Lmat(a1, a2, v):
        # 2 L_w on T_{1/2} = S+ + S-:  [[a1, gamma(v)], [gamma(v)^T, a2]]
        Gv = sp.csr_matrix((T.dS, T.dS))
        for i in range(T.dimV):
            if v[i] != 0.0:
                Gv = Gv + v[i] * T.G[i]
        top = sp.hstack([a1 * sp.identity(T.dS), Gv])
        bot = sp.hstack([Gv.T, a2 * sp.identity(T.dS)])
        return sp.vstack([top, bot]).tocsr()

    gam = [Lmat(a1, a2, v) for (a1, a2, v) in W]
    gamt = [Lmat(a2, a1, -v) for (a1, a2, v) in W]       # wbar = (a2, a1, -v)
    cl = 0.0
    sym = 0.0
    for mu in range(d):
        sym = max(sym, abs(gam[mu] - gam[mu].T).max())
        for nu in range(d):
            M = gamt[mu] @ gam[nu] + gamt[nu] @ gam[mu]
            target = 2 * (eta[mu] if mu == nu else 0.0) * sp.identity(N)
            cl = max(cl, abs(M - target).max())
    return d, N, eta, gam, gamt, cl, sym


def cubic_identity_test(d, N, eta, gam, gamt, samples=6):
    """Theorem 'vector': contractions give N-(d-2) = -2j(d-2) and jN = -(d-2). We also fit the best j
    in (R) on random index samples and report the relative residual."""
    j2 = -(d - 2) / N
    lhs1 = N - (d - 2)
    rhs1 = -2 * j2 * (d - 2)
    # (R): 1/2 (g^m_ab g_m,cd + g^m_ac g_m,bd) = j g^s_ad g_s,bc ; test on random vectors x,y,z,u:
    # contract with x^a y^b z^c u^d
    res = []
    for _ in range(samples):
        x, y, z, u = (rng.normal(size=N) for _ in range(4))
        def pair(p, q):
            return np.array([p @ (gam[m] @ q) for m in range(d)])
        P = lambda p, q, r, t: np.sum(eta * pair(p, q) * pair(r, t))   # g^m_pq g_m,rt
        L = 0.5 * (P(x, y, z, u) + P(x, z, y, u))
        R = P(x, u, y, z)
        res.append((L, R))
    res = np.array(res)
    jfit = np.dot(res[:, 0], res[:, 1]) / np.dot(res[:, 1], res[:, 1])
    rel = np.linalg.norm(res[:, 0] - jfit * res[:, 1]) / np.linalg.norm(res[:, 0])
    return lhs1, rhs1, j2, jfit, rel


def main(levels):
    for n in levels:
        T = TAlg(n)
        print(f"=== level n={n}: dim V={T.dimV}, dim S+-={T.dS}, dim T={3 + T.dimV + 2 * T.dS}")
        print(f"  Clifford relations of the 8n generators: max defect {T.cliff_err:.1e}")
        if n <= 3:
            mult = peirce_check(T)
            print(f"  Peirce eigenvalues of L_(E1+E2): 1 x{mult[1.0]}, 1/2 x{mult[0.5]}, 0 x{mult[0.0]}"
                  f"  (expected {8 * n + 2}, {2 ** (4 * n)}, 1)")
        d, N, eta, gam, gamt, cl, sym = vector_structure(T)
        print(f"  vector structure on T_1/2: d={d}, N={N}, signature of N on T_1: "
              f"({int(np.sum(eta > 0))},{int(np.sum(eta < 0))}); symmetry defect {sym:.1e}, Clifford defect {cl:.1e}")
        lhs1, rhs1, j2, jfit, rel = cubic_identity_test(d, N, eta, gam, gamt)
        print(f"  contraction (2) forces j = -(d-2)/N = {j2:.6f}; then (1) needs N-(d-2) = {lhs1} = -2j(d-2) = {rhs1:.6f}:"
              f" {'holds' if abs(lhs1 - rhs1) < 1e-9 else 'fails'}")
        print(f"  cubic identity (R) on random spinors: best j = {jfit:.6f}, relative residual {rel:.2e}")
        if n <= 3:
            jd = max(T.jordan_defect(T.rand(), T.rand()) for _ in range(4))
            print(f"  Jordan identity, max relative defect over 4 random pairs: {jd:.2e}")
            comp = []
            adj = []
            for _ in range(4):
                s = rng.normal(size=T.dS)
                c = rng.normal(size=T.dS)
                m = T.mu(s, c)
                comp.append(abs(m @ m - (s @ s) * (c @ c)) / ((s @ s) * (c @ c)))
                X = T.rand()
                XS = T.sharp(T.sharp(X))
                NX = T.cubic_norm(X)
                adj.append(T.norm(T.sub(XS, tuple(NX * np.asarray(x) for x in X))) / T.norm(X) ** 4)
            print(f"  composition |mu(s,c)|^2 = |s|^2|c|^2: max relative defect {max(comp):.2e}")
            alt = []
            jx = []
            for _ in range(4):
                s = rng.normal(size=T.dS)
                c = rng.normal(size=T.dS)
                r = T.gam(T.mu(s, c), c) - (c @ c) * s
                alt.append(np.linalg.norm(r) / (np.linalg.norm(s) * (c @ c)))
                X = (0.0, 0.0, 0.0, np.zeros(T.dimV), s, c)
                E3 = (0.0, 0.0, 1.0, np.zeros(T.dimV), np.zeros(T.dS), np.zeros(T.dS))
                jx.append(T.jordan_defect(X, E3))
            print(f"  identity gamma(mu(s,c))c = |c|^2 s: max relative defect {max(alt):.2e};"
                  f" Jordan identity at X in T_1/2, Y = E3: {max(jx):.2e}")
            print(f"  adjoint identity X## = N(X) X: max relative defect {max(adj):.2e}")
        sys.stdout.flush()


if __name__ == "__main__":
    levels = [int(a) for a in sys.argv[1:]] or [1, 2]
    main(levels)
