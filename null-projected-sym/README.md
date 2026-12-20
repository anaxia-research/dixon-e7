# Checks for the T-algebras of exceptional periodicity

These programs belong to the paper

> D. Bhattacharjee, *Null-Projected Super Yang–Mills Exists Only in Residual Dimension Ten or Two*,
> Preprints 202610.3127, version 4 (20 December 2026).

They are not part of the paper *Dixon–Rosenfeld Planes and Complex E7* whose programs fill the folder
`scripts/`; they are kept here because both papers examine the same programme of Rios, Marrani and Chester.

Section 8 of the paper ("The structures of exceptional periodicity") proves its results by hand. These
programs check them in explicit real matrices at the levels n = 1, 2, 3 (Appendix "Checks for the
T-algebras of exceptional periodicity"). They do not replace the proofs.

| Program | What it checks | Paper |
|---|---|---|
| `talgebra.py` | The rank-three T-algebra of level n (dimension 3 + 8n + 2^{4n}: 27, 275, 4123): Peirce decomposition of E1 + E2 into a Lorentzian spin factor, a Majorana–Weyl spinor and a scalar; the vector structure on the Peirce space and its Clifford relations; the cubic identity (R), which holds with j = −1/2 at n = 1 and fails at n = 2, 3; the Jordan identity, the identity γ(μ(s,c))c = \|c\|²s, the composition identity and the adjoint identity, which hold at n = 1 (the Albert algebra) and fail at n = 2, 3 | Theorem 8.2, Corollary 8.4 |
| `ep_jacobi.py` | The algebras e8^(n) = so(8n+8) ⊕ S+: the Jacobi identity on three spinors holds for n = 1 (e8) and fails for n = 2; the five-grading by a hyperbolic plane, with grade ±2 of dimension 8n+6, grade 0 so(8n+6) ⊕ C and grade ±1 the two half-spin modules of so(8n+6) | Theorem 8.5 |

The Clifford generators are signed permutation matrices built from the left multiplications by the
imaginary octonions, so level 3 (matrices of size 4096) runs in seconds with sparse arithmetic.

## Running

Python 3 with NumPy and SciPy:

```
cd null-projected-sym
python3 talgebra.py 1 2 3      # output: talgebra_output.txt
python3 ep_jacobi.py 1 2       # output: ep_jacobi_output.txt
```

All arithmetic is in double precision. A relative defect near 1e-16 means that an identity holds; a
defect of order 1e-2 to 1 means that it fails. At level 3 the two contractions of the proof of Theorem 3.3
give 4072 against 9/32, the numbers found in the paper for 27 + 3.
