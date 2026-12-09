# Universal Sharp 4d Non-Abelian Wilson Hessian Bound, Von Mises–Fisher Functional Inequalities, and Breaking the Shen–Zhu–Zhu Log-Sobolev and Mass-Gap Barrier

Companion code, exact rational & 50-digit interval certificates, and standalone Init-only Lean 4.36.0 formalization for:

> **Lluís Eriksson** (2026), *Universal Sharp $4d$ Non-Abelian Wilson Hessian Bound, Von Mises–Fisher Functional Inequalities, and Breaking the Shen–Zhu–Zhu Log-Sobolev and Mass-Gap Barrier for $d$-Dimensional Lattice Yang–Mills Theory*.

## Key Results Verified in This Repository

1. **Universal Sharp $4d$ Non-Abelian Wilson Hessian Bound & Global Uniform LSI (Section 2):**
   - For every compact matrix Lie group $G \subset \mathrm{U}(M_G)$, every dimension $d \ge 2$, every finite subgraph $\Lambda \subset \mathbb{Z}^d$ (arbitrary periodic, free, or fixed boundary conditions), and every configuration $U \in G^{E_\Lambda}$, $\|\mathrm{Hess}\, S_W(U)\|_{\mathrm{op}} \le 4d\,|\beta|\,M_G$ (sharp at flat $\pi$-flux).
   - Immediately improves Shen–Zhu–Zhu (*Commun. Math. Phys.* 2023) for **global uniform log-Sobolev inequality (LSI)** by an exact factor of $\frac{2(d-1)}{d}$ ($1.500\times$ in 4D, $1.333\times$ in 3D) simultaneously across all $\mathrm{SU}(N)$ ($N \ge 2$), $\mathrm{SO}(N)$ ($N \ge 3$), and $\mathrm{Sp}(N)$ ($N \ge 1$), pinning down the exact global Bakry–Émery saturation wall at $\beta_{\mathrm{BE}}^{\mathrm{sharp}}(G,d) = \frac{\mathrm{Ric}_G}{4d\,M_G}$ ($1/32$ for 4D $\mathrm{SU}(N)$).
2. **Sharp Von Mises–Fisher Functional Inequalities on $S^n$ (Section 3):**
   - Self-contained 3-line proof of the sharp sub-Gaussian log-Laplace law on $S^n$ via an exact negative-definite Bessel power-series identity.
   - All-$a$ spectral gap $\lambda_1(S^n, \nu_a) \ge \max(n, \min(\frac{2n+3}{4(n+2)^2} a^2, \frac{a}{2}))$ via 1- and 2-exponential Barta supersolutions.
   - Universal reflection LSI upper bound $\rho_{\mathrm{LSI}}(S^n,\nu_a) \le n$, ground-state reduction, defective LSI, and all-$a$ uniform LSI floor ($\inf_{a \ge 0} \rho_{\mathrm{LSI}}(S^3, \nu_a) \ge 75/127 > 0.59055$).
3. **Breaking Strictly Past the Sharp $4d$ Global Bakry–Émery Wall ($1.500\times$ SZZ in 4D; Sections 4–5):**
   - **$\mathrm{SU}(2)$ (4D $\mathbb{Z}^4$):** Uniform LSI up to $0.0345$ unfixed ($1.656\times$ SZZ) and $0.0411$ axial ($1.973\times$ SZZ); spectral gap & physical mass gap up to $\sqrt{3}/36 \approx 0.04811$ unfixed ($2.309\times$ SZZ) and $\sqrt{3}/28 \approx 0.06186$ axial ($2.969\times$ SZZ).
   - **Higher-Rank Semisimple Groups (4D $\mathbb{Z}^4$, Gap & Mass Gap):** $\mathrm{SU}(N \ge 10)$ uniformly at $0.0313 > 1/32$ ($1.502\times$–$1.517\times$ SZZ); every $\mathrm{SO}(N \ge 3)$ ($2.016\times$ for $\mathrm{SO}(3)$ down to $1.584\times$ for $\mathrm{SO}(100)$); every $\mathrm{Sp}(N \ge 4)$ ($1.513\times$ for $\mathrm{Sp}(4)$ up to $1.568\times$ for $\mathrm{Sp}(100)$).

## Repository Layout

- `paper/paper.tex`, `paper/fig_ym_szz_breakthrough.pdf`, `paper/paper.pdf` — Complete 22-page A4 manuscript (0 warnings, 0 overfulls).
- `lean/YmSzzBreakthrough.lean`, `lean/lakefile.toml`, `lean/lean-toolchain` — Standalone Init-only Lean 4.36.0 verification of 52 core theorems (0 `sorryAx`, 0 `Classical.choice`, 0 `Lean.ofReduceBool`, zero Mathlib).
- `src/certify_all_theorems.py` — Master exact-$\mathbb{Q}$, symbolic, finite-difference, and 50-digit outward-rounded `mpmath.iv` certifier.
- `src/make_figure.py` — Reproducible vector PDF figure generator.
- `data/master_certificates.json` — Verified certificate ledger (`SHA-256 = 5d44d6775f4ab6b7e6a919964e721822d0cdaffd1b0b78053e237145ac345c6e`).
- `tests/test_ym_szz_breakthrough.py` — Independent `pytest -v -W error` verification suite.

## Reproducing All Checks

```bash
# 1. Run independent pytest verification suite
pytest -v -W error tests/test_ym_szz_breakthrough.py

# 2. Regenerate master_certificates.json from scratch
python src/certify_all_theorems.py

# 3. Verify all 52 standalone Init-only Lean 4.36.0 theorems
cd lean && lake build YmSzzBreakthrough
```

## License

MIT License (see `LICENSE`).
