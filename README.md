# Two-Sided-L-BFGS

<img width="817" height="332" alt="plots_3d_lennardJones" src="https://github.com/user-attachments/assets/23698270-8354-40a9-a261-07735874b5a7" />


This is the complementary repository for [Two-Sided L-BFGS](https://arxiv.org/abs/2612.36017v1), a condition-number safeguarded variant of L-BFGS ([Liu and Nocedal (1989](https://link.springer.com/article/10.1007/BF01589116)). Two-Sided L-BFGS is a variant of L-BFGS designed to prevent numerical instability and condition number divergence on ill-conditioned, nonconvex problems for large-scale machine learning and scientific computing. 

```text
Two-Sided L-BFGS/
├── num_exps/
│   ├── ablation_ginzburgLandau.py
│   ├── autoencoder_exp.py
│   ├── dixmaana_exp.py
│   ├── ginzburg_landau_exp.py
│   ├── lennard_Jones_exp.py
│   └── rosenbrock_exp.py
├── scipy_implementation/
│   └── scipy_tslbfgs.py
├── standalone_implementations/
│   ├── twosided_lbfgs.jl
│   └── twosided_lbfgs.py
└── README.md
```

## Abstract (Extension Paper)

*Two-Sided L-BFGS was introduced to improve the performance of standard L-BFGS in the context of large-scale, ill-conditioned nonconvex problems, doing so via filtering secant pairs (s_k, y_k) through a two-sided geometric envelope ϵ ≤ y^T_k s_k /∥s_k ∥2 and ∥y_k ∥^2/(y^T
_k s_k ) ≤ M while preserving O(mn) space and per-iteration time complexities and ensuring κ(H_k) ≤ κ_{max} < ∞ for inverse Hessian approximation matrix H_k for all k. We previously showed that this finite upper bound on κ(H_k) in Two-Sided L-BFGS can be derived by trace-determinant analysis, as pioneered by Byrd and Nocedal. We extend on this analysis by restricting the trace-determinant argument to the active low-rank subspace spanned by the stored curvature pairs, yielding κmax that depends solely on the memory depth m and envelope parameters [ϵ, M], thus sidestepping the curse of dimensionality present in the full-space spectral bound. Leveraging this dimension-independent conditioning guarantee under strong Wolfe line searches, we extend on previous work by deriving an explicit O(1/√T) non-asymptotic ergodic convergence rate for general smooth nonconvex objectives, alongside an R-linear convergence rate of O(ρ^{T/2}) with ρ ∈ (0, 1) under local strong convexity and an eventual envelope-acceptance guarantee near nondegenerate local minimizers. We present a set
of numerical experiments applying Two-Sided L-BFGS to scientific computing problems, specifically 2D Ginzburg–Landau superconducting vortex lattice minimization across refined meshes and 3D Lennard-Jones molecular cluster relaxation subject to r^{-12} steric singularities. These empirical results show that Two-Sided L-BFGS performs well with respect to preventing line-search stagnation, improving inverse Hessian approximation matrix conditioning, and yielding fast wall-clock convergence in comparison to standard L-BFGS with Oren-Spedicato (OS) scaling, L-BFGS with the Li-Fukushima one-sided cautious update rule, and Hager-Zhang conjugate gradient (HZ-CG).* 

## Citation(s)

The following citation corresponds to the original paper:

```bibtex
@unpublished{Li26_A,
  author = {Li, Don},
  title = {On the Condition Number Upper Bound of the L-BFGS Inverse Hessian Approximation Matrix with a Two-Sided Geometric Envelope Safeguarding Mechanism},
  url = {https://arxiv.org/abs/2607.05836v1},
  note = {arXiv 2607.0.5836},
  year = {2026}
}
```

The following citation corresponds to the extension paper (with subspace-reduced spectral analysis, explicit convergence rates, and scientific computing applications):

```bibtex
@unpublished{Li26_B,
  author = {Li, Don},
  title = {Two-Sided L-BFGS: Safeguarded Quasi-Newton Optimization with Convergence Rates for Ill-Conditioned Problems},
  url = {https://arxiv.org/abs/2612.36017},
  note = {arXiv 2612.36017},
  year = {2026}
}
```
