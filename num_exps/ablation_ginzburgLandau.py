import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# =============================================================================
# 1. 2D Ginzburg-Landau Problem (Link Variables, Landau Gauge)
# =============================================================================
class GinzburgLandau2D:
    def __init__(self, N: int = 64, L: float = 10.0, kappa_gl: float = 2.0, n_vortices: int = 2):
        self.N = N
        self.L = L
        self.h = L / N
        self.kappa_gl = kappa_gl
        self.n = 2 * N * N
        self.B = 2.0 * np.pi * n_vortices / (L * L)

        x = np.arange(N) * self.h
        y = np.arange(N) * self.h
        X, _ = np.meshgrid(x, y, indexing="ij")

        self.Ux = np.ones((N, N), dtype=np.complex128)
        self.Uy = np.exp(-1j * self.h * self.B * X)
        self.bx_phase = np.exp(1j * self.B * L * y)

    def _unpack(self, vec: np.ndarray) -> np.ndarray:
        N = self.N
        return vec[: N * N].reshape(N, N) + 1j * vec[N * N :].reshape(N, N)

    def _pack(self, psi: np.ndarray) -> np.ndarray:
        return np.concatenate([psi.real.ravel(), psi.imag.ravel()])

    def energy_and_grad(self, vec: np.ndarray):
        h = self.h
        psi = self._unpack(vec)

        psi_xp = np.empty_like(psi)
        psi_xp[:-1, :] = psi[1:, :]
        psi_xp[-1, :] = psi[0, :] * self.bx_phase

        psi_xm = np.empty_like(psi)
        psi_xm[1:, :] = psi[:-1, :]
        psi_xm[0, :] = psi[-1, :] * np.conj(self.bx_phase)

        psi_yp = np.roll(psi, -1, axis=1)
        psi_ym = np.roll(psi, 1, axis=1)
        Ux_m = np.roll(self.Ux, 1, axis=0)
        Uy_m = np.roll(self.Uy, 1, axis=1)

        dx = self.Ux * psi_xp - psi
        dy = self.Uy * psi_yp - psi
        abs2 = psi.real * psi.real + psi.imag * psi.imag
        e_kin = 0.5 * np.sum(dx.real**2 + dx.imag**2 + dy.real**2 + dy.imag**2)
        e_pot = 0.25 * (h**2) * (self.kappa_gl**2) * np.sum((abs2 - 1.0) ** 2)

        g_kin = 4.0 * psi - self.Ux * psi_xp - np.conj(Ux_m) * psi_xm - self.Uy * psi_yp - np.conj(Uy_m) * psi_ym
        g_pot = (h**2) * (self.kappa_gl**2) * (abs2 - 1.0) * psi
        return float(e_kin + e_pot), self._pack(g_kin + g_pot)

# =============================================================================
# 2. Strong Wolfe Line Search & Two-Loop Recursion + O(m^3) kappa_2
# =============================================================================
def strong_wolfe_line_search(func, x, f0, g0, p, c1=1e-4, c2=0.9, alpha_init=1.0, alpha_max=1e4, max_evals=25):
    dg0 = float(np.dot(g0, p))
    if dg0 >= 0.0:
        return 0.0, f0, g0, 0, True

    evals = 0

    def zoom(a_lo, a_hi, f_lo, dg_lo):
        nonlocal evals
        while evals < max_evals:
            a_j = 0.5 * (a_lo + a_hi)
            f_j, g_j = func(x + a_j * p)
            evals += 1
            if (f_j > f0 + c1 * a_j * dg0) or (f_j >= f_lo):
                a_hi = a_j
            else:
                dg_j = float(np.dot(g_j, p))
                if abs(dg_j) <= -c2 * dg0:
                    return a_j, f_j, g_j, False
                if dg_j * (a_hi - a_lo) >= 0.0:
                    a_hi = a_lo
                a_lo, f_lo, dg_lo = a_j, f_j, dg_j
        f_j, g_j = func(x + a_lo * p)
        return a_lo, f_j, g_j, True

    a_prev, f_prev, dg_prev = 0.0, f0, dg0
    a_curr = alpha_init
    i = 1
    while evals < max_evals:
        f_curr, g_curr = func(x + a_curr * p)
        evals += 1
        if (f_curr > f0 + c1 * a_curr * dg0) or (f_curr >= f_prev and i > 1):
            a_opt, f_opt, g_opt, stag = zoom(a_prev, a_curr, f_prev, dg_prev)
            return a_opt, f_opt, g_opt, evals, stag or (a_opt <= 1e-14)
        dg_curr = float(np.dot(g_curr, p))
        if abs(dg_curr) <= -c2 * dg0:
            return a_curr, f_curr, g_curr, evals, (a_curr <= 1e-14)
        if dg_curr >= 0.0:
            a_opt, f_opt, g_opt, stag = zoom(a_curr, a_prev, f_curr, dg_curr)
            return a_opt, f_opt, g_opt, evals, stag or (a_opt <= 1e-14)
        a_prev, f_prev, dg_prev = a_curr, f_curr, dg_curr
        a_curr = min(2.0 * a_curr, alpha_max)
        i += 1

    f_curr, g_curr = func(x + a_curr * p)
    return a_curr, f_curr, g_curr, evals, True


def two_loop_recursion(g, S, Y, gamma):
    q = g.copy()
    d = len(S)
    rhos = [1.0 / np.dot(Y[i], S[i]) for i in range(d)]
    alphas = np.zeros(d)
    for i in range(d - 1, -1, -1):
        alphas[i] = rhos[i] * np.dot(S[i], q)
        q -= alphas[i] * Y[i]
    r = gamma * q
    for i in range(d):
        beta = rhos[i] * np.dot(Y[i], r)
        r += S[i] * (alphas[i] - beta)
    return r


def lbfgs_condition_number(S, Y, gamma):
    if not S:
        return 1.0
    Q, _ = np.linalg.qr(np.column_stack(S + Y), mode="reduced")
    r_dim = Q.shape[1]
    H_sub = np.empty((r_dim, r_dim))
    for j in range(r_dim):
        H_sub[:, j] = Q.T @ two_loop_recursion(Q[:, j], S, Y, gamma)
    H_sub = 0.5 * (H_sub + H_sub.T)
    eigs = np.linalg.eigvalsh(H_sub)
    lam_min = min(float(eigs[0]), float(gamma))
    lam_max = max(float(eigs[-1]), float(gamma))
    return float("inf") if lam_min <= 0.0 else lam_max / lam_min

# =============================================================================
# 3. Two-Sided L-BFGS Solver
# =============================================================================
def run_two_sided_lbfgs(prob, x0, eps, M, m=10, tol=1e-8, max_iter=5000, c1=1e-4, c2=0.9, max_ls=25):
    x = x0.copy()
    f, g = prob.energy_and_grad(x)
    stop_tol = tol * max(1.0, np.linalg.norm(g))

    S, Y = [], []
    gamma = 1.0
    n_stag = 0
    n_skips = 0
    last_skip = -1
    max_kappa = 1.0
    t0 = time.perf_counter()

    for k in range(max_iter):
        if np.linalg.norm(g) <= stop_tol:
            break

        p = -two_loop_recursion(g, S, Y, gamma)
        alpha, f_new, g_new, _, stag = strong_wolfe_line_search(
            prob.energy_and_grad, x, f, g, p, c1=c1, c2=c2, max_evals=max_ls
        )
        if stag:
            n_stag += 1

        s = alpha * p
        y = g_new - g
        s_norm2 = float(np.dot(s, s))
        y_norm2 = float(np.dot(y, y))
        sy = float(np.dot(s, y))

        accept = False
        if sy > 0.0 and s_norm2 > 0.0:
            r_low = sy / s_norm2
            r_up = y_norm2 / sy
            accept = (r_low >= eps) and (r_up <= M)

        if accept:
            if len(S) == m:
                S.pop(0)
                Y.pop(0)
            S.append(s)
            Y.append(y)
            gamma = float(np.clip(sy / max(y_norm2, 1e-30), 1.0 / M, 1.0 / eps))
        else:
            n_skips += 1
            last_skip = k

        max_kappa = max(max_kappa, lbfgs_condition_number(S, Y, gamma))
        x, f, g = x + s, f_new, g_new

    elapsed = time.perf_counter() - t0
    skip_pct = 100.0 * n_skips / max(1, k)
    return {
        "time": elapsed,
        "iters": k,
        "n_stag": n_stag,
        "max_kappa": max_kappa,
        "skip_pct": skip_pct,
        "last_skip": last_skip,
        "converged": np.linalg.norm(g) <= stop_tol,
    }


# =============================================================================
# 4. Run 5x5 Two-Way Ablation Grid & Generate Heatmaps
# =============================================================================
def main():
    N = 64
    prob = GinzburgLandau2D(N=N, L=10.0, kappa_gl=2.0, n_vortices=2)
    rng = np.random.default_rng(42)
    x0 = rng.normal(loc=0.5, scale=0.3, size=prob.n)

    eps_vals = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
    M_vals = [1e2, 1e4, 1e6, 1e8, 1e10]

    n_e, n_m = len(eps_vals), len(M_vals)
    mat_iters = np.zeros((n_e, n_m))
    mat_time = np.zeros((n_e, n_m))
    mat_kappa = np.zeros((n_e, n_m))
    mat_skip = np.zeros((n_e, n_m))
    mat_k0 = np.full((n_e, n_m), -1, dtype=int)

    print(f"=== Two-Way Ablation Sweep on Ginzburg-Landau (N={N}, n={prob.n}, m=10) ===")
    for i, eps in enumerate(eps_vals):
        for j, M in enumerate(M_vals):
            res = run_two_sided_lbfgs(prob, x0, eps=eps, M=M, m=10)
            mat_iters[i, j] = res["iters"]
            mat_time[i, j] = res["time"]
            mat_kappa[i, j] = res["max_kappa"]
            mat_skip[i, j] = res["skip_pct"]
            mat_k0[i, j] = res["last_skip"]
            k0_str = "none" if res["last_skip"] == -1 else str(res["last_skip"])
            print(
                f"eps={eps:7.0e}, M={M:7.0e} | iters={res['iters']:4d} | t={res['time']:6.2f}s "
                f"| kappa={res['max_kappa']:.2e} | skip={res['skip_pct']:5.1f}% | K0={k0_str}"
            )

    # Print the two 1D cross-sections neatly
    print("\n--- Upper-Ceiling Sweep (eps = 1e-6 fixed) ---")
    i_fix = eps_vals.index(1e-6)
    for j, M in enumerate(M_vals):
        k0_str = "---" if mat_k0[i_fix, j] == -1 else str(mat_k0[i_fix, j])
        print(f"M={M:7.0e} | iters={int(mat_iters[i_fix, j]):4d} | t={mat_time[i_fix, j]:6.2f}s | kappa={mat_kappa[i_fix, j]:.2e} | skip={mat_skip[i_fix, j]:5.1f}% | K0={k0_str}")

    print("\n--- Lower-Floor Sweep (M = 1e6 fixed) ---")
    j_fix = M_vals.index(1e6)
    for i, eps in enumerate(eps_vals):
        k0_str = "---" if mat_k0[i, j_fix] == -1 else str(mat_k0[i, j_fix])
        print(f"eps={eps:7.0e} | iters={int(mat_iters[i, j_fix]):4d} | t={mat_time[i, j_fix]:6.2f}s | kappa={mat_kappa[i, j_fix]:.2e} | skip={mat_skip[i, j_fix]:5.1f}% | K0={k0_str}")

    # -------------------------------------------------------------------------
    # 3-Panel Annotated Heatmap Figure
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    x_labels = [rf"$10^{{{int(np.log10(m_v))}}}$" for m_v in M_vals]
    y_labels = [rf"$10^{{{int(np.log10(e_v))}}}$" for e_v in eps_vals]

    panels = [
        (axes[0], mat_iters, "Iterations ($K$)", "viridis_r", None, lambda v: f"{int(v)}"),
        (axes[1], mat_kappa, r"Peak $\kappa_2(H_{k+1})$", "magma_r", LogNorm(vmin=max(1.0, mat_kappa.min()), vmax=mat_kappa.max()), lambda v: f"{v:.1e}"),
        (axes[2], mat_skip, "Skip Rate (%)", "YlOrRd", None, lambda v: f"{v:.1f}%"),
    ]

    for ax, data, title, cmap, norm, fmt in panels:
        im = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto")
        ax.set_xticks(range(n_m))
        ax.set_xticklabels(x_labels)
        ax.set_yticks(range(n_e))
        ax.set_yticklabels(y_labels)
        ax.set_xlabel(r"Upper ceiling $M$")
        ax.set_ylabel(r"Lower floor $\epsilon$")
        ax.set_title(title)

        # Annotate every cell with high-contrast text
        vmin, vmax = np.min(data), np.max(data)
        mid = 0.5 * (vmin + vmax) if norm is None else np.sqrt(vmin * vmax)
        for i in range(n_e):
            for j in range(n_m):
                val = data[i, j]
                color = "white" if (val > mid and "r" not in cmap) or (val < mid and "r" in cmap) else "black"
                ax.text(j, i, fmt(val), ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle(r"Two-Sided L-BFGS Ablation on 2D Ginzburg--Landau ($N=64, n=8{,}192, m=10$)", y=1.02, fontsize=13)
    plt.tight_layout()
    plt.savefig("gl_ablation_heatmap.png", dpi=200, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    main()