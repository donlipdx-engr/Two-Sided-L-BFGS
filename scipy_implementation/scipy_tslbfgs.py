# Two-Sided L-BFGS as a custom solver within SciPy's optimize.minimize() function

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.optimize import minimize


@dataclass
class OptimizeResult:
    """Result container returned by ``minimize_two_sided_lbfgs``."""

    x: np.ndarray
    f: float
    g_norm: float
    iters: int
    nfev: int
    success: bool
    message: str
    n_skips: int
    last_skip: Optional[int]
    max_kappa: Optional[float]


def _strong_wolfe_line_search(
    fun: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    x: np.ndarray,
    f0: float,
    g0: np.ndarray,
    d: np.ndarray,
    c1: float = 1e-4,
    c2: float = 0.9,
    alpha_init: float = 1.0,
    alpha_max: float = 1e6,
    max_ls: int = 25,
) -> Tuple[float, float, np.ndarray, int]:
    """Moré-Thuente-style strong Wolfe bracketing and zoom line search."""
    dg0 = float(np.dot(g0, d))
    if dg0 >= 0.0:
        raise ValueError("Search direction is not a descent direction.")

    nfev = 0

    def phi_dphi(a: float) -> Tuple[float, float, np.ndarray]:
        nonlocal nfev
        fa, ga = fun(x + a * d)
        nfev += 1
        return float(fa), float(np.dot(ga, d)), ga

    def zoom(a_lo: float, f_lo: float, a_hi: float, f_hi: float) -> Tuple[float, float, np.ndarray]:
        for _ in range(max_ls):
            a_j = 0.5 * (a_lo + a_hi)
            f_j, dg_j, g_j = phi_dphi(a_j)
            if (f_j > f0 + c1 * a_j * dg0) or (f_j >= f_lo):
                a_hi, f_hi = a_j, f_j
            else:
                if abs(dg_j) <= -c2 * dg0:
                    return a_j, f_j, g_j
                if dg_j * (a_hi - a_lo) >= 0.0:
                    a_hi, f_hi = a_lo, f_lo
                a_lo, f_lo = a_j, f_j
            if abs(a_hi - a_lo) <= 1e-14:
                return a_j, f_j, g_j
        f_j, _, g_j = phi_dphi(a_lo)
        return a_lo, f_j, g_j

    a_prev, f_prev = 0.0, f0
    a_curr = alpha_init

    for i in range(max_ls):
        f_curr, dg_curr, g_curr = phi_dphi(a_curr)
        if (f_curr > f0 + c1 * a_curr * dg0) or (i > 0 and f_curr >= f_prev):
            a, f, g = zoom(a_prev, f_prev, a_curr, f_curr)
            return a, f, g, nfev
        if abs(dg_curr) <= -c2 * dg0:
            return a_curr, f_curr, g_curr, nfev
        if dg_curr >= 0.0:
            a, f, g = zoom(a_curr, f_curr, a_prev, f_prev)
            return a, f, g, nfev
        a_prev, f_prev = a_curr, f_curr
        a_curr = min(2.0 * a_curr, alpha_max)

    return a_curr, f_curr, g_curr, nfev


def _two_loop_direction(
    g: np.ndarray,
    s_hist: deque[np.ndarray],
    y_hist: deque[np.ndarray],
    rho_hist: deque[float],
    gamma: float,
) -> np.ndarray:
    """Compute the L-BFGS search direction d = -H_k g using two-loop recursion."""
    k = len(s_hist)
    q = g.copy()
    alphas = np.empty(k, dtype=g.dtype)

    for i in range(k - 1, -1, -1):
        alphas[i] = rho_hist[i] * float(np.dot(s_hist[i], q))
        q -= alphas[i] * y_hist[i]

    r = gamma * q

    for i in range(k):
        beta = rho_hist[i] * float(np.dot(y_hist[i], r))
        r += s_hist[i] * (alphas[i] - beta)

    return -r


def _estimate_kappa_h(
    s_hist: deque[np.ndarray],
    y_hist: deque[np.ndarray],
    rho_hist: deque[float],
    gamma: float,
) -> float:
    """
    Compute the exact 2-norm condition number kappa_2(H_k) in O(m^3) time
    by restricting H_k to the active subspace span{s_i, y_i}.
    """
    k = len(s_hist)
    if k == 0:
        return 1.0

    # Orthonormal basis Q for span(s_0, ..., s_{k-1}, y_0, ..., y_{k-1})
    cols = np.column_stack(list(s_hist) + list(y_hist))
    Q, _ = np.linalg.qr(cols, mode="reduced")
    r = Q.shape[1]

    # Build the r x r matrix H_sub = Q^T H_k Q by applying two-loop recursion to Q
    H_sub = np.empty((r, r), dtype=Q.dtype)
    for j in range(r):
        H_sub[:, j] = Q.T @ (-_two_loop_direction(Q[:, j], s_hist, y_hist, rho_hist, gamma))

    eigs = np.linalg.eigvalsh(0.5 * (H_sub + H_sub.T))
    # Include the untouched orthogonal complement eigenvalue (gamma)
    lam_min = min(float(np.min(eigs)), gamma)
    lam_max = max(float(np.max(eigs)), gamma)
    if lam_min <= 0.0:
        return float("inf")
    return lam_max / lam_min


def minimize_two_sided_lbfgs(
    fun: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    x0: np.ndarray,
    m: int = 10,
    eps: float = 1e-6,
    M: float = 1e6,
    tol: float = 1e-8,
    max_iter: int = 5000,
    c1: float = 1e-4,
    c2: float = 0.9,
    track_kappa: bool = False,
) -> OptimizeResult:
    """
    Minimize a smooth objective function using Two-Sided L-BFGS.

    Parameters
    ----------
    fun : callable
        Objective returning ``(f(x), grad(x))``.
    x0 : np.ndarray
        Initial point.
    m : int, default=10
        Memory depth (maximum number of stored curvature pairs).
    eps : float, default=1e-6
        Lower curvature floor: ``y^T s / ||s||^2 >= eps``.
    M : float, default=1e6
        Upper curvature ceiling: ``||y||^2 / (y^T s) <= M``.
    tol : float, default=1e-8
        Stopping tolerance on ``||grad||_2``.
    max_iter : int, default=5000
        Maximum number of iterations.
    c1, c2 : float
        Strong Wolfe line search parameters (``0 < c1 < c2 < 1``).
    track_kappa : bool, default=False
        If True, track the exact peak condition number ``max_k kappa_2(H_{k+1})``.
    """
    if not (0.0 < eps < M):
        raise ValueError("Require 0 < eps < M.")

    x = np.array(x0, dtype=np.float64, copy=True)
    f, g = fun(x)
    f = float(f)
    g = np.asarray(g, dtype=np.float64)
    nfev = 1

    s_hist: deque[np.ndarray] = deque(maxlen=m)
    y_hist: deque[np.ndarray] = deque(maxlen=m)
    rho_hist: deque[float] = deque(maxlen=m)

    gamma = 1.0
    n_skips = 0
    last_skip: Optional[int] = None
    max_kappa: Optional[float] = 1.0 if track_kappa else None

    for k in range(1, max_iter + 1):
        g_norm = float(np.linalg.norm(g))
        if g_norm <= tol:
            return OptimizeResult(
                x=x, f=f, g_norm=g_norm, iters=k - 1, nfev=nfev,
                success=True, message="Converged (gradient norm <= tol).",
                n_skips=n_skips, last_skip=last_skip, max_kappa=max_kappa,
            )

        d = _two_loop_direction(g, s_hist, y_hist, rho_hist, gamma)
        if float(np.dot(g, d)) >= 0.0:
            d = -g

        alpha, f_new, g_new, ls_fev = _strong_wolfe_line_search(
            fun, x, f, g, d, c1=c1, c2=c2
        )
        nfev += ls_fev

        s = alpha * d
        y = g_new - g
        sy = float(np.dot(s, y))
        ss = float(np.dot(s, s))
        yy = float(np.dot(y, y))

        # Two-sided geometric envelope check
        lower_ok = (ss > 0.0) and (sy / ss >= eps)
        upper_ok = (sy > 0.0) and (yy / sy <= M)

        if lower_ok and upper_ok:
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / sy)
            # Clipped Oren-Spedicato initial scaling
            gamma_raw = sy / yy
            gamma = float(np.clip(gamma_raw, 1.0 / M, 1.0 / eps))
        else:
            n_skips += 1
            last_skip = k

        if track_kappa:
            kappa_k = _estimate_kappa_h(s_hist, y_hist, rho_hist, gamma)
            if max_kappa is None or kappa_k > max_kappa:
                max_kappa = kappa_k

        x = x + s
        f, g = f_new, g_new

    g_norm = float(np.linalg.norm(g))
    return OptimizeResult(
        x=x, f=f, g_norm=g_norm, iters=max_iter, nfev=nfev,
        success=(g_norm <= tol),
        message="Reached max_iter.",
        n_skips=n_skips, last_skip=last_skip, max_kappa=max_kappa,
    )

if __name__ == "__main__":
    from scipy.optimize import OptimizeResult, minimize

    def two_sided_lbfgs(
        fun,
        x0,
        args=(),
        jac=None,
        callback=None,
        m=10,
        eps=1e-6,
        M=1e6,
        gtol=1e-8,
        maxiter=5000,
        c1=1e-4,
        c2=0.9,
        track_kappa=False,
        **unknown_options,
    ):
        """Drop-in ``method`` callable for ``scipy.optimize.minimize``."""
        x0 = np.asarray(x0, dtype=np.float64)

        if jac is True:
            def fun_and_grad(x):
                f, g = fun(x, *args)
                return float(f), np.asarray(g, dtype=np.float64)
        elif callable(jac):
            def fun_and_grad(x):
                f = fun(x, *args)
                g = jac(x, *args)
                return float(f), np.asarray(g, dtype=np.float64)
        else:
            raise ValueError(
                "two_sided_lbfgs requires `jac=True` (fun returns (f, g)) "
                "or a callable `jac`."
            )

        res = minimize_two_sided_lbfgs(
            fun_and_grad,
            x0,
            m=m,
            eps=eps,
            M=M,
            tol=gtol,
            max_iter=maxiter,
            c1=c1,
            c2=c2,
            track_kappa=track_kappa,
        )

        return OptimizeResult(
            x=res.x,
            fun=res.f,
            nit=res.iters,
            nfev=res.nfev,
            njev=res.nfev,
            success=res.success,
            message=res.message,
            n_skips=res.n_skips,
            last_skip=res.last_skip,
            max_kappa=res.max_kappa,
        )

    # --- Test 1: 10-D Rosenbrock via SciPy ---
    def rosenbrock(x):
        f = np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)
        g = np.zeros_like(x)
        g[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
        g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
        return float(f), g

    res = minimize(
        rosenbrock,
        np.full(10, -1.2),
        jac=True,
        method=two_sided_lbfgs,
        options={"m": 10, "eps": 1e-6, "M": 1e6, "gtol": 1e-8, "track_kappa": True},
    )
    print("Rosenbrock:", res.success, f"iters={res.nit}", f"skips={res.n_skips}", f"max_kappa={res.max_kappa:.2e}")
    assert res.success and np.allclose(res.x, 1.0, atol=1e-5)

    # --- Test 2: Ill-conditioned quadratic ---
    A = np.diag([1.0, 10.0, 100.0, 1000.0])
    res_q = minimize(
        lambda x: (0.5 * float(x @ (A @ x)), A @ x),
        np.ones(4),
        jac=True,
        method=two_sided_lbfgs,
        options={"m": 10, "eps": 1e-6, "M": 1e6, "gtol": 1e-8, "track_kappa": True},
    )
    print("Quadratic:", res_q.success, f"iters={res_q.nit}", f"max_kappa={res_q.max_kappa:.2e}")
    assert res_q.success and np.allclose(res_q.x, 0.0, atol=1e-7)

    # --- Test 3: Verify tight envelope triggers skips ---
    res_tight = minimize(
        rosenbrock,
        np.full(10, -1.2),
        jac=True,
        method=two_sided_lbfgs,
        options={"m": 10, "eps": 10.0, "M": 1e6, "gtol": 1e-8},
    )
    print("Tight envelope:", f"skips={res_tight.n_skips}", f"last_skip={res_tight.last_skip}")
    assert res_tight.n_skips > 0 and res_tight.last_skip is not None

    print("All tests passed.")
    
