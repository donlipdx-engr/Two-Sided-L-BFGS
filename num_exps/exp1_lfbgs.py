import numpy as np
import matplotlib.pyplot as plt

# 1. High-dimensional Rosenbrock Function and Gradient
def rosenbrock(x):
    return sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1.0 - x[:-1])**2)

def rosenbrock_grad(x):
    g = np.zeros_like(x)
    g[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1]**2) - 2.0 * (1.0 - x[:-1])
    g[1:] += 200.0 * (x[1:] - x[:-1]**2)
    return g

# Two-loop recursion to compute H_k * v
def lbfgs_matvec(v, S, Y, rho, gamma_0):
    if len(S) == 0:
        return gamma_0 * v
    
    q = np.copy(v)
    alphas = []
    # Backward pass
    for s, y, r in zip(reversed(S), reversed(Y), reversed(rho)):
        alpha = r * np.dot(s, q)
        alphas.append(alpha)
        q -= alpha * y
        
    # Initial Hessian scaling multiplication
    r_vec = gamma_0 * q
    
    # Forward pass
    for s, y, r, alpha in zip(S, Y, rho, reversed(alphas)):
        beta = r * np.dot(y, r_vec)
        r_vec += s * (alpha - beta)
        
    return r_vec

# Rigorous: Build explicit dense H_k operator to find exact condition numbers
def compute_exact_cond(S, Y, rho, gamma_0, n):
    if len(S) == 0:
        return 1.0
    
    # Build H_k column by column by passing identity vectors through the two-loop recursion
    H = np.zeros((n, n))
    I = np.eye(n)
    for i in range(n):
        H[:, i] = lbfgs_matvec(I[:, i], S, Y, rho, gamma_0)
        
    # Ensure symmetry to protect against roundoff float errors before computing eigenvalues
    H = 0.5 * (H + H.T)
    eigenvalues = np.linalg.eigvalsh(H)
    
    # Condition number is the ratio of max to min eigenvalue
    return np.max(eigenvalues) / np.max([np.min(eigenvalues), 1e-14])

# Robust Backtracking Line Search satisfying Armijo Condition
def line_search_armijo(x, p, f, grad, g_init, c1=1e-4):
    alpha = 1.0
    phi_0 = f(x)
    derphi_0 = np.dot(g_init, p)  # Must be negative for a descent direction
    
    for _ in range(30):
        x_next = x + alpha * p
        if f(x_next) <= phi_0 + c1 * alpha * derphi_0:
            return alpha
        alpha *= 0.5
    return alpha  # Returns safe minimum step size if backtracking bottoms out

# 2. Main Optimization Routine
def optimize_rosenbrock(variant="standard", n=100, max_iter=150, epsilon=1e-4, M=1e3):
    # Hard Rosenbrock initialization standard
    x = np.array([-1.2 if i % 2 == 0 else 1.0 for i in range(n)]) 
    m = 10
    tau = 1e-4
    
    S, Y, rho = [], [], []
    gamma = 1.0
    
    history_cond = []
    history_grad_norm = []
    
    for k in range(max_iter):
        g = rosenbrock_grad(x)
        g_norm = np.linalg.norm(g)
        history_grad_norm.append(g_norm)
        
        # Rigorous condition number logging
        cond = compute_exact_cond(S, Y, rho, gamma, n)
        history_cond.append(cond)
        
        if g_norm < tau:
            break
            
        # Compute descent direction (p = -H_k * g)
        p = -lbfgs_matvec(g, S, Y, rho, gamma)
        
        # Line search
        alpha = line_search_armijo(x, p, rosenbrock, rosenbrock_grad, g)
        
        # Step update
        x_next = x + alpha * p
        g_next = rosenbrock_grad(x_next)
        s_k = x_next - x
        y_k = g_next - g
        
        # Metric evaluations
        s_norm_sq = np.dot(s_k, s_k)
        y_norm_sq = np.dot(y_k, y_k)
        ys = np.dot(y_k, s_k)
        
        if variant == "standard":
            if ys > 1e-10:
                if len(S) == m:
                    S.pop(0); Y.pop(0); rho.pop(0)
                S.append(s_k); Y.append(y_k); rho.append(1.0 / ys)
                gamma = ys / y_norm_sq
        
        elif variant == "two-sided":
            # Guard filter checking both lower bound and upper bound conditions
            if (s_norm_sq > 0) and (ys / s_norm_sq >= epsilon) and (y_norm_sq / ys <= M):
                if len(S) == m:
                    S.pop(0); Y.pop(0); rho.pop(0)
                S.append(s_k); Y.append(y_k); rho.append(1.0 / ys)
                gamma = ys / y_norm_sq
            else:
                # Skip Update: Carry forward existing buffer and old gamma factor
                pass
                
        x = x_next
        
    return history_cond, history_grad_norm

# Run simulations
cond_std, grad_std = optimize_rosenbrock(variant="standard")
cond_two, grad_two = optimize_rosenbrock(variant="two-sided")

# 3. Plotting Results
plt.figure(figsize=(14, 5))

# Plot 1: Condition Number Tracking
plt.subplot(1, 2, 1)
plt.plot(cond_std, label='Standard L-BFGS', color='crimson', linestyle='--')
plt.plot(cond_two, label='Two-Sided L-BFGS', color='dodgerblue', linewidth=2)
plt.yscale('log')
# Show the bounding ceiling derived from your paper parameters
plt.axhline(y=1e4, color='black', linestyle=':', label='Safeguard Boundary ceiling ($M$)')
plt.xlabel('Iteration ($k$)')
plt.ylabel('Exact Inverse Hessian Condition Number $\kappa(H_k)$')
plt.title('Condition Number Operator Stability')
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.2)

# Plot 2: Optimality Gap Tracking
plt.subplot(1, 2, 2)
plt.plot(grad_std, label='Standard L-BFGS', color='crimson', linestyle='--')
plt.plot(grad_two, label='Two-Sided L-BFGS', color='dodgerblue', linewidth=2)
plt.yscale('log')
plt.xlabel('Iteration ($k$)')
plt.ylabel('Optimality Gap $\| \\nabla f(x_k)\|$')
plt.title('Convergence Profile Matrix Stagnation Bypass')
plt.legend()
plt.grid(False, which="both", ls="-", alpha=0.2)

plt.tight_layout()
plt.show()
