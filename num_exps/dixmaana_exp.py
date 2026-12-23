import numpy as np
import matplotlib.pyplot as plt

# 1. DIXMAANA Problem Definition
def dixmaana(x):
    n = len(x)
    val = 1.0
    # Term 1
    for i in range(1, n + 1):
        val += 1.0 * (x[i-1]**2) * ((i / n)**2)
    # Term 2
    for i in range(1, n):
        val += 1.0 * (x[i-1]**2) * (x[i] + x[i]**2)**2 * ((i / n)**2)
    return val

def dixmaana_grad(x):
    n = len(x)
    g = np.zeros_like(x)
    
    # Gradient computation matching the objective structure
    for i in range(1, n + 1):
        g[i-1] += 2.0 * 1.0 * x[i-1] * ((i / n)**2)
        
    for i in range(1, n):
        # Contribution from Term 2 index i
        g[i-1] += 2.0 * 1.0 * x[i-1] * (x[i] + x[i]**2)**2 * ((i / n)**2)
        g[i] += 1.0 * (x[i-1]**2) * 2.0 * (x[i] + x[i]**2) * (1.0 + 2.0 * x[i]) * ((i / n)**2)
        
    return g

# Standard L-BFGS Two-Loop Recursion
def lbfgs_matvec(v, S, Y, rho, gamma_0):
    if len(S) == 0:
        return gamma_0 * v
    q = np.copy(v)
    alphas = []
    for s, y, r in zip(reversed(S), reversed(Y), reversed(rho)):
        alpha = r * np.dot(s, q)
        alphas.append(alpha)
        q -= alpha * y
    r_vec = gamma_0 * q
    for s, y, r, alpha in zip(S, Y, rho, reversed(alphas)):
        beta = r * np.dot(y, r_vec)
        r_vec += s * (alpha - beta)
    return r_vec

# Backtracking Line Search with Metric Instrumentation
def instrumented_line_search(x, p, f, grad, g_init, c1=1e-4):
    alpha = 1.0
    phi_0 = f(x)
    derphi_0 = np.dot(g_init, p)
    
    fevals = 1
    max_backtrack = 40
    
    for _ in range(max_backtrack):
        x_next = x + alpha * p
        fevals += 1
        if f(x_next) <= phi_0 + c1 * alpha * derphi_0:
            return alpha, fevals
        alpha *= 0.5
        
    return alpha, fevals

# 2. Optimization Loop for Benchmarking
def run_benchmark(variant="standard", n=50, max_iter=300, epsilon=1e-3, M=500.0):
    # Non-standard initialization to create an ill-conditioned path
    x = np.ones(n) * 2.5 
    m = 8
    tau = 1e-4
    
    S, Y, rho = [], [], []
    gamma = 1.0
    
    history_cos = []
    history_fevals = []
    
    for k in range(max_iter):
        g = dixmaana_grad(x)
        g_norm = np.linalg.norm(g)
        
        if g_norm < tau:
            break
            
        # Compute L-BFGS Search Direction
        p = -lbfgs_matvec(g, S, Y, rho, gamma)
        p_norm = np.linalg.norm(p)
        
        # Calculate Orthogonality Metric: cos(theta_k)
        cos_theta = -np.dot(g, p) / (g_norm * p_norm)
        # Numerical clip to bound any floating-point anomalies
        cos_theta = np.clip(cos_theta, -1.0, 1.0) 
        history_cos.append(cos_theta)
        
        # Execute Line Search and capture evaluation complexity cost
        alpha, fevals = instrumented_line_search(x, p, dixmaana, dixmaana_grad, g)
        history_fevals.append(fevals)
        
        # Apply step update
        x_next = x + alpha * p
        g_next = dixmaana_grad(x_next)
        s_k = x_next - x
        y_k = g_next - g
        
        s_norm_sq = np.dot(s_k, s_k)
        y_norm_sq = np.dot(y_k, y_k)
        ys = np.dot(y_k, s_k)
        
        # Buffer update management rules
        if variant == "standard":
            if ys > 1e-10:
                if len(S) == m:
                    S.pop(0); Y.pop(0); rho.pop(0)
                S.append(s_k); Y.append(y_k); rho.append(1.0 / ys)
                gamma = ys / y_norm_sq
                
        elif variant == "two-sided":
            if (s_norm_sq > 0) and (ys / s_norm_sq >= epsilon) and (y_norm_sq / ys <= M):
                if len(S) == m:
                    S.pop(0); Y.pop(0); rho.pop(0)
                S.append(s_k); Y.append(y_k); rho.append(1.0 / ys)
                gamma = ys / y_norm_sq
            else:
                # Skip Update: Protect history buffer queues from destabilization
                pass
                
        x = x_next
        
    return history_cos, history_fevals

# Run DIXMAANA experiments
cos_std, fevals_std = run_benchmark(variant="standard")
cos_two, fevals_two = run_benchmark(variant="two-sided")

# 3. Visualization and Performance Plotting
plt.figure(figsize=(14, 5))

# Plot 1: Orthogonality Metric Evolution over time
plt.subplot(1, 2, 1)
plt.plot(cos_std, label='Standard L-BFGS', color='crimson', linestyle='--')
plt.plot(cos_two, label='Two-Sided L-BFGS', color='dodgerblue', linewidth=2)
plt.axhline(y=0.01, color='black', linestyle=':', label='Near-Orthogonal Failure Limit')
plt.xlabel('Iteration ($k$)')
plt.ylabel(r'Search Direction Quality $\cos(\theta_k)$')
plt.title('Search Direction Degeneration Behavior')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)

# Plot 2: Histogram of Line-Search Evaluation Overhead Counts
plt.subplot(1, 2, 2)
# Define static bins to catch long-tail distribution differences cleanly
bins = np.arange(0, 35, 2)
plt.hist(fevals_std, bins=bins, alpha=0.6, label='Standard L-BFGS', color='crimson', edgecolor='black', hatch='//')
plt.hist(fevals_two, bins=bins, alpha=0.7, label='Two-Sided L-BFGS', color='dodgerblue', edgecolor='black')
plt.xlabel('Function Evaluations per Line-Search Step')
plt.ylabel('Frequency Count')
plt.title('Line-Search Backtracking Computational Efficiency')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()
