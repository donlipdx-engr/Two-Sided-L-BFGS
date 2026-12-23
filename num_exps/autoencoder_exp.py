import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import time
import matplotlib.pyplot as plt
import numpy as np

# Set random seed for repeatability
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Load MNIST Dataset (Flattened to vectors of size 784)
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)

# Using a subset of 10,000 images for full-batch optimization stability
indices = torch.arange(10000)
train_subset = torch.utils.data.Subset(train_dataset, indices)
train_loader = torch.utils.data.DataLoader(train_subset, batch_size=10000, shuffle=False)

# Extract full batch data onto device
for X_train, _ in train_loader:
    X_train = X_train.view(X_train.size(0), -1).to(device)

# 2. Define Deep Autoencoder Architecture
class DeepAutoencoder(nn.Module):
    def __init__(self):
        super(DeepAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(784, 128), nn.ReLU(),
            nn.Linear(128, 64),  nn.ReLU(),
            nn.Linear(64, 32)
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),   nn.ReLU(),
            nn.Linear(64, 128),  nn.ReLU(),
            nn.Linear(128, 784)
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

criterion = nn.MSELoss()

# 3. Vector Helper Functions for Custom L-BFGS Optimization
def get_weights_and_grads(model):
    weights, grads = [], []
    for param in model.parameters():
        weights.append(param.data.view(-1))
        if param.grad is not None:
            grads.append(param.grad.data.view(-1))
    return torch.cat(weights), torch.cat(grads)

def set_weights(model, flat_weights):
    idx = 0
    for param in model.parameters():
        numel = param.numel()
        param.data.copy_(flat_weights[idx:idx+numel].view(param.size()))
        idx += numel

def lbfgs_matvec_torch(v, S, Y, rho, gamma_0):
    if len(S) == 0:
        return gamma_0 * v
    q = v.clone()
    alphas = []
    for s, y, r in zip(reversed(S), reversed(Y), reversed(rho)):
        alpha = r * torch.dot(s, q)
        alphas.append(alpha)
        q -= alpha * y
    r_vec = gamma_0 * q
    for s, y, r, alpha in zip(S, Y, rho, reversed(alphas)):
        beta = r * torch.dot(y, r_vec)
        r_vec += s * (alpha - beta)
    return r_vec

# Instrumented Line Search with Wall-Clock Safety
def line_search_armijo_torch(model, X, p, f_init, g_init, c1=1e-4):
    alpha = 1.0
    derphi_0 = torch.dot(g_init, p)
    w_init, _ = get_weights_and_grads(model)
    
    for _ in range(25):
        w_next = w_init + alpha * p
        set_weights(model, w_next)
        
        # Evaluate objective
        with torch.no_grad():
            outputs = model(X)
            f_next = criterion(outputs, X).item()
            
        if f_next <= f_init + c1 * alpha * derphi_0:
            return alpha
        alpha *= 0.5
    return alpha

# 4. Main Training Routine
def train_autoencoder(variant="standard", max_iter=80, epsilon=1e-3, M=200.0):
    model = DeepAutoencoder().to(device)
    m = 5
    S, Y, rho = [], [], []
    gamma = 1.0
    
    history_loss = []
    history_time = []
    
    # Pre-compute initial forward/backward pass
    outputs = model(X_train)
    loss = criterion(outputs, X_train)
    loss.backward()
    w, g = get_weights_and_grads(model)
    
    start_time = time.perf_counter()
    
    for k in range(max_iter):
        f_val = loss.item()
        g_norm = torch.norm(g).item()
        
        # Divergence / Break conditions
        if np.isnan(f_val) or np.isnan(g_norm) or f_val > 5.0:
            print(f"   [Warning] {variant.upper()} L-BFGS diverged at iteration {k}.")
            break
            
        history_loss.append(f_val)
        history_time.append(time.perf_counter() - start_time)
        
        # Direction calc
        p = -lbfgs_matvec_torch(g, S, Y, rho, gamma)
        
        # Line Search
        alpha = line_search_armijo_torch(model, X_train, p, f_val, g)
        
        # Apply updates and recalculate loss/gradients
        w_next = w + alpha * p
        set_weights(model, w_next)
        
        model.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, X_train)
        loss.backward()
        
        _, g_next = get_weights_and_grads(model)
        
        # History setup vectors
        s_k = w_next - w
        y_k = g_next - g
        
        s_norm_sq = torch.dot(s_k, s_k).item()
        y_norm_sq = torch.dot(y_k, y_k).item()
        ys = torch.dot(y_k, s_k).item()
        
        # Filtering buffer conditions
        if variant == "standard":
            if ys > 1e-9:
                if len(S) == m: S.pop(0); Y.pop(0); rho.pop(0)
                S.append(s_k); Y.append(y_k); rho.append(1.0 / ys)
                gamma = ys / y_norm_sq
        elif variant == "two-sided":
            if (s_norm_sq > 0) and (ys / s_norm_sq >= epsilon) and (y_norm_sq / ys <= M):
                if len(S) == m: S.pop(0); Y.pop(0); rho.pop(0)
                S.append(s_k); Y.append(y_k); rho.append(1.0 / ys)
                gamma = ys / y_norm_sq
        
        w, g = w_next, g_next
        
    return history_time, history_loss

# Execute Experiments
print("Starting Standard L-BFGS Training...")
time_std, loss_std = train_autoencoder(variant="standard")

print("Starting Two-Sided L-BFGS Training...")
time_two, loss_two = train_autoencoder(variant="two-sided")

# 5. Plotting Wall-Clock Results
plt.figure(figsize=(8, 5))
plt.plot(time_std, loss_std, label='Standard L-BFGS Baseline', color='crimson', linestyle='--')
plt.plot(time_two, loss_two, label='Two-Sided L-BFGS (Safeguarded)', color='dodgerblue', linewidth=2.5)
plt.yscale('log')
plt.xlabel('Wall-Clock Time (Seconds)')
plt.ylabel('Training Loss (MSE)')
plt.title('Deep Autoencoder Training Trajectory on MNIST')
plt.legend()
plt.grid(True, which="both", ls=":", alpha=0.5)
plt.tight_layout()
plt.show()
