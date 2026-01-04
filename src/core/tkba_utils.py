import numpy as np
import torch

def gaussian_kernel(x, w, sigma):
    """
    Calculates Gaussian Kernel.
    MATLAB: exp(-nrm/(2*sig^2))
    """
    # x: (D,) or (1, D), w: (N, D)
    if x.ndim == 1:
        x = x[np.newaxis, :]
    
    # Squared Euclidean distance
    diff = x - w
    norm_sq = np.sum(diff**2, axis=1)
    
    return np.exp(-norm_sq / (2 * sigma**2))

def cim(x, w, sigma):
    """
    Correntropy Induced Metric (CIM).
    Robust distance metric based on Gaussian Kernel.
    Refactored to use Euclidean distance (Sum of Squares) for strict high-dimensional matching.
    """
    # x: (D,), w: (N, D)
    if w.ndim == 1:
        w = w[np.newaxis, :]
        
    # Euclidean-based Gaussian Kernel
    diff = x - w # (N, D) broadcasted
    
    # Use SUM instead of MEAN to enforce structural similarity in high dimensions
    dist_sq = np.sum(diff**2, axis=1)
    
    # Gaussian similarity: 1.0 (Identical) -> 0.0 (Far)
    g_kernel = np.exp(-dist_sq / (2 * sigma**2))
    
    # Metric Distance: 0.0 (Identical) -> 1.0 (Far)
    val = np.abs(1.0 - g_kernel)
    return np.sqrt(val)

def cim_torch(x, w, sigma):
    """
    PyTorch implementation of Correntropy Induced Metric (CIM).
    x: (1, D) Tensor
    w: (N, D) Tensor
    """
    # Squared Euclidean Distance
    diff = x - w # (N, D)
    dist_sq = torch.sum(diff**2, dim=1) # (N,)
    
    g_kernel = torch.exp(-dist_sq / (2 * sigma**2))
    
    val = torch.abs(1.0 - g_kernel)
    return torch.sqrt(val)

def kernel_bayes_rule(pattern, weight, count_cluster, sigma, kbr_sigma):
    """
    Selects the best cluster using Kernel Bayes Rule.
    Returns posterior probabilities for each cluster.
    """
    
    # pattern: (D,)
    # weight: (N, D)
    # count_cluster: (N,)
    
    N = len(weight)
    if N == 0: return []
    
    # Prior Probability (Empirical)
    total_counts = np.sum(count_cluster)
    if total_counts == 0:
        prior = np.ones(N) / N
    else:
        prior = count_cluster / total_counts
    likelihood = gaussian_kernel(pattern, weight, kbr_sigma)
    
    posterior = likelihood * prior
    
    # Normalize
    if np.sum(posterior) > 0:
        posterior /= np.sum(posterior)
        
    return posterior
