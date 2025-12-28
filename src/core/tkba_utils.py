import numpy as np
import torch

def gaussian_kernel(x, w, sigma):
    if x.ndim == 1:
        x = x[np.newaxis, :]
    
    diff = x - w
    norm_sq = np.sum(diff**2, axis=1)
    
    return np.exp(-norm_sq / (2 * sigma**2))

def cim(x, w, sigma):
    if w.ndim == 1:
        w = w[np.newaxis, :]
        
    diff = x - w
    
    dist_sq = np.sum(diff**2, axis=1)
    
    g_kernel = np.exp(-dist_sq / (2 * sigma**2))
    
    val = np.abs(1.0 - g_kernel)
    return np.sqrt(val)

def cim_torch(x, w, sigma):
    diff = x - w
    dist_sq = torch.sum(diff**2, dim=1)
    
    g_kernel = torch.exp(-dist_sq / (2 * sigma**2))
    
    val = torch.abs(1.0 - g_kernel)
    return torch.sqrt(val)

def kernel_bayes_rule(pattern, weight, count_cluster, sigma, kbr_sigma):
    
    N = len(weight)
    if N == 0: return []
    
    total_counts = np.sum(count_cluster)
    if total_counts == 0:
        prior = np.ones(N) / N
    else:
        prior = count_cluster / total_counts
    likelihood = gaussian_kernel(pattern, weight, kbr_sigma)
    
    posterior = likelihood * prior
    
    if np.sum(posterior) > 0:
        posterior /= np.sum(posterior)
        
    return posterior