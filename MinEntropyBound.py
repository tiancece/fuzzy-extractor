import numpy as np
import math
import sys
from scipy.special import gammaln, logsumexp, comb

def entropy_bound(n, k, ps, binwidth):
    # check the length of ps
    n = int(n)
    k = int(k)
    num_blocks = math.floor(len(ps) / n)
    if num_blocks == 0:
        return float('nan')

    minEntropy = 0.0

    # Iterate over ECC blocks
    for i in range(num_blocks):
        # Build Histogram
        hist_vals = np.array([1.0])
        hist_offset = 0.0

        # Looking at probabilities of ith codeword
        start_idx = i * n
        end_idx = (i + 1) * n
        block_ps = ps[start_idx:end_idx]

        for p in block_ps:
            if p == 0 or p == 1:
                continue
            
            # Calculate log2-probabilities and bins
            x = np.log2([p, 1-p])
            n_bins = math.ceil((np.max(x) - np.min(x)) / binwidth)
            hist_offset = hist_offset + np.max(x)

            # convolve the histogram
            if n_bins <= 1:
                hist_vals = hist_vals * 2.0
            else:
                hist_p = np.zeros(n_bins)
                hist_p[0] = 1
                hist_p[-1] = 1
                hist_vals = np.convolve(hist_vals, hist_p)

        values_required = 2.0 ** math.floor(n - k)
        j = len(hist_vals) - 1 
        prob_accum = 0.0

        # Calculate prob_accum
        while values_required > 0 and j >= 0:
            if hist_vals[j] != 0:
                cnt_new = min(hist_vals[j], values_required)
                q = n * binwidth / 2.0
                prob_accum = prob_accum + cnt_new * (2.0 ** (hist_offset + q))
                values_required = values_required - cnt_new
            j = j - 1
            hist_offset = hist_offset - binwidth
        
        # Avoid log2(0)
        if prob_accum > 0:
            minEntropy = minEntropy - np.log2(prob_accum)
        else:
            # Should not happen theoretically if required values are met
            minEntropy = float('inf') 

    return minEntropy

def entropy_bound_iid_long(n, k, p_iid):
    n = float(n)
    k = float(k)
    
    if p_iid < 0.5:
        p_iid = 1 - p_iid
    
    # Using natural log for calculation consistent with numpy
    log_remaining = (n - k) * np.log(2)
    weight = 0
    log_H_terms = []
    
    # Compare within the logarithmic domain to avoid overflow caused by applying exp to extremely large values
    while log_remaining > np.log(1e-10):
        log_new = gammaln(n + 1) - gammaln(weight + 1) - gammaln(n - weight + 1)
        
        log_term = log_new + weight * np.log(1 - p_iid) + (n - weight) * np.log(p_iid)
        log_H_terms.append(log_term)
        weight = weight + 1
        
        # Update log_remaining using log domain subtraction
        # Use np.log1p(-exp(...)) for precision    
        diff = log_new - log_remaining
        if diff >= 0: 
            log_remaining = -float('inf')
        else:
            log_remaining = log_remaining + np.log1p(-np.exp(diff))
        
        if weight > n or np.isinf(log_remaining):
            break
            
    # logsumexp
    if not log_H_terms:
        return 0.0

    log_H_terms = np.array(log_H_terms)
    max_log = np.max(log_H_terms)
    log_H = max_log + np.log(np.sum(np.exp(log_H_terms - max_log)))
    
    lower_bound = -log_H / np.log(2) # Convert ln to log2
    return lower_bound

def entropy_bound_iid(n, k, p_iid):
    n = float(n)
    k = float(k)
    
    if p_iid < 0.5:
        p_iid = 1 - p_iid
    
    remaining = 2.0**(n - k)
    weight = 0
    log_terms = []
    
    while remaining > 0:
        new_val = comb(n, weight)
        
        if new_val > remaining:
            new_val = remaining
            
        if new_val > 0:
            log_term = np.log(new_val) + weight * np.log(1 - p_iid) + (n - weight) * np.log(p_iid)
            log_terms.append(log_term)
        
        weight = weight + 1
        remaining = remaining - new_val
        
        if weight > n:
            break
    
    if not log_terms:
        return 0.0
    
    # overflow protection
    log_terms = np.array(log_terms)
    max_log = np.max(log_terms)
    H = np.exp(max_log) * np.sum(np.exp(log_terms - max_log))
    
    lower_bound = -np.log2(H)
    return lower_bound


