#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Problem 2b: Inverse Iteration with Shift
Use inverse iteration (with shift) to compute eigenvalues and eigenvectors of matrix A
"""

import numpy as np

# Given 5×5 matrix A
A = np.array([
    [-53,  138,  -78,   37,  -40],
    [-84,  124,   -3,   32,  -50],
    [-84,  108,   13,   32,  -50],
    [-78,  156,  -36,   60,  -80],
    [-105, 120,   45,   35,  -64]
])

print("="*70)
print("Problem 2b: Inverse Iteration with Shift")
print("="*70)
print("\nMatrix A:")
print(A)

def inverse_iteration(A, sigma, x0, tol=1e-12, max_iter=1000, verbose=False):
    """
    Inverse iteration (with shift): Compute eigenvalue and eigenvector of A near shift σ
    
    Parameters:
        A: Input matrix
        sigma: Shift parameter
        x0: Initial vector
        tol: Convergence tolerance
        max_iter: Maximum number of iterations
        verbose: Whether to display detailed iteration process
    
    Returns:
        lambda_k: Found eigenvalue
        v_k: Corresponding eigenvector (normalized)
        iterations: Number of iterations
    """
    n = A.shape[0]
    I = np.eye(n)
    
    # Normalize initial vector
    x = x0 / np.linalg.norm(x0)
    iterations = 0
    
    if verbose:
        print(f"\nShift σ = {sigma}")
        print(f"Initial vector x0 = {x0}")
        print(f"Convergence tolerance: {tol}")
        print("\nStarting iteration...")
    
    for k in range(max_iter):
        try:
            # Solve (A - σI) * y = x
            # This is equivalent to computing (A - σI)^(-1) * x
            y = np.linalg.solve(A - sigma * I, x)
        except np.linalg.LinAlgError:
            # If matrix is singular, use pseudoinverse
            if verbose:
                print(f"Warning: (A - σI) is nearly singular, using pseudoinverse")
            y = np.linalg.pinv(A - sigma * I) @ x
        
        # Compute norm of y
        y_norm = np.linalg.norm(y)
        
        # Stopping criterion 1: Check if norm of y is too small (prevent division by zero and numerical instability)
        if y_norm < tol:
            if verbose:
                print(f"Iteration {k+1}: Norm of y too small ({y_norm:.2e}), stopping")
            break
        
        # Normalize to get new iteration vector
        x_new = y / y_norm
        
        # Compute change in iteration vector (main stopping criterion)
        error = np.linalg.norm(x_new - x)
        
        if verbose and (k < 5 or k % 20 == 0 or error < tol):
            # Compute current eigenvalue estimate (Rayleigh quotient)
            lambda_est = np.dot(x, A @ x)
            print(f"Iteration {k+1:4d}: λ ≈ {lambda_est:15.10f}, error = {error:.2e}")
        
        # Update vector
        x = x_new
        iterations += 1
        
        # Stopping criterion 2: Check if eigenvector has converged (main stopping criterion)
        # Uses the same stopping criterion as Problem 2a: ||x_{k+1} - x_k|| < tol
        # This ensures the eigenvector has converged to high precision
        if error < tol:
            if verbose:
                print(f"\nConverged! Reached tolerance {tol} after {iterations} iterations")
            break
    
    # Compute final eigenvalue (Rayleigh quotient)
    lambda_k = np.dot(x, A @ x)
    
    return lambda_k, x, iterations

# Use initial point x0 = e1 = [1, 0, 0, 0, 0]^T
x0 = np.array([1, 0, 0, 0, 0])

# Shift values to test
shifts = [-25, 0, 10, 25, 50]

print("\n" + "="*70)
print("Performing inverse iteration for each shift value...")
print("="*70)
print("\nShift values: σ ∈ {-25, 0, 10, 25, 50}")
print("\nNote: Inverse iteration converges to the eigenvalue closest to shift σ")
print("="*70)

results = []

for sigma in shifts:
    print(f"\n{'='*70}")
    print(f"Shift σ = {sigma}")
    print(f"{'='*70}")
    
    # Run inverse iteration
    lambda_k, v_k, iters = inverse_iteration(A, sigma, x0, tol=1e-12, max_iter=1000, verbose=False)
    
    results.append((sigma, lambda_k, v_k, iters))
    
    print(f"Found eigenvalue: λ = {lambda_k:.12f}")
    print(f"Corresponding eigenvector (normalized):")
    print("v = [", end="")
    for i, val in enumerate(v_k):
        if i < len(v_k) - 1:
            print(f"{val:12.8f}, ", end="")
        else:
            print(f"{val:12.8f}", end="")
    print("]^T")
    print(f"Or in column vector form:")
    for i, val in enumerate(v_k):
        print(f"  v[{i}] = {val:12.8f}")
    print(f"Number of iterations: {iters}")
    
    # Verification
    Av = A @ v_k
    lambdav = lambda_k * v_k
    error = np.linalg.norm(Av - lambdav)
    print(f"Verification error ||A*v - λ*v|| = {error:.2e}")

# Summary
print("\n" + "="*70)
print("Results Summary:")
print("="*70)
print(f"{'Shift σ':<10} {'Eigenvalue λ':<20} {'Iterations':<10}")
print("-"*70)
for sigma, lambda_k, v_k, iters in results:
    print(f"{sigma:<10} {lambda_k:<20.12f} {iters:<10}")

print("\n" + "="*70)
print("All Eigenvectors:")
print("="*70)
for sigma, lambda_k, v_k, iters in results:
    print(f"\nShift σ = {sigma}, eigenvalue λ = {lambda_k:.12f}:")
    print("v = [", end="")
    for i, val in enumerate(v_k):
        if i < len(v_k) - 1:
            print(f"{val:12.8f}, ", end="")
        else:
            print(f"{val:12.8f}", end="")
    print("]^T")

# Comparison with all eigenvalues
print("\n" + "="*70)
print("Comparison with All Eigenvalues:")
print("="*70)
all_eigenvalues = np.linalg.eigvals(A)
all_eigenvalues = np.real(all_eigenvalues)  # Take real part
all_eigenvalues = np.sort(all_eigenvalues)

print("All eigenvalues of matrix A (sorted from smallest to largest):")
for i, lam in enumerate(all_eigenvalues, 1):
    print(f"  λ{i} = {lam:.12f}")

print("\nEach shift finds eigenvalue corresponding to the true eigenvalue:")
for sigma, lambda_k, v_k, iters in results:
    # Find closest eigenvalue
    closest_idx = np.argmin(np.abs(all_eigenvalues - lambda_k))
    closest_eigenvalue = all_eigenvalues[closest_idx]
    distance = abs(lambda_k - closest_eigenvalue)
    print(f"  σ = {sigma:3d}: found λ ≈ {lambda_k:.12f} (closest to true eigenvalue λ{closest_idx+1} = {closest_eigenvalue:.12f}, difference = {distance:.2e})")

print("\n" + "="*70)
print("Stopping Criterion Explanation:")
print("="*70)
print("""
Stopping criterion: ||x_{k+1} - x_k|| < 10^-12

Uses the same stopping criterion as Problem 2a, because:
1. Both methods are iterative methods and should use a unified convergence criterion
2. This criterion ensures the eigenvector has converged to high precision (12 significant digits)
3. The eigenvalue is computed via Rayleigh quotient, so when the eigenvector converges, 
   the eigenvalue is also sufficiently accurate

Why use the same stopping criterion as 2a?
- Power method and inverse iteration are both linearly convergent iterative methods
- They both aim to find eigenvectors, so they should use the same convergence criterion
- A unified stopping criterion facilitates comparison of different methods' performance
""")

print("\n" + "="*70)
print("Analysis:")
print("="*70)
print("""
How inverse iteration works:
1. For shift σ, iterate (A - σI)^(-1) * x
2. This converges to the eigenvalue closest to σ
3. Convergence rate depends on the ratio |λᵢ - σ| / |λⱼ - σ| (j≠i)

Observations:
- The closer shift σ is to an eigenvalue, the faster convergence to that eigenvalue
- If shift σ equals an eigenvalue exactly, matrix (A - σI) becomes singular
- Different shifts can help find different eigenvalues
""")

print("\n" + "="*70)
print("Complete!")
print("="*70)
