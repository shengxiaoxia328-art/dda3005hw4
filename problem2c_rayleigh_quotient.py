#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Problem 2c: Rayleigh Quotient Iteration
Use Rayleigh quotient iteration to compute eigenvalues and eigenvectors of matrix A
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
print("Problem 2c: Rayleigh Quotient Iteration")
print("="*70)
print("\nMatrix A:")
print(A)

def rayleigh_quotient_iteration(A, x0, tol=1e-12, max_iter=100, verbose=False):
    """
    Rayleigh Quotient Iteration: Use adaptive shift inverse iteration
    
    Parameters:
        A: Input matrix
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
        print(f"\nInitial vector x0 = {x0}")
        print(f"Convergence tolerance: {tol}")
        print("\nStarting iteration...")
        print("-"*70)
    
    for k in range(max_iter):
        # Compute Rayleigh quotient as shift
        sigma = np.dot(x, A @ x)
        
        if verbose:
            print(f"Iteration {k+1}: Rayleigh quotient σ = {sigma:.12f}")
        
        try:
            # Solve (A - σI) * y = x
            y = np.linalg.solve(A - sigma * I, x)
        except np.linalg.LinAlgError:
            # If matrix is singular, we've found an eigenvalue
            if verbose:
                print(f"  (A - σI) is singular, eigenvalue found")
            break
        
        # Compute norm of y
        y_norm = np.linalg.norm(y)
        
        # Stopping criterion 1: Check if norm of y is too small (prevent division by zero and numerical instability)
        if y_norm < tol:
            if verbose:
                print(f"  Norm of y too small ({y_norm:.2e}), stopping")
            break
        
        # Normalize to get new iteration vector
        x_new = y / y_norm
        
        # Compute change in iteration vector (main stopping criterion)
        error = np.linalg.norm(x_new - x)
        
        if verbose:
            print(f"  Error = {error:.2e}")
        
        # Update vector
        x = x_new
        iterations += 1
        
        # Stopping criterion 2: Check if eigenvector has converged (main stopping criterion)
        # Uses the same stopping criterion as Problem 2a and 2b: ||x_{k+1} - x_k|| < tol
        # This ensures the eigenvector has converged to high precision
        if error < tol:
            if verbose:
                print(f"\nConverged! Reached tolerance {tol} after {iterations} iterations")
            break
    
    # Compute final eigenvalue (Rayleigh quotient)
    lambda_k = np.dot(x, A @ x)
    
    return lambda_k, x, iterations

# Use 5 different initial points: e1, e2, e3, e4, e5
initial_points = [np.eye(5)[i] for i in range(5)]

print("\n" + "="*70)
print("Performing Rayleigh quotient iteration for each initial point...")
print("="*70)
print("\nInitial points: x0 ∈ {e1, e2, e3, e4, e5}")
print("where ei is the i-th standard basis vector (i-th element is 1, others are 0)")
print("="*70)

results = []

for i, e_i in enumerate(initial_points, 1):
    print(f"\n{'='*70}")
    print(f"Initial point e{i} = {e_i}")
    print(f"{'='*70}")
    
    # Run Rayleigh quotient iteration
    lambda_k, v_k, iters = rayleigh_quotient_iteration(
        A, e_i, tol=1e-12, max_iter=100, verbose=False
    )
    
    results.append((i, lambda_k, v_k, iters))
    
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
print(f"{'Initial Point':<15} {'Eigenvalue λ':<20} {'Iterations':<10}")
print("-"*70)
for i, lambda_k, v_k, iters in results:
    print(f"e{i:<14} {lambda_k:<20.12f} {iters:<10}")

print("\n" + "="*70)
print("All Eigenvectors:")
print("="*70)
for i, lambda_k, v_k, iters in results:
    print(f"\nInitial point e{i}, eigenvalue λ = {lambda_k:.12f}:")
    print("v = [", end="")
    for j, val in enumerate(v_k):
        if j < len(v_k) - 1:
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

print("\nEach initial point finds eigenvalue corresponding to the true eigenvalue:")
for idx, (i, lambda_k, v_k, iters) in enumerate(results):
    # Find closest eigenvalue
    closest_idx = np.argmin(np.abs(all_eigenvalues - lambda_k))
    closest_eigenvalue = all_eigenvalues[closest_idx]
    distance = abs(lambda_k - closest_eigenvalue)
    print(f"  e{i}: found λ ≈ {lambda_k:.12f} (closest to true eigenvalue λ{closest_idx+1} = {closest_eigenvalue:.12f}, difference = {distance:.2e})")

print("\n" + "="*70)
print("Stopping Criterion Explanation:")
print("="*70)
print("""
Stopping criterion: ||x_{k+1} - x_k|| < 10^-12

Uses the same stopping criterion as Problem 2a and 2b, because:
1. All three methods are iterative methods and should use a unified convergence criterion
2. This criterion ensures the eigenvector has converged to high precision (12 significant digits)
3. The eigenvalue is computed via Rayleigh quotient, so when the eigenvector converges, 
   the eigenvalue is also sufficiently accurate

Why use the same stopping criterion as 2a and 2b?
- Power method, inverse iteration, and Rayleigh quotient iteration are all iterative methods
- They all aim to find eigenvectors, so they should use the same convergence criterion
- A unified stopping criterion facilitates comparison of different methods' performance
- Although Rayleigh quotient iteration has cubic convergence (much faster than the other two), 
  the stopping criterion should be consistent
""")

# Performance comparison
print("\n" + "="*70)
print("Performance Comparison:")
print("="*70)
print("""
Characteristics of Rayleigh Quotient Iteration:
1. Cubic convergence rate (much faster than linear convergence of power method)
2. Usually requires very few iterations (< 10) to achieve high precision
3. Shift is adaptive (using Rayleigh quotient), no manual selection needed
4. Different initial points may converge to different eigenvalues

Comparison with Problem 2a and 2b:
- Power Method (2a): Linear convergence, requires 50-200 iterations
- Inverse Iteration (2b): Linear convergence, requires 20-100 iterations (depends on shift selection)
- Rayleigh Quotient Iteration (2c): Cubic convergence, usually < 10 iterations

Rayleigh Quotient Iteration is the fastest, but may converge to different eigenvalues 
depending on the initial point.
""")

# Statistics
print("\n" + "="*70)
print("Statistics:")
print("="*70)
iterations_list = [iters for _, _, _, iters in results]
print(f"Average iterations: {np.mean(iterations_list):.2f}")
print(f"Minimum iterations: {np.min(iterations_list)}")
print(f"Maximum iterations: {np.max(iterations_list)}")
print(f"Total iterations: {sum(iterations_list)}")

print("\n" + "="*70)
print("Complete!")
print("="*70)
