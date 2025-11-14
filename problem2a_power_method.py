#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Problem 2a: Power Method
Compute the largest eigenvalue and corresponding eigenvector of matrix A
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
print("Problem 2a: Power Method")
print("="*70)
print("\nMatrix A:")
print(A)

def power_method(A, x0, tol=1e-12, max_iter=1000, verbose=True):
    """
    Power method: Compute the largest eigenvalue and corresponding eigenvector of matrix A
    
    Parameters:
        A: Input matrix
        x0: Initial vector
        tol: Convergence tolerance
        max_iter: Maximum number of iterations
        verbose: Whether to display iteration process
    
    Returns:
        lambda_max: Largest eigenvalue
        v_max: Corresponding eigenvector (normalized)
        iterations: Number of iterations
    """
    # Normalize initial vector
    x = x0 / np.linalg.norm(x0)
    iterations = 0
    
    if verbose:
        print(f"\nInitial vector x0 = {x0}")
        print(f"Convergence tolerance: {tol}")
        print(f"Maximum iterations: {max_iter}")
        print("\nStarting iteration...")
        print("-"*70)
    
    for k in range(max_iter):
        # Compute y = A * x_k
        y = A @ x
        
        # Compute Rayleigh quotient as eigenvalue estimate
        lambda_k = np.dot(x, y)
        
        # Compute norm of y
        y_norm = np.linalg.norm(y)
        
        # Check convergence (norm of y too small)
        if y_norm < tol:
            if verbose:
                print(f"Iteration {k+1}: Norm of y too small ({y_norm:.2e}), stopping")
            break
        
        # Normalize to get new iteration vector
        x_new = y / y_norm
        
        # Compute change in iteration vector
        error = np.linalg.norm(x_new - x)
        
        if verbose and (k < 5 or k % 50 == 0 or error < tol):
            print(f"Iteration {k+1:4d}: λ ≈ {lambda_k:15.10f}, error = {error:.2e}")
        
        # Update vector
        x = x_new
        iterations += 1
        
        # Check convergence: eigenvector change is small enough
        if error < tol:
            if verbose:
                print(f"\nConverged! Reached tolerance {tol} after {iterations} iterations")
            break
    
    # Final computation of Rayleigh quotient as eigenvalue
    lambda_max = np.dot(x, A @ x)
    
    return lambda_max, x, iterations

# Use initial point x0 = e1 = [1, 0, 0, 0, 0]^T
x0 = np.array([1, 0, 0, 0, 0])

print("\n" + "="*70)
print("Executing Power Method...")
print("="*70)

# Run power method
lambda_max, v_max, iters = power_method(A, x0, tol=1e-12, max_iter=1000)

# Display results
print("\n" + "="*70)
print("Results:")
print("="*70)
print(f"Largest eigenvalue: λ_max = {lambda_max:.12f}")
print(f"\nCorresponding eigenvector (normalized):")
print("v = [", end="")
for i, val in enumerate(v_max):
    if i < len(v_max) - 1:
        print(f"{val:12.8f}, ", end="")
    else:
        print(f"{val:12.8f}", end="")
print("]^T")
print(f"\nOr in column vector form:")
for i, val in enumerate(v_max):
    print(f"  v[{i}] = {val:12.8f}")
print(f"\nNumber of iterations: {iters}")

# Verify results
print("\n" + "="*70)
print("Verification:")
print("="*70)
print("Check A * v ≈ λ * v:")
Av = A @ v_max
lambdav = lambda_max * v_max
error = np.linalg.norm(Av - lambdav)
print(f"A * v = {Av}")
print(f"λ * v = {lambdav}")
print(f"Error ||A*v - λ*v|| = {error:.2e}")

# Stopping criterion explanation
print("\n" + "="*70)
print("Stopping Criterion Explanation:")
print("="*70)
print("""
Stopping criterion: ||x_{k+1} - x_k|| < 10^-12

This criterion ensures:
1. The eigenvector has converged to high precision (12 significant digits)
2. The iteration process has stabilized, and further iterations won't significantly change the result
3. The eigenvalue estimate is also sufficiently accurate (computed via Rayleigh quotient)

Reasons for choosing 10^-12 as tolerance:
- For most numerical computations, this precision is sufficient
- Higher precision (e.g., 10^-15) may require more iterations with limited benefit
- This precision ensures the eigenvalue has at least 10-12 significant digits
""")

# Comparison with numpy results
print("\n" + "="*70)
print("Comparison with numpy.linalg.eig results:")
print("="*70)
all_eigenvalues = np.linalg.eigvals(A)
all_eigenvalues = np.real(all_eigenvalues)  # Take real part
all_eigenvalues = np.sort(all_eigenvalues)
max_eigenvalue_numpy = np.max(all_eigenvalues)

print(f"Largest eigenvalue from numpy: {max_eigenvalue_numpy:.12f}")
print(f"Largest eigenvalue from power method: {lambda_max:.12f}")
print(f"Difference: {abs(lambda_max - max_eigenvalue_numpy):.2e}")

print("\nAll eigenvalues (sorted from smallest to largest):")
for i, lam in enumerate(all_eigenvalues, 1):
    print(f"  λ{i} = {lam:.12f}")

print("\n" + "="*70)
print("Complete!")
print("="*70)
