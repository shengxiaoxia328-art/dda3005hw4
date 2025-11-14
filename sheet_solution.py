#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DDA3005 Numerical Methods - Exercise Sheet 4 Solutions
Problem Solutions with Python Implementation
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import qr, eig

print("="*60)
print("DDA3005 Numerical Methods - Exercise Sheet 4 Solutions")
print("="*60)

# ============================================================================
# Problem 1: Power Iteration with Shift
# ============================================================================
print("\n" + "="*60)
print("Problem 1: Power Iteration with Shift")
print("="*60)

# Given matrix A
A = np.array([
    [1, 0, 5, 0],
    [0, 3, 0, 0],
    [5, 0, 1, 0],
    [0, 0, 0, 8]
])

print("\nMatrix A:")
print(A)

# Compute eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(A)
eigenvalues = np.real(eigenvalues)  # A is symmetric, eigenvalues are real
idx = np.argsort(eigenvalues)
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

print("\na) Eigenvalues of A:")
for i, lam in enumerate(eigenvalues, 1):
    print(f"  λ{i} = {lam:.6f}")

print("\nEigenvectors (normalized):")
for i in range(4):
    v = eigenvectors[:, i]
    v = v / np.linalg.norm(v)
    print(f"  v{i+1} = {v}")

# Analyze the structure of A
# A = [[1, 0, 5, 0],
#      [0, 3, 0, 0],
#      [5, 0, 1, 0],
#      [0, 0, 0, 8]]
# This is a block diagonal matrix with blocks:
# Block 1: [[1, 5], [5, 1]] - eigenvalues: 1±5 = 6, -4
# Block 2: [3] - eigenvalue: 3
# Block 3: [8] - eigenvalue: 8

print("\n" + "-"*60)
print("b) Analysis of recoverable eigenpairs:")
print("-"*60)
print("""
For power iteration with shift σ to converge to eigenpair (λᵢ, vᵢ), 
we need |λᵢ - σ| > |λⱼ - σ| for all j ≠ i.

From the eigenvalues:
  λ₁ = -4,  λ₂ = 3,  λ₃ = 6,  λ₄ = 8

To recover each eigenvalue:
  - λ₁ = -4: Need σ < -4 or σ close to -4 (but not exactly)
  - λ₂ = 3:  Need σ close to 3, with |3-σ| > |λᵢ-σ| for other λᵢ
  - λ₃ = 6:  Need σ close to 6, with |6-σ| > |λᵢ-σ| for other λᵢ  
  - λ₄ = 8:  Need σ > 8 or σ close to 8

However, if two eigenvalues are equidistant from σ, the iteration 
may not converge or may converge slowly.

All eigenpairs CAN be recovered with suitable choices of σ, but 
careful selection is needed to ensure convergence.
""")

print("\n" + "-"*60)
print("c) Optimal shift for fastest convergence:")
print("-"*60)
print("""
The optimal shift σ* for fastest convergence to a specific eigenvalue λᵢ
is the one that maximizes the ratio:

  ρ = |λᵢ - σ| / max_{j≠i} |λⱼ - σ|

For fastest overall convergence, we want to minimize the convergence rate,
which means maximizing the gap between the target eigenvalue and the 
second-closest eigenvalue.

For the largest eigenvalue λ₄ = 8:
  Optimal σ should be chosen such that |8-σ| >> |6-σ|
  A good choice: σ ≈ 7 (midpoint between 6 and 8)

For the smallest eigenvalue λ₁ = -4:
  Optimal σ should be chosen such that |-4-σ| >> |3-σ|
  A good choice: σ ≈ -0.5 (midpoint between -4 and 3)
""")

# ============================================================================
# Problem 2: Power Methods
# ============================================================================
print("\n" + "="*60)
print("Problem 2: Power Methods")
print("="*60)

# Given matrix A (5x5)
A2 = np.array([
    [-53, 138, -78, 37, -40],
    [-84, 124, -3, 32, -50],
    [-84, 108, 13, 32, -50],
    [-78, 156, -36, 60, -80],
    [-105, 120, 45, 35, -64]
])

print("\nMatrix A (5x5):")
print(A2)

def power_method(A, x0, tol=1e-10, max_iter=1000):
    """Power method to find largest eigenvalue and eigenvector"""
    x = x0 / np.linalg.norm(x0)
    iterations = 0
    
    for k in range(max_iter):
        y = A @ x
        lambda_k = np.dot(x, y)
        y_norm = np.linalg.norm(y)
        
        if y_norm < tol:
            break
            
        x_new = y / y_norm
        error = np.linalg.norm(x_new - x)
        x = x_new
        iterations += 1
        
        if error < tol:
            break
    
    return lambda_k, x, iterations

def inverse_iteration(A, sigma, x0, tol=1e-10, max_iter=1000):
    """Inverse iteration with shift to find eigenvalue near sigma"""
    n = A.shape[0]
    I = np.eye(n)
    x = x0 / np.linalg.norm(x0)
    iterations = 0
    
    for k in range(max_iter):
        try:
            y = np.linalg.solve(A - sigma * I, x)
        except np.linalg.LinAlgError:
            # If singular, use pseudoinverse
            y = np.linalg.pinv(A - sigma * I) @ x
            
        y_norm = np.linalg.norm(y)
        if y_norm < tol:
            break
            
        x_new = y / y_norm
        error = np.linalg.norm(x_new - x)
        x = x_new
        iterations += 1
        
        if error < tol:
            break
    
    # Compute Rayleigh quotient
    lambda_k = np.dot(x, A @ x)
    return lambda_k, x, iterations

def rayleigh_quotient_iteration(A, x0, tol=1e-12, max_iter=100):
    """Rayleigh Quotient Iteration"""
    x = x0 / np.linalg.norm(x0)
    iterations = 0
    n = A.shape[0]
    I = np.eye(n)
    
    for k in range(max_iter):
        # Compute Rayleigh quotient
        sigma = np.dot(x, A @ x)
        
        try:
            y = np.linalg.solve(A - sigma * I, x)
        except np.linalg.LinAlgError:
            # If singular, we've found an eigenvalue
            break
            
        y_norm = np.linalg.norm(y)
        if y_norm < tol:
            break
            
        x_new = y / y_norm
        error = np.linalg.norm(x_new - x)
        x = x_new
        iterations += 1
        
        if error < tol:
            break
    
    lambda_k = np.dot(x, A @ x)
    return lambda_k, x, iterations

# a) Power method
print("\n" + "-"*60)
print("a) Power Method:")
print("-"*60)
x0 = np.array([1, 0, 0, 0, 0])
lambda_max, v_max, iters = power_method(A2, x0, tol=1e-12)
print(f"Largest eigenvalue: {lambda_max:.10f}")
print(f"Corresponding eigenvector: {v_max}")
print(f"Iterations required: {iters}")
print("\nStopping criterion: ||x_{k+1} - x_k|| < 10^-12")
print("This ensures the eigenvector has converged to high accuracy.")

# b) Inverse iteration
print("\n" + "-"*60)
print("b) Inverse Iteration with Shift:")
print("-"*60)
shifts = [-25, 0, 10, 25, 50]
for sigma in shifts:
    lambda_k, v_k, iters = inverse_iteration(A2, sigma, x0, tol=1e-12)
    print(f"\nShift σ = {sigma}:")
    print(f"  Eigenvalue: {lambda_k:.10f}")
    print(f"  Iterations: {iters}")

# c) Rayleigh Quotient Iteration
print("\n" + "-"*60)
print("c) Rayleigh Quotient Iteration:")
print("-"*60)
e_vectors = [np.eye(5)[i] for i in range(5)]
for i, e_i in enumerate(e_vectors, 1):
    lambda_k, v_k, iters = rayleigh_quotient_iteration(A2, e_i, tol=1e-12)
    print(f"\nInitial point e{i}:")
    print(f"  Eigenvalue: {lambda_k:.10f}")
    print(f"  Iterations: {iters}")

# Compute all eigenvalues for comparison
all_eigenvalues = np.linalg.eigvals(A2)
all_eigenvalues = np.sort(np.real(all_eigenvalues))
print("\n" + "-"*60)
print("All eigenvalues of A (for reference):")
print("-"*60)
for i, lam in enumerate(all_eigenvalues, 1):
    print(f"  λ{i} = {lam:.10f}")

print("\n" + "-"*60)
print("Performance Comparison:")
print("-"*60)
print("""
- Power Method: Converges to largest eigenvalue, typically requires 
  many iterations (depends on ratio of largest to second-largest eigenvalue)

- Inverse Iteration: Converges to eigenvalue closest to shift σ.
  Convergence rate depends on how close σ is to the target eigenvalue.
  Can be slow if shift is not well-chosen.

- Rayleigh Quotient Iteration: Has cubic convergence rate (much faster
  than linear convergence of power method). Typically requires very few
  iterations (often < 10) to achieve high accuracy. However, it may
  converge to different eigenvalues depending on initial point.
""")

# ============================================================================
# Problem 3: Computing Roots of Polynomials
# ============================================================================
print("\n" + "="*60)
print("Problem 3: Computing Roots of Polynomials")
print("="*60)

def companion_matrix(coeffs):
    """Construct companion matrix from polynomial coefficients"""
    n = len(coeffs) - 1
    C = np.zeros((n, n))
    C[0, -1] = -coeffs[0]  # -a0
    for i in range(1, n):
        C[i, i-1] = 1
        C[i, -1] = -coeffs[i]  # -a_i
    return C

def qr_algorithm_with_shift(C, tol=1e-12, max_iter=1000):
    """QR algorithm with Wilkinson shift and deflation"""
    n = C.shape[0]
    eigenvalues = []
    current_matrix = C.copy()
    
    while current_matrix.shape[0] > 0:
        m = current_matrix.shape[0]
        iterations = 0
        
        for k in range(max_iter):
            # Check for deflation
            if m > 1:
                last_row_norm = np.linalg.norm(current_matrix[-1, :-1])
                if last_row_norm < tol:
                    # Deflate: eigenvalue is the last diagonal element
                    eigenval = current_matrix[-1, -1]
                    eigenvalues.append(eigenval)
                    current_matrix = current_matrix[:-1, :-1]
                    break
            
            # Wilkinson shift
            if m > 1:
                # Use 2x2 bottom-right submatrix
                a = current_matrix[m-2, m-2]
                b = current_matrix[m-2, m-1]
                c = current_matrix[m-1, m-2]
                d = current_matrix[m-1, m-1]
                
                # Eigenvalues of 2x2 matrix
                trace = a + d
                det = a * d - b * c
                discriminant = trace**2 - 4 * det
                
                if discriminant >= 0:
                    lambda1 = (trace + np.sqrt(discriminant)) / 2
                    lambda2 = (trace - np.sqrt(discriminant)) / 2
                    # Choose eigenvalue closer to d
                    if abs(lambda1 - d) < abs(lambda2 - d):
                        shift = lambda1
                    else:
                        shift = lambda2
                else:
                    shift = d  # Use diagonal element as shift
            else:
                shift = current_matrix[0, 0]
            
            # QR decomposition with shift
            I = np.eye(m)
            Q, R = qr(current_matrix - shift * I)
            current_matrix = R @ Q + shift * I
            
            iterations += 1
            
            # Check convergence (matrix is upper triangular)
            if m == 1:
                eigenvalues.append(current_matrix[0, 0])
                break
                
            # Check if converged (subdiagonal elements are small)
            if m > 1:
                subdiag_norm = np.linalg.norm(np.diag(current_matrix, -1))
                if subdiag_norm < tol:
                    # Extract eigenvalues from diagonal
                    eigenvals = np.diag(current_matrix)
                    eigenvalues.extend(eigenvals)
                    break
        
        if current_matrix.shape[0] == m and m > 0:
            # If we didn't deflate, extract remaining eigenvalues
            if m == 1:
                eigenvalues.append(current_matrix[0, 0])
            else:
                eigenvals = np.diag(current_matrix)
                eigenvalues.extend(eigenvals)
            break
    
    return np.array(eigenvalues)

# Polynomial p(x) = x^4 - 124x^3 + 3241x^2 - 27954x + 57960
print("\n" + "-"*60)
print("Polynomial p(x) = x^4 - 124x^3 + 3241x^2 - 27954x + 57960")
print("-"*60)
coeffs_p = [57960, -27954, 3241, -124, 1]  # a0, a1, a2, a3, a4 (leading coeff)
C_p = companion_matrix(coeffs_p)
roots_p = qr_algorithm_with_shift(C_p, tol=1e-12)
roots_p = np.sort(np.real(roots_p))
print("\nRoots of p(x) (sorted from smallest to largest):")
for i, root in enumerate(roots_p, 1):
    print(f"  Root {i}: {root:.10f}")

# Verify
print("\nVerification (p(root) should be ≈ 0):")
for root in roots_p:
    value = root**4 - 124*root**3 + 3241*root**2 - 27954*root + 57960
    print(f"  p({root:.6f}) = {value:.2e}")

# Polynomial q(x) = x^11 - 143x^10 + 7777x^9 - 209979x^8 + 3097683x^7 
#                   - 26005857x^6 + 125857523x^5 - 348096241x^4 
#                   + 530883896x^3 - 408057060x^2 + 122522400x
print("\n" + "-"*60)
print("Polynomial q(x) = x^11 - 143x^10 + ... + 122522400x")
print("-"*60)
coeffs_q = [0, 122522400, -408057060, 530883896, -348096241, 
            125857523, -26005857, 3097683, -209979, 7777, -143, 1]
C_q = companion_matrix(coeffs_q)
print("Computing roots (this may take a moment)...")
roots_q = qr_algorithm_with_shift(C_q, tol=1e-12)
roots_q = np.sort(np.real(roots_q))
print("\nRoots of q(x) (sorted from smallest to largest):")
for i, root in enumerate(roots_q, 1):
    print(f"  Root {i}: {root:.10f}")

# c) Modified polynomial
print("\n" + "-"*60)
print("c) Modified polynomial with a3 = +124:")
print("-"*60)
print("Original: p(x) = x^4 - 124x^3 + 3241x^2 - 27954x + 57960")
print("Modified: p(x) = x^4 + 124x^3 + 3241x^2 - 27954x + 57960")
coeffs_p_mod = [57960, -27954, 3241, 124, 1]  # Changed a3 from -124 to +124
C_p_mod = companion_matrix(coeffs_p_mod)
roots_p_mod = qr_algorithm_with_shift(C_p_mod, tol=1e-12)
roots_p_mod = np.sort(np.real(roots_p_mod))
print("\nRoots of modified p(x):")
for i, root in enumerate(roots_p_mod, 1):
    print(f"  Root {i}: {root:.10f}")

print("\n" + "-"*60)
print("Analysis:")
print("-"*60)
print("""
Changing the coefficient a3 from -124 to +124 significantly changes
the polynomial. This affects:

1. The companion matrix structure (last column changes)
2. All eigenvalues of the companion matrix (which are the roots)
3. The convergence behavior of QR algorithm

The change in sign of the leading cubic coefficient can cause:
- Different root locations
- Potential numerical instability if roots are close together
- Different convergence rates in QR algorithm

The Wilkinson shift helps by adapting to the local structure of the
matrix, making the algorithm more robust to such changes.
""")

print("\n" + "="*60)
print("Solutions Complete!")
print("="*60)

