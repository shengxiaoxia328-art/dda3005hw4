#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Problem 3b: QR Algorithm for Computing Polynomial Roots
Use QR algorithm (with shift and deflation) to compute all roots of polynomials
"""

import numpy as np
from scipy.linalg import qr

print("="*70)
print("Problem 3b: QR Algorithm for Computing Polynomial Roots")
print("="*70)

def companion_matrix(coeffs):
    """
    Construct companion matrix from polynomial coefficients
    
    For polynomial p(x) = x^n + a_{n-1}x^{n-1} + ... + a_1*x + a_0
    The companion matrix is:
        C_p = [[0,  0,  ...,  0,  -a_0],
               [1,  0,  ...,  0,  -a_1],
               [0,  1,  ...,  0,  -a_2],
               [      ...           ],
               [0,  0,  ...,  1,  -a_{n-1}]]
    
    Parameters:
        coeffs: Polynomial coefficient list [a_0, a_1, ..., a_{n-1}, 1]
                Note: The last term is the highest degree coefficient (usually 1)
    
    Returns:
        C: Companion matrix
    """
    n = len(coeffs) - 1  # Polynomial degree
    C = np.zeros((n, n))
    
    # First row: last element is -a_0
    C[0, -1] = -coeffs[0]
    
    # Other rows: subdiagonal is 1, last element is -a_i
    for i in range(1, n):
        C[i, i-1] = 1  # Subdiagonal
        C[i, -1] = -coeffs[i]  # Last column
    
    return C

def qr_algorithm_with_shift(C, tol=1e-12, max_iter=1000, verbose=False):
    """
    QR algorithm (with Wilkinson shift and deflation strategy) to compute all eigenvalues of matrix
    
    Algorithm steps:
    1. Perform QR iteration on current matrix (with Wilkinson shift)
    2. Check deflation condition: if norm of first n-1 elements of last row is small, deflate
    3. Extract eigenvalue, continue processing smaller submatrix
    4. Repeat until all eigenvalues are found
    
    Parameters:
        C: Input matrix (companion matrix)
        tol: Convergence tolerance (default 10^-12)
        max_iter: Maximum iterations per subproblem
        verbose: Whether to display detailed iteration information
    
    Returns:
        eigenvalues: All eigenvalues (complex array)
    """
    n = C.shape[0]
    eigenvalues = []
    current_matrix = C.copy()
    total_iterations = 0
    
    print(f"\nStarting QR algorithm, matrix size: {n}×{n}")
    print(f"Convergence tolerance: {tol}")
    print(f"Maximum iterations (per subproblem): {max_iter}")
    print("="*70)
    
    iteration_count = 0
    
    while current_matrix.shape[0] > 0:
        m = current_matrix.shape[0]
        iteration_count += 1
        
        if verbose:
            print(f"\nProcessing subproblem {iteration_count}, current matrix size: {m}×{m}")
        
        iterations = 0
        converged = False
        
        for k in range(max_iter):
            # Check deflation condition
            if m > 1:
                # Check norm of first m-1 elements of last row
                last_row_norm = np.linalg.norm(current_matrix[-1, :-1])
                
                if last_row_norm < tol:
                    # Deflation: last row is nearly upper triangular
                    # Last diagonal element is an eigenvalue
                    eigenval = current_matrix[-1, -1]
                    eigenvalues.append(eigenval)
                    
                    if verbose:
                        print(f"  Iteration {k+1}: Deflation condition detected")
                        print(f"  Extracted eigenvalue: {eigenval:.12f}")
                        print(f"  Remaining matrix size: {m-1}×{m-1}")
                    
                    # Deflate matrix: continue processing (m-1)×(m-1) submatrix
                    current_matrix = current_matrix[:-1, :-1]
                    total_iterations += k + 1
                    converged = True
                    break
            
            # Wilkinson shift
            if m > 1:
                # Use bottom-right 2×2 submatrix to compute shift
                a = current_matrix[m-2, m-2]
                b = current_matrix[m-2, m-1]
                c = current_matrix[m-1, m-2]
                d = current_matrix[m-1, m-1]
                
                # Compute eigenvalues of 2×2 matrix
                trace = a + d
                det = a * d - b * c
                discriminant = trace**2 - 4 * det
                
                if discriminant >= 0:
                    # Two real eigenvalues
                    lambda1 = (trace + np.sqrt(discriminant)) / 2
                    lambda2 = (trace - np.sqrt(discriminant)) / 2
                    # Choose eigenvalue closer to d as shift
                    if abs(lambda1 - d) < abs(lambda2 - d):
                        shift = lambda1
                    else:
                        shift = lambda2
                else:
                    # Complex eigenvalues, use d as shift
                    shift = d
            else:
                # 1×1 matrix, use diagonal element directly
                shift = current_matrix[0, 0]
            
            # QR decomposition (with shift)
            I = np.eye(m)
            Q, R = qr(current_matrix - shift * I)
            
            # Update matrix: R*Q + shift*I
            current_matrix = R @ Q + shift * I
            
            iterations += 1
            
            # Check convergence: 1×1 matrix, extract eigenvalue directly
            if m == 1:
                eigenvalues.append(current_matrix[0, 0])
                if verbose:
                    print(f"  Iteration {iterations}: 1×1 matrix, extracted eigenvalue: {current_matrix[0, 0]:.12f}")
                total_iterations += iterations
                converged = True
                break
            
            # Check convergence: subdiagonal elements small enough
            if m > 1:
                subdiag_norm = np.linalg.norm(np.diag(current_matrix, -1))
                if subdiag_norm < tol:
                    # Matrix converged to upper triangular form, extract all diagonal eigenvalues
                    eigenvals = np.diag(current_matrix)
                    eigenvalues.extend(eigenvals)
                    
                    if verbose:
                        print(f"  Iteration {iterations}: Subdiagonal converged")
                        print(f"  Extracted eigenvalues: {eigenvals}")
                    
                    total_iterations += iterations
                    converged = True
                    break
            
            # Display progress every 100 iterations
            if verbose and (k + 1) % 100 == 0:
                subdiag_norm = np.linalg.norm(np.diag(current_matrix, -1))
                print(f"  Iteration {k+1}: Subdiagonal norm = {subdiag_norm:.2e}")
        
        if not converged:
            # If not converged, extract remaining eigenvalues
            if m == 1:
                eigenvalues.append(current_matrix[0, 0])
            else:
                eigenvals = np.diag(current_matrix)
                eigenvalues.extend(eigenvals)
            
            if verbose:
                print(f"  Warning: Reached maximum iterations, extracting current diagonal elements as eigenvalues")
            
            total_iterations += max_iter
            break
    
    print(f"\nQR algorithm completed, total iterations: {total_iterations}")
    print(f"Found {len(eigenvalues)} eigenvalues")
    
    return np.array(eigenvalues)

def evaluate_polynomial(coeffs, x):
    """
    Evaluate polynomial at point x
    
    Parameters:
        coeffs: Coefficient list [a_0, a_1, ..., a_{n-1}, a_n]
        x: Evaluation point
    
    Returns:
        Polynomial value p(x)
    """
    result = 0
    for i, coeff in enumerate(coeffs):
        result += coeff * (x ** i)
    return result

# ============================================================================
# Test polynomial p(x) = x^4 - 124x^3 + 3241x^2 - 27954x + 57960
# ============================================================================
print("\n" + "="*70)
print("Polynomial p(x) = x^4 - 124x^3 + 3241x^2 - 27954x + 57960")
print("="*70)

# Coefficients: from low to high degree [a_0, a_1, a_2, a_3, a_4]
# p(x) = x^4 - 124x^3 + 3241x^2 - 27954x + 57960
# So: a_0 = 57960, a_1 = -27954, a_2 = 3241, a_3 = -124, a_4 = 1
coeffs_p = [57960, -27954, 3241, -124, 1]

print("\nPolynomial coefficients (from x^0 to x^4):")
for i, coeff in enumerate(coeffs_p):
    print(f"  a_{i} = {coeff}")

# Construct companion matrix
C_p = companion_matrix(coeffs_p)
print("\nCompanion matrix C_p:")
print(C_p)

# Verify companion matrix determinant property: det(C_p - λI) = (-1)^n * p(λ)
print("\n" + "="*70)
print("Verification: det(C_p - λI) = (-1)^n * p(λ)")
print("="*70)
print("This is the theoretical result from Problem 3a, we verify at several test points:")

# Select several test points
test_points = [0, 10, 20, 50, 100]
n_p = len(coeffs_p) - 1  # Polynomial degree

for test_lambda in test_points:
    # Compute det(C_p - λI)
    I = np.eye(n_p)
    det_value = np.linalg.det(C_p - test_lambda * I)
    
    # Compute (-1)^n * p(λ)
    p_value = test_lambda**4 - 124*test_lambda**3 + 3241*test_lambda**2 - 27954*test_lambda + 57960
    expected_value = ((-1) ** n_p) * p_value
    
    # Compare
    error = abs(det_value - expected_value)
    print(f"\n  λ = {test_lambda}:")
    print(f"    det(C_p - λI) = {det_value:.10e}")
    print(f"    (-1)^{n_p} * p(λ) = {expected_value:.10e}")
    print(f"    Difference = {error:.2e}")
    if error < 1e-10:
        print(f"    ✓ Verification passed!")
    else:
        print(f"    ⚠ Large difference, may be numerical error")

# Use QR algorithm to compute eigenvalues (i.e., polynomial roots)
print("\n" + "="*70)
print("Using QR algorithm to compute eigenvalues (polynomial roots)...")
print("="*70)
roots_p = qr_algorithm_with_shift(C_p, tol=1e-12, max_iter=1000, verbose=False)

# Take real part and sort
roots_p = np.sort(np.real(roots_p))

print("\n" + "="*70)
print("Results: All roots of polynomial p(x) (sorted from smallest to largest)")
print("="*70)
for i, root in enumerate(roots_p, 1):
    print(f"  Root {i}: {root:.12f}")

# Verification 1: Compute p(root) should be close to 0
print("\n" + "="*70)
print("Verification 1: Compute p(root) values (should be close to 0)")
print("="*70)
for root in roots_p:
    # Use original polynomial form to compute
    value = root**4 - 124*root**3 + 3241*root**2 - 27954*root + 57960
    print(f"  p({root:.6f}) = {value:.2e}")

# Verification 2: Use determinant to verify det(C_p - root*I) = (-1)^n * p(root) ≈ 0
print("\n" + "="*70)
print("Verification 2: Use determinant to verify det(C_p - root*I) = (-1)^n * p(root) ≈ 0")
print("="*70)
print("For each root, det(C_p - root*I) should be close to 0 (because p(root) = 0):")
for root in roots_p:
    I = np.eye(n_p)
    det_at_root = np.linalg.det(C_p - root * I)
    expected_det = ((-1) ** n_p) * 0  # p(root) = 0
    print(f"  det(C_p - {root:.6f}*I) = {det_at_root:.2e} (should be close to 0)")

# ============================================================================
# Test polynomial q(x) = x^11 - 143x^10 + 7777x^9 - 209979x^8 + 3097683x^7 
#                   - 26005857x^6 + 125857523x^5 - 348096241x^4 
#                   + 530883896x^3 - 408057060x^2 + 122522400x
# ============================================================================
print("\n" + "="*70)
print("Polynomial q(x) = x^11 - 143x^10 + 7777x^9 - 209979x^8 + 3097683x^7")
print("              - 26005857x^6 + 125857523x^5 - 348096241x^4")
print("              + 530883896x^3 - 408057060x^2 + 122522400x")
print("="*70)

# Coefficients: from low to high degree
# q(x) = x^11 - 143x^10 + 7777x^9 - 209979x^8 + 3097683x^7 
#        - 26005857x^6 + 125857523x^5 - 348096241x^4 
#        + 530883896x^3 - 408057060x^2 + 122522400x + 0
coeffs_q = [0, 122522400, -408057060, 530883896, -348096241, 
            125857523, -26005857, 3097683, -209979, 7777, -143, 1]

print("\nPolynomial coefficients (from x^0 to x^11):")
for i, coeff in enumerate(coeffs_q):
    print(f"  a_{i} = {coeff}")

# Construct companion matrix
C_q = companion_matrix(coeffs_q)
print(f"\nCompanion matrix C_q size: {C_q.shape[0]}×{C_q.shape[1]}")

# Verify companion matrix determinant property: det(C_q - λI) = (-1)^n * q(λ)
print("\n" + "="*70)
print("Verification: det(C_q - λI) = (-1)^n * q(λ)")
print("="*70)
print("This is the theoretical result from Problem 3a, we verify at several test points:")

# Select several test points
test_points = [0, 10, 50, 100, -10]
n_q = len(coeffs_q) - 1  # Polynomial degree

for test_lambda in test_points:
    # Compute det(C_q - λI)
    I = np.eye(n_q)
    det_value = np.linalg.det(C_q - test_lambda * I)
    
    # Compute (-1)^n * q(λ)
    q_value = 0
    for i, coeff in enumerate(coeffs_q):
        q_value += coeff * (test_lambda ** i)
    expected_value = ((-1) ** n_q) * q_value
    
    # Compare
    error = abs(det_value - expected_value)
    print(f"\n  λ = {test_lambda}:")
    print(f"    det(C_q - λI) = {det_value:.10e}")
    print(f"    (-1)^{n_q} * q(λ) = {expected_value:.10e}")
    print(f"    Difference = {error:.2e}")
    if error < 1e-10:
        print(f"    ✓ Verification passed!")
    else:
        print(f"    ⚠ Large difference, may be numerical error")

# Use QR algorithm to compute eigenvalues
print("\n" + "="*70)
print("Using QR algorithm to compute eigenvalues (polynomial roots)...")
print("Note: This is an 11th degree polynomial, computation may take some time...")
print("="*70)
roots_q = qr_algorithm_with_shift(C_q, tol=1e-12, max_iter=1000, verbose=False)

# Take real part and sort
roots_q = np.sort(np.real(roots_q))

print("\n" + "="*70)
print("Results: All roots of polynomial q(x) (sorted from smallest to largest)")
print("="*70)
for i, root in enumerate(roots_q, 1):
    print(f"  Root {i}: {root:.12f}")

# Verification 1: Compute q(root) should be close to 0
print("\n" + "="*70)
print("Verification 1: Compute q(root) values (should be close to 0)")
print("="*70)
for root in roots_q:
    # Use original polynomial form to compute
    value = (root**11 - 143*root**10 + 7777*root**9 - 209979*root**8 + 
             3097683*root**7 - 26005857*root**6 + 125857523*root**5 - 
             348096241*root**4 + 530883896*root**3 - 408057060*root**2 + 
             122522400*root)
    print(f"  q({root:.6f}) = {value:.2e}")

# Verification 2: Use determinant to verify det(C_q - root*I) = (-1)^n * q(root) ≈ 0
print("\n" + "="*70)
print("Verification 2: Use determinant to verify det(C_q - root*I) = (-1)^n * q(root) ≈ 0")
print("="*70)
print("For each root, det(C_q - root*I) should be close to 0 (because q(root) = 0):")
for root in roots_q:
    I = np.eye(n_q)
    det_at_root = np.linalg.det(C_q - root * I)
    expected_det = ((-1) ** n_q) * 0  # q(root) = 0
    print(f"  det(C_q - {root:.6f}*I) = {det_at_root:.2e} (should be close to 0)")

# ============================================================================
# Algorithm explanation
# ============================================================================
print("\n" + "="*70)
print("Algorithm Explanation:")
print("="*70)
print("""
How QR algorithm (with Wilkinson shift and deflation) works:

1. Companion matrix: Polynomial roots equal eigenvalues of its companion matrix

2. QR iteration:
   - Perform QR decomposition on matrix (C - σI): C - σI = Q·R
   - Update matrix: C = R·Q + σI
   - Repeat until convergence

3. Wilkinson shift:
   - Use eigenvalues of bottom-right 2×2 submatrix as shift
   - Accelerates convergence

4. Deflation strategy:
   - When norm of first n-1 elements of last row < tol
   - Extract last diagonal element as eigenvalue
   - Continue processing smaller submatrix
   - Greatly improves efficiency

5. Convergence criteria:
   - Norm of subdiagonal elements < tol
   - Or deflation condition detected

6. Tolerance selection:
   - tol = 10^-12 or 10^-13 is a good choice
   - Balances precision and computational efficiency
""")

print("\n" + "="*70)
print("Complete!")
print("="*70)

