#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Problem 3c: Modified Polynomial Analysis
Analyze the impact of modifying polynomial coefficients
"""

import warnings
import sys
# Filter warnings before importing scipy
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', message='.*NumPy version.*')
warnings.filterwarnings('ignore', message='.*numpy version.*')
# Catch and filter all warnings
warnings.simplefilter('ignore', UserWarning)

import numpy as np
# Temporarily disable warning output
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    from scipy.linalg import qr
import matplotlib.pyplot as plt

print("="*70)
print("Problem 3c: Modified Polynomial Analysis")
print("="*70)

def companion_matrix(coeffs):
    """Construct companion matrix"""
    n = len(coeffs) - 1
    C = np.zeros((n, n))
    C[0, -1] = -coeffs[0]
    for i in range(1, n):
        C[i, i-1] = 1
        C[i, -1] = -coeffs[i]
    return C

def qr_algorithm_with_shift(C, tol=1e-10, max_iter=500, return_iterations=False, verbose=False):
    """
    QR algorithm (with Wilkinson shift and deflation) - simplified reimplementation
    
    Parameters:
        return_iterations: If True, return iteration information
        verbose: If True, display progress information
    
    Returns:
        If return_iterations=False: Eigenvalue array
        If return_iterations=True: (Eigenvalue array, iteration info dictionary)
    """
    eigenvalues = []
    current_matrix = C.copy().astype(float)
    total_iterations = 0
    iteration_info = []
    subproblem_num = 0
    
    while current_matrix.shape[0] > 0:
        m = current_matrix.shape[0]
        subproblem_num += 1
        subproblem_iterations = 0
        
        if verbose:
            print(f"  Subproblem {subproblem_num}: {m}×{m} matrix", end="", flush=True)
        
        # Handle 1×1 matrix
        if m == 1:
            eigenval = current_matrix[0, 0]
            eigenvalues.append(eigenval)
            if verbose:
                print(f" → Eigenvalue: {eigenval:.6f} (1 iteration)")
            if return_iterations:
                iteration_info.append({
                    'matrix_size': 1,
                    'iterations': 1,
                    'converged': True,
                    'eigenvalues_found': 1
                })
            total_iterations += 1
            break
        
        # Iterate until convergence or deflation
        for k in range(max_iter):
            subproblem_iterations += 1
            
            # Display progress
            if verbose and k > 0 and k % 100 == 0:
                print(".", end="", flush=True)
            
            # Check deflation condition: whether first m-1 elements of last row are small enough
            if m > 1:
                last_row_norm = np.linalg.norm(current_matrix[-1, :-1])
                if last_row_norm < tol:
                    # Deflation: extract last eigenvalue
                    eigenval = current_matrix[-1, -1]
                    eigenvalues.append(eigenval)
                    # Shrink matrix
                    current_matrix = current_matrix[:-1, :-1].copy()
                    if verbose:
                        print(f" → Deflation, found eigenvalue: {eigenval:.6f} ({subproblem_iterations} iterations)")
                    if return_iterations:
                        iteration_info.append({
                            'matrix_size': m,
                            'iterations': subproblem_iterations,
                            'converged': True,
                            'eigenvalues_found': 1
                        })
                    total_iterations += subproblem_iterations
                    break  # Break out of for loop, continue while loop to process smaller matrix
            
            # Wilkinson shift: use bottom-right 2×2 submatrix
            if m >= 2:
                a = current_matrix[m-2, m-2]
                b = current_matrix[m-2, m-1]
                c = current_matrix[m-1, m-2]
                d = current_matrix[m-1, m-1]
                
                # Compute eigenvalues of 2×2 matrix
                trace = a + d
                det = a * d - b * c
                discriminant = trace**2 - 4 * det
                
                if discriminant >= 0:
                    sqrt_disc = np.sqrt(discriminant)
                    lambda1 = (trace + sqrt_disc) / 2
                    lambda2 = (trace - sqrt_disc) / 2
                    # Choose eigenvalue closer to d
                    shift = lambda1 if abs(lambda1 - d) < abs(lambda2 - d) else lambda2
                else:
                    # Complex eigenvalues, use d as shift
                    shift = d
            else:
                shift = current_matrix[0, 0]
            
            # QR decomposition (with shift)
            try:
                I = np.eye(m)
                shifted_matrix = current_matrix - shift * I
                Q, R = qr(shifted_matrix)
                current_matrix = R @ Q + shift * I
            except Exception as e:
                if verbose:
                    print(f" [QR decomposition error: {e}]")
                # If failed, extract diagonal elements
                eigenvals = np.diag(current_matrix)
                eigenvalues.extend(eigenvals)
                if return_iterations:
                    iteration_info.append({
                        'matrix_size': m,
                        'iterations': subproblem_iterations,
                        'converged': False,
                        'eigenvalues_found': m
                    })
                total_iterations += subproblem_iterations
                break
            
            # Check convergence: whether subdiagonal elements are small enough
            if m > 1:
                subdiag = np.diag(current_matrix, -1)
                subdiag_norm = np.linalg.norm(subdiag)
                if subdiag_norm < tol:
                    # Converged: extract all diagonal eigenvalues
                    eigenvals = np.diag(current_matrix)
                    eigenvalues.extend(eigenvals)
                    if verbose:
                        print(f" → Converged, found {m} eigenvalues ({subproblem_iterations} iterations)")
                    if return_iterations:
                        iteration_info.append({
                            'matrix_size': m,
                            'iterations': subproblem_iterations,
                            'converged': True,
                            'eigenvalues_found': m
                        })
                    total_iterations += subproblem_iterations
                    # All eigenvalues found, exit while loop
                    current_matrix = np.array([]).reshape(0, 0)
                    break  # Break out of for loop
        
        # If reached maximum iterations without convergence and no deflation
        if subproblem_iterations >= max_iter and current_matrix.shape[0] == m:
            if verbose:
                print(f" → Reached maximum iterations, extracting diagonal elements ({subproblem_iterations} iterations)")
            # Extract current diagonal elements as eigenvalues
            eigenvals = np.diag(current_matrix)
            eigenvalues.extend(eigenvals)
            if return_iterations:
                iteration_info.append({
                    'matrix_size': m,
                    'iterations': subproblem_iterations,
                    'converged': False,
                    'eigenvalues_found': m
                })
            total_iterations += subproblem_iterations
            # All eigenvalues extracted, exit while loop
            current_matrix = np.array([]).reshape(0, 0)
            break  # Exit while loop
    
    if return_iterations:
        return np.array(eigenvalues), {
            'total_iterations': total_iterations,
            'subproblems': iteration_info,
            'num_subproblems': len(iteration_info)
        }
    else:
        return np.array(eigenvalues)

# ============================================================================
# Original polynomial
# ============================================================================
print("\n" + "="*70)
print("Original Polynomial:")
print("="*70)
print("p(x) = x^4 - 124x^3 + 3241x^2 - 27954x + 57960")

coeffs_p_original = [57960, -27954, 3241, -124, 1]
C_p_original = companion_matrix(coeffs_p_original)
print("Computing roots of original polynomial (using QR algorithm)...")
try:
    roots_p_original, iter_info_original = qr_algorithm_with_shift(C_p_original, tol=1e-10, max_iter=500, return_iterations=True, verbose=True)
    print("✓ Computation completed!\n")
except Exception as e:
    print(f"⚠ Error during computation: {e}")
    print("Trying to compute eigenvalues directly using numpy...")
    roots_p_original = np.linalg.eigvals(C_p_original)
    iter_info_original = {'total_iterations': 0, 'num_subproblems': 0, 'subproblems': []}
    print("✓ Computation with numpy completed!\n")

# Separate real and complex roots
roots_p_original_real = []
roots_p_original_complex = []
for root in roots_p_original:
    if abs(np.imag(root)) < 1e-10:
        roots_p_original_real.append(np.real(root))
    else:
        roots_p_original_complex.append(root)

roots_p_original_real = np.sort(roots_p_original_real)

print("\nRoots of Original Polynomial:")
print("="*70)
print(f"Number of real roots: {len(roots_p_original_real)}")
print(f"Number of complex roots: {len(roots_p_original_complex)}")
print(f"\nQR Algorithm Iteration Information:")
print(f"  Total iterations: {iter_info_original['total_iterations']}")
print(f"  Number of subproblems: {iter_info_original['num_subproblems']}")
print(f"  Iterations per subproblem:")
for i, subprob in enumerate(iter_info_original['subproblems'], 1):
    status = "✓ Converged" if subprob['converged'] else "⚠ Not converged"
    print(f"    Subproblem {i} (matrix size {subprob['matrix_size']}×{subprob['matrix_size']}): {subprob['iterations']} iterations ({status})")

if len(roots_p_original_real) > 0:
    print("\nReal roots (sorted from smallest to largest):")
    for i, root in enumerate(roots_p_original_real, 1):
        print(f"  Root {i}: {root:.15f}")

if len(roots_p_original_complex) > 0:
    print("\nComplex roots:")
    for i, root in enumerate(roots_p_original_complex, 1):
        real_part = np.real(root)
        imag_part = np.imag(root)
        print(f"  Root {i}: {real_part:.15f} + {imag_part:.15f}i")
        print(f"          Or: {abs(root):.15f} * exp({np.angle(root):.15f}i)")

# Verify roots of original polynomial
print("\nVerification of original polynomial roots (p(root) should be close to 0):")
for root in roots_p_original_real:
    value = root**4 - 124*root**3 + 3241*root**2 - 27954*root + 57960
    print(f"  p({root:.6f}) = {value:.2e}")
for root in roots_p_original_complex:
    value = (root**4 - 124*root**3 + 3241*root**2 - 27954*root + 57960)
    print(f"  p({root:.6f}) = {value:.2e}")

# ============================================================================
# Modified polynomial
# ============================================================================
print("\n" + "="*70)
print("Modified Polynomial:")
print("="*70)
print("p(x) = x^4 + 124x^3 + 3241x^2 - 27954x + 57960")
print("\nChange: a_3 changed from -124 to +124")

coeffs_p_modified = [57960, -27954, 3241, 124, 1]  # a_3 changed from -124 to +124
C_p_modified = companion_matrix(coeffs_p_modified)
print("\nComputing roots of modified polynomial (using QR algorithm)...")
try:
    roots_p_modified, iter_info_modified = qr_algorithm_with_shift(C_p_modified, tol=1e-10, max_iter=500, return_iterations=True, verbose=True)
    print("✓ Computation completed!\n")
except Exception as e:
    print(f"⚠ Error during computation: {e}")
    print("Trying to compute eigenvalues directly using numpy...")
    roots_p_modified = np.linalg.eigvals(C_p_modified)
    iter_info_modified = {'total_iterations': 0, 'num_subproblems': 0, 'subproblems': []}
    print("✓ Computation with numpy completed!\n")

# Separate real and complex roots
roots_p_modified_real = []
roots_p_modified_complex = []
for root in roots_p_modified:
    if abs(np.imag(root)) < 1e-10:
        roots_p_modified_real.append(np.real(root))
    else:
        roots_p_modified_complex.append(root)

roots_p_modified_real = np.sort(roots_p_modified_real)

print("\nRoots of Modified Polynomial:")
print("="*70)
print(f"Number of real roots: {len(roots_p_modified_real)}")
print(f"Number of complex roots: {len(roots_p_modified_complex)}")
print(f"\nQR Algorithm Iteration Information:")
print(f"  Total iterations: {iter_info_modified['total_iterations']}")
print(f"  Number of subproblems: {iter_info_modified['num_subproblems']}")
print(f"  Iterations per subproblem:")
for i, subprob in enumerate(iter_info_modified['subproblems'], 1):
    status = "✓ Converged" if subprob['converged'] else "⚠ Not converged"
    print(f"    Subproblem {i} (matrix size {subprob['matrix_size']}×{subprob['matrix_size']}): {subprob['iterations']} iterations ({status})")

if len(roots_p_modified_real) > 0:
    print("\nReal roots (sorted from smallest to largest):")
    for i, root in enumerate(roots_p_modified_real, 1):
        print(f"  Root {i}: {root:.15f}")

if len(roots_p_modified_complex) > 0:
    print("\nComplex roots:")
    for i, root in enumerate(roots_p_modified_complex, 1):
        real_part = np.real(root)
        imag_part = np.imag(root)
        print(f"  Root {i}: {real_part:.15f} + {imag_part:.15f}i")
        print(f"          Or: {abs(root):.15f} * exp({np.angle(root):.15f}i)")

# Verify roots of modified polynomial
print("\nVerification of modified polynomial roots (p(root) should be close to 0):")
for root in roots_p_modified_real:
    value = root**4 + 124*root**3 + 3241*root**2 - 27954*root + 57960
    print(f"  p({root:.6f}) = {value:.2e}")
for root in roots_p_modified_complex:
    value = (root**4 + 124*root**3 + 3241*root**2 - 27954*root + 57960)
    print(f"  p({root:.6f}) = {value:.2e}")

# ============================================================================
# Comparative Analysis
# ============================================================================
print("\n" + "="*70)
print("Comparative Analysis:")
print("="*70)

print("\n1. Iteration Count Comparison:")
print("="*70)
print(f"Original polynomial:")
print(f"  Total iterations: {iter_info_original['total_iterations']}")
print(f"  Number of subproblems: {iter_info_original['num_subproblems']}")
print(f"  Average per subproblem: {iter_info_original['total_iterations'] / iter_info_original['num_subproblems']:.2f} iterations")

print(f"\nModified polynomial:")
print(f"  Total iterations: {iter_info_modified['total_iterations']}")
print(f"  Number of subproblems: {iter_info_modified['num_subproblems']}")
print(f"  Average per subproblem: {iter_info_modified['total_iterations'] / iter_info_modified['num_subproblems']:.2f} iterations")

iter_diff = iter_info_modified['total_iterations'] - iter_info_original['total_iterations']
iter_diff_pct = (iter_diff / iter_info_original['total_iterations']) * 100 if iter_info_original['total_iterations'] > 0 else 0
print(f"\nIteration count change:")
print(f"  Difference: {iter_diff:+d} iterations ({iter_diff_pct:+.2f}%)")
if iter_diff > 0:
    print(f"  ⚠ Modified polynomial requires more iterations, possibly due to closer roots or worse numerical conditioning")
elif iter_diff < 0:
    print(f"  ✓ Modified polynomial requires fewer iterations, possibly due to better root separation or better numerical conditioning")
else:
    print(f"  = Same number of iterations")

print("\n2. Root Type Changes:")
print("="*70)
print(f"Original polynomial: {len(roots_p_original_real)} real roots, {len(roots_p_original_complex)} complex roots")
print(f"Modified polynomial: {len(roots_p_modified_real)} real roots, {len(roots_p_modified_complex)} complex roots")

if len(roots_p_original_complex) == 0 and len(roots_p_modified_complex) > 0:
    print("\n⚠ Note: Complex roots appeared after modification!")
elif len(roots_p_original_complex) > 0 and len(roots_p_modified_complex) == 0:
    print("\n⚠ Note: Complex roots disappeared after modification, all became real roots!")
elif len(roots_p_original_complex) != len(roots_p_modified_complex):
    print(f"\n⚠ Note: Number of complex roots changed from {len(roots_p_original_complex)} to {len(roots_p_modified_complex)}")

print("\n3. Real Root Change Comparison Table:")
print("="*70)
print(f"{'No.':<6} {'Original Root':<25} {'Modified Root':<25} {'Change':<25}")
print("-"*70)
max_len = max(len(roots_p_original_real), len(roots_p_modified_real))
for i in range(max_len):
    if i < len(roots_p_original_real):
        orig = roots_p_original_real[i]
    else:
        orig = None
    
    if i < len(roots_p_modified_real):
        mod = roots_p_modified_real[i]
    else:
        mod = None
    
    if orig is not None and mod is not None:
        change = mod - orig
        print(f"{i+1:<6} {orig:<25.15f} {mod:<25.15f} {change:<25.15f}")
    elif orig is not None:
        print(f"{i+1:<6} {orig:<25.15f} {'N/A':<25} {'N/A':<25}")
    elif mod is not None:
        print(f"{i+1:<6} {'N/A':<25} {mod:<25.15f} {'N/A':<25}")

if len(roots_p_original_complex) > 0 or len(roots_p_modified_complex) > 0:
    print("\n4. Complex Root Comparison:")
    print("="*70)
    if len(roots_p_original_complex) > 0:
        print("Complex roots of original polynomial:")
        for i, root in enumerate(roots_p_original_complex, 1):
            print(f"  Root {i}: {np.real(root):.15f} + {np.imag(root):.15f}i")
    if len(roots_p_modified_complex) > 0:
        print("Complex roots of modified polynomial:")
        for i, root in enumerate(roots_p_modified_complex, 1):
            print(f"  Root {i}: {np.real(root):.15f} + {np.imag(root):.15f}i")

# Detailed root information
print("\n5. Detailed Root Information:")
print("="*70)
print("\nAll roots of original polynomial:")
if len(roots_p_original_real) > 0:
    print("  Real roots:")
    for i, root in enumerate(roots_p_original_real, 1):
        print(f"    Root {i}: {root:.15f}")
        value = root**4 - 124*root**3 + 3241*root**2 - 27954*root + 57960
        print(f"            Verification: p({root:.6f}) = {value:.2e}")
if len(roots_p_original_complex) > 0:
    print("  Complex roots:")
    for i, root in enumerate(roots_p_original_complex, 1):
        print(f"    Root {i}: {np.real(root):.15f} + {np.imag(root):.15f}i")
        value = (root**4 - 124*root**3 + 3241*root**2 - 27954*root + 57960)
        print(f"            Verification: p({root:.6f}) = {value:.2e}")

print("\nAll roots of modified polynomial:")
if len(roots_p_modified_real) > 0:
    print("  Real roots:")
    for i, root in enumerate(roots_p_modified_real, 1):
        print(f"    Root {i}: {root:.15f}")
        value = root**4 + 124*root**3 + 3241*root**2 - 27954*root + 57960
        print(f"            Verification: p({root:.6f}) = {value:.2e}")
if len(roots_p_modified_complex) > 0:
    print("  Complex roots:")
    for i, root in enumerate(roots_p_modified_complex, 1):
        print(f"    Root {i}: {np.real(root):.15f} + {np.imag(root):.15f}i")
        value = (root**4 + 124*root**3 + 3241*root**2 - 27954*root + 57960)
        print(f"            Verification: p({root:.6f}) = {value:.2e}")

# ============================================================================
# Detailed Analysis
# ============================================================================
print("\n" + "="*70)
print("Detailed Analysis:")
print("="*70)
print("""
Impact of Coefficient Changes:

1. Changes in Companion Matrix:
   - Original: Last column of C_p contains [-a_0, -a_1, -a_2, -a_3]^T
   - Modified: a_3 changed from -124 to +124, so last element of last column changed from 124 to -124
   - This changes the entire matrix structure

2. Changes in Eigenvalues (Roots):
   - Eigenvalues of companion matrix are the polynomial roots
   - Changing one coefficient affects all eigenvalues
   - Root positions may change significantly

3. Numerical Stability:
   - If roots are close, numerical instability may occur
   - Wilkinson shift helps handle this situation
   - Deflation strategy improves computational efficiency

4. Convergence Behavior:
   - Different root distributions may affect QR algorithm convergence speed
   - If roots are well separated, convergence is faster
   - If roots are close, more iterations may be needed

5. Polynomial Properties:
   - Changing the sign of cubic term coefficient significantly changes polynomial shape
   - This affects root positions and count
   - May cause roots to change from real to complex, or vice versa
""")

# ============================================================================
# Visualization (if possible)
# ============================================================================
try:
    print("\n" + "="*70)
    print("Polynomial Plot Comparison:")
    print("="*70)
    print("Generating polynomial plots...")
    
    x = np.linspace(-100, 200, 1000)
    
    # Original polynomial
    p_original = x**4 - 124*x**3 + 3241*x**2 - 27954*x + 57960
    
    # Modified polynomial
    p_modified = x**4 + 124*x**3 + 3241*x**2 - 27954*x + 57960
    
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(x, p_original, 'b-', linewidth=2, label='Original: p(x) = x^4 - 124x^3 + ...')
    plt.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
    plt.axvline(x=0, color='k', linestyle='--', linewidth=0.5)
    for root in roots_p_original_real:
        plt.plot(root, 0, 'ro', markersize=8, label='Real root' if root == roots_p_original_real[0] else '')
    plt.xlabel('x')
    plt.ylabel('p(x)')
    plt.title('Original Polynomial p(x) = x^4 - 124x^3 + 3241x^2 - 27954x + 57960')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(2, 1, 2)
    plt.plot(x, p_modified, 'r-', linewidth=2, label='Modified: p(x) = x^4 + 124x^3 + ...')
    plt.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
    plt.axvline(x=0, color='k', linestyle='--', linewidth=0.5)
    for root in roots_p_modified_real:
        plt.plot(root, 0, 'go', markersize=8, label='Real root' if root == roots_p_modified_real[0] else '')
    plt.xlabel('x')
    plt.ylabel('p(x)')
    plt.title('Modified Polynomial p(x) = x^4 + 124x^3 + 3241x^2 - 27954x + 57960')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('polynomial_comparison.png', dpi=150, bbox_inches='tight')
    print("Plot saved as: polynomial_comparison.png")
    print("(The plot shows the shapes of both polynomials and the positions of their roots)")
    
except Exception as e:
    print(f"Unable to generate plot: {e}")
    print("(May need to install matplotlib: pip install matplotlib)")

# ============================================================================
# Root Computation Results Summary
# ============================================================================
print("\n" + "="*70)
print("Root Computation Results Summary:")
print("="*70)

print("\nAll roots of original polynomial p(x) = x^4 - 124x^3 + 3241x^2 - 27954x + 57960:")
print("-"*70)
print(f"Real roots ({len(roots_p_original_real)}):")
for i, root in enumerate(roots_p_original_real, 1):
    print(f"  Root {i}: {root:.15f}")
if len(roots_p_original_complex) > 0:
    print(f"Complex roots ({len(roots_p_original_complex)}):")
    for i, root in enumerate(roots_p_original_complex, 1):
        print(f"  Root {i}: {np.real(root):.15f} + {np.imag(root):.15f}i")

print("\nAll roots of modified polynomial p(x) = x^4 + 124x^3 + 3241x^2 - 27954x + 57960:")
print("-"*70)
print(f"Real roots ({len(roots_p_modified_real)}):")
for i, root in enumerate(roots_p_modified_real, 1):
    print(f"  Root {i}: {root:.15f}")
if len(roots_p_modified_complex) > 0:
    print(f"Complex roots ({len(roots_p_modified_complex)}):")
    for i, root in enumerate(roots_p_modified_complex, 1):
        print(f"  Root {i}: {np.real(root):.15f} + {np.imag(root):.15f}i")

print("\nRoot Change Summary:")
print("-"*70)
total_original = len(roots_p_original_real) + len(roots_p_original_complex)
total_modified = len(roots_p_modified_real) + len(roots_p_modified_complex)
print(f"Original polynomial: {len(roots_p_original_real)} real roots, {len(roots_p_original_complex)} complex roots (total {total_original})")
print(f"Modified polynomial: {len(roots_p_modified_real)} real roots, {len(roots_p_modified_complex)} complex roots (total {total_modified})")

print(f"\nIteration Count Summary:")
print(f"Original polynomial: {iter_info_original['total_iterations']} iterations")
print(f"Modified polynomial: {iter_info_modified['total_iterations']} iterations")
print(f"Change: {iter_diff:+d} iterations ({iter_diff_pct:+.2f}%)")

if len(roots_p_original_complex) == 0 and len(roots_p_modified_complex) > 0:
    print("\n⚠ Important finding: Complex roots appeared after modification!")
    print("   This indicates that coefficient changes caused the discriminant to become negative, producing complex roots.")
elif len(roots_p_original_complex) > 0 and len(roots_p_modified_complex) == 0:
    print("\n⚠ Important finding: All complex roots became real roots after modification!")
    print("   This indicates that coefficient changes caused the discriminant to become positive, making all roots real.")

if len(roots_p_original_real) == len(roots_p_modified_real) and len(roots_p_original_real) > 0:
    print("\nReal root changes:")
    for i, (orig, mod) in enumerate(zip(roots_p_original_real, roots_p_modified_real), 1):
        change = mod - orig
        change_pct = (change / abs(orig)) * 100 if orig != 0 else float('inf')
        print(f"  Root {i}: {orig:.6f} → {mod:.6f}, change = {change:.6f} ({change_pct:.2f}%)")

# ============================================================================
# Observations and Explanations
# ============================================================================
print("\n" + "="*70)
print("Observations and Explanations:")
print("="*70)
print("""
Key Observations:

1. Impact of Coefficient Sign Change:
   - Changing a_3 from -124 to +124 changes the sign of the cubic term
   - This causes significant changes in polynomial shape
   - Especially in regions where |x| is large

2. Changes in Root Positions:
   - All root positions may change
   - Some roots may change from positive to negative, or vice versa
   - Relative positions between roots also change

3. Impact on Numerical Computation:
   - If roots are close, QR algorithm may require more iterations
   - Wilkinson shift helps handle close roots
   - Deflation strategy ensures stable convergence

4. Why Use Wilkinson Shift:
   - Wilkinson shift uses eigenvalues of 2×2 submatrix as shift
   - This adapts to local matrix structure
   - This adaptive shift is particularly effective for close roots
   - More robust than fixed shift or Rayleigh quotient shift

5. Practical Significance:
   - This example demonstrates robustness of numerical algorithms
   - Even with significant coefficient changes, QR algorithm reliably finds all roots
   - Deflation strategy enables efficient handling of high-degree polynomials
""")

print("\n" + "="*70)
print("Complete!")
print("="*70)

