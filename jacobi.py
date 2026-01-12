import numpy as np

def jacobi_method(A, tol=1e-6, max_iter=1000):
    n = A.shape[0]
    V = np.eye(n)
    
    for _ in range(max_iter):
        # Find largest off-diagonal element
        off_diag = np.abs(A - np.diag(np.diag(A)))
        p, q = np.unravel_index(np.argmax(off_diag), A.shape)
        
        if off_diag[p, q] < tol:
            break
        
        # Compute rotation
        if A[p, p] == A[q, q]:
            theta = np.pi / 4
        else:
            theta = 0.5 * np.arctan(2 * A[p, q] / (A[p, p] - A[q, q]))
        c, s = np.cos(theta), np.sin(theta)
        
        J = np.eye(n)
        J[p, p] = c
        J[q, q] = c
        J[p, q] = s
        J[q, p] = -s
        
        # Apply rotation
        A = J.T @ A @ J
        V = V @ J
    
    eigenvalues = np.diag(A)
    eigenvectors = V
    return eigenvalues, eigenvectors

A = np.array([[4, 1, 2],
              [1, 3, 5],
              [2, 5, 6]], dtype=float)
eigvals, eigvecs = jacobi_method(A, tol=1e-3)
print("\nJacobi Method:")
print("Eigenvalues:", eigvals)
print("Eigenvectors (columns):")
print(eigvecs)