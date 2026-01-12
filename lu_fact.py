import numpy as np

def lu_inverse(A):
    n = A.shape[0]
    L = np.eye(n)
    U = A.copy().astype(float)
    
    # LU decomposition
    for i in range(n):
        for j in range(i+1, n):
            L[j, i] = U[j, i] / U[i, i]
            U[j, i:] -= L[j, i] * U[i, i:]
    
    # Solve L * Y = I
    Y = np.linalg.solve(L, np.eye(n))
    # Solve U * A_inv = Y
    A_inv = np.linalg.solve(U, Y)
    
    return A_inv

A = np.array([[4, 1, 0],
              [1, 4, 1],
              [0, 1, 4]], dtype=float)
A_inv = lu_inverse(A)
print("LU Inverse:")
print(A_inv)
print("Check A * A_inv:")
print(np.dot(A, A_inv))