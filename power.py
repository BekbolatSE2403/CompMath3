import numpy as np

def power_method(A, x0, tol=1e-6, max_iter=100):
    x = x0 / np.linalg.norm(x0)
    for i in range(max_iter):
        y = np.dot(A, x)
        x_new = y / np.linalg.norm(y)
        lambda_est = np.dot(x_new.T, np.dot(A, x_new))
        if np.linalg.norm(x_new - x) < tol:
            break
        x = x_new
    return lambda_est, x_new

A = np.array([[4, 1],
              [2, 3]], dtype=float)
x0 = np.array([1, 1], dtype=float)
lambda1, v1 = power_method(A, x0, tol=0.01)
print("\nPower Method:")
print(f"Dominant eigenvalue: {lambda1:.4f}")
print(f"Corresponding eigenvector: {v1}")