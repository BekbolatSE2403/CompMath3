import numpy as np

def iterative_inverse(A, B, iterations=10):
    I = np.eye(A.shape[0])
    for _ in range(iterations):
        E = np.dot(A, B) - I
        B = np.dot(B, I - E + np.dot(E, E))  
    return B

A = np.array([[4, 2],
              [1, 3]], dtype=float)
B0 = np.array([[0.75, -0.5],
               [0.25, 1.0]], dtype=float)
B_refined = iterative_inverse(A, B0, iterations=2)
print("\nIterative Refined Inverse:")
print(B_refined)