import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    A = np.asarray(A)
    N,d = A.shape
    out = np.empty((d,N), dtype=A.dtype)
    for i in range(N):
        for j in range(d):
            out[j][i] = A[i][j]

    return out
