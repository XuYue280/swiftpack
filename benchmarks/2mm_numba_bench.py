import os

# Set single-threaded execution for external BLAS/parallel libraries
# (must run before numpy is imported, or the BLAS library ignores it)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"  # For Apple Accelerate framework
os.environ["NUMEXPR_NUM_THREADS"] = "1"     # For NumExpr
os.environ["BLIS_NUM_THREADS"] = "1"        # For BLIS

import sys
import time
import matplotlib.pyplot as plt
from numba import njit, prange
import numpy as np

# Default Matrix Dimensions & Block Sizes
N = 512
# Hyperparameters tuned for 1 CPU / 1 core (AVX2 + FMA: one vector = 4 doubles).
# Values picked as the fastest in a single-core sweep at N=512.
BLOCK_SIZE = 16         # Baseline 6: i/k tile size
L2_BLOCK_I = 32         # Baseline 8: rows of A per task (outer, L2 level)
L2_BLOCK_K = 128        # Baseline 8: k-block depth (outer, L2 level); inner register block is 4 x 4
RF_MC = 64              # Baseline 9: rows of A per task (multiple of 4)
RF_NC = 48              # Baseline 9: columns of temp (rows of Bt / C) per block (multiple of 3)
SF_MC = 256             # Baseline 10: rows of A per task (multiple of 4)
SF_KT = 384             # Baseline 10: width of the temp strip kept in L1 (multiple of 3)
SF_KC = 512             # Baseline 10: k-depth per block in step 1 (S accumulates over k blocks)
DOT_MC = 128            # Baseline 12: rows of A per block
DOT_NC = 192            # Baseline 12: columns of Bt / Ct per block (multiple of 3)
DOT_KC = 512            # Baseline 12: k-depth per block
BLAS_BLOCK_SIZE = 512   # Baselines 14, 16: rows of A per BLAS call (single core: no split)

# 2MM is defined as
# D := alpha * A * B * C + beta * D, where alpha and beta are scalars, and A, B, C, D are matrices.
# 1. A' = alpha * A
# 2. temp = A' * B
# 3. D := temp * C + beta * D

# total_flops = 4N^3 + 2N^2


# ---------------------------------------------------------
# Baseline 0: Pure Python Naive 2mm 
# ---------------------------------------------------------
def _2mm_python_0(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))
    
    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]


# ---------------------------------------------------------
# Baseline 1: Naive 2mm in Numba 
# ---------------------------------------------------------
@njit
def _2mm_numba_1(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]



# ---------------------------------------------------------
# Baseline 2: Loop Order Permutations (6 x 6 = 36 combinations)
# ---------------------------------------------------------
@njit
def _2mm_ijk_ijk_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]


@njit
def _2mm_ijk_ikj_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ikj
    for i in range(n):
        for k in range(n):
            for j in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_ijk_jik_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order jik
    for j in range(n):
        for i in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_ijk_jki_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order jki
    for j in range(n):
        for k in range(n):
            for i in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_ijk_kij_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order kij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_ijk_kji_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order kji
    for k in range(n):
        for j in range(n):
            for i in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_ikj_ijk_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ikj
    for i in range(n):
        for k in range(n):
            for j in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_ikj_ikj_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ikj
    for i in range(n):
        for k in range(n):
            for j in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ikj
    for i in range(n):
        for k in range(n):
            for j in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_ikj_jik_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ikj
    for i in range(n):
        for k in range(n):
            for j in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order jik
    for j in range(n):
        for i in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_ikj_jki_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ikj
    for i in range(n):
        for k in range(n):
            for j in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order jki
    for j in range(n):
        for k in range(n):
            for i in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_ikj_kij_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ikj
    for i in range(n):
        for k in range(n):
            for j in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order kij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_ikj_kji_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order ikj
    for i in range(n):
        for k in range(n):
            for j in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order kji
    for k in range(n):
        for j in range(n):
            for i in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_jik_ijk_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order jik
    for j in range(n):
        for i in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_jik_ikj_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order jik
    for j in range(n):
        for i in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ikj
    for i in range(n):
        for k in range(n):
            for j in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_jik_jik_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order jik
    for j in range(n):
        for i in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order jik
    for j in range(n):
        for i in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_jik_jki_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order jik
    for j in range(n):
        for i in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order jki
    for j in range(n):
        for k in range(n):
            for i in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_jik_kij_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order jik
    for j in range(n):
        for i in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order kij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_jik_kji_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order jik
    for j in range(n):
        for i in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order kji
    for k in range(n):
        for j in range(n):
            for i in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_jki_ijk_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order jki
    for j in range(n):
        for k in range(n):
            for i in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_jki_ikj_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order jki
    for j in range(n):
        for k in range(n):
            for i in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ikj
    for i in range(n):
        for k in range(n):
            for j in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_jki_jik_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order jki
    for j in range(n):
        for k in range(n):
            for i in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order jik
    for j in range(n):
        for i in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_jki_jki_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order jki
    for j in range(n):
        for k in range(n):
            for i in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order jki
    for j in range(n):
        for k in range(n):
            for i in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_jki_kij_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order jki
    for j in range(n):
        for k in range(n):
            for i in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order kij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_jki_kji_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order jki
    for j in range(n):
        for k in range(n):
            for i in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order kji
    for k in range(n):
        for j in range(n):
            for i in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_kij_ijk_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order kij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_kij_ikj_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order kij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ikj
    for i in range(n):
        for k in range(n):
            for j in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_kij_jik_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order kij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order jik
    for j in range(n):
        for i in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_kij_jki_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order kij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order jki
    for j in range(n):
        for k in range(n):
            for i in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_kij_kij_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order kij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order kij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_kij_kji_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order kij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order kji
    for k in range(n):
        for j in range(n):
            for i in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_kji_ijk_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order kji
    for k in range(n):
        for j in range(n):
            for i in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ijk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_kji_ikj_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order kji
    for k in range(n):
        for j in range(n):
            for i in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order ikj
    for i in range(n):
        for k in range(n):
            for j in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_kji_jik_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order kji
    for k in range(n):
        for j in range(n):
            for i in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order jik
    for j in range(n):
        for i in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_kji_jki_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order kji
    for k in range(n):
        for j in range(n):
            for i in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order jki
    for j in range(n):
        for k in range(n):
            for i in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_kji_kij_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order kji
    for k in range(n):
        for j in range(n):
            for i in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order kij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                D[i, j] += temp[i, k] * C[k, j]

@njit
def _2mm_kji_kji_2(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n))

    # 2N^2
    for i in range(n):
        for j in range(n):
            A[i, j] *= alpha
            D[i, j] *= beta

    # 2N^3: temp = A' * B, loop order kji
    for k in range(n):
        for j in range(n):
            for i in range(n):
                temp[i, j] += A[i, k] * B[k, j]

    # 2N^3: D += temp * C, loop order kji
    for k in range(n):
        for j in range(n):
            for i in range(n):
                D[i, j] += temp[i, k] * C[k, j]



# ---------------------------------------------------------
# Baseline 3: loop fusion, ikj
# ---------------------------------------------------------
@njit
def _2mm_fusion_ikj_3(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp_row = np.zeros(n, dtype=A.dtype)

    for i in range(n):
        temp_row[:] = 0

        for k in range(n): #2N^2
            A[i, k] *= alpha
            D[i, k] *= beta
            a = A[i, k]

            for j in range(n): #2N^3
                temp_row[j] += a * B[k, j]


        for k in range(n):
            t = temp_row[k]

            for j in range(n): #2N^3
                D[i, j] += t * C[k, j]



# ---------------------------------------------------------
# Baseline 4: Optimization Flags for ikj fusion
# ---------------------------------------------------------
@njit(fastmath=True)
def _2mm_opt_flags_fusion_ikj_4(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp_row = np.zeros(n, dtype=A.dtype)

    for i in range(n):
        temp_row[:] = 0

        for k in range(n): #2N^2
            A[i, k] *= alpha
            D[i, k] *= beta
            a = A[i, k]

            for j in range(n): #2N^3
                temp_row[j] += a * B[k, j]


        for k in range(n):
            t = temp_row[k]

            for j in range(n): #2N^3
                D[i, j] += t * C[k, j]


# ---------------------------------------------------------
# Baseline 5: Parallel Loop Versions (ikj is the best)
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def _2mm_parallel_i_5(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n), dtype=A.dtype)

    for i in prange(n):
        for k in prange(n):
            A[i, k] *= alpha
            a = A[i, k]
            for j in prange(n):
                temp[i, j] += a * B[k, j]

    for i in prange(n):
        for j in prange(n):
            D[i, j] *= beta
        for k in prange(n):
            t = temp[i, k]
            for j in prange(n):
                D[i, j] += t * C[k, j]


@njit(parallel=True, fastmath=True)
def _2mm_parallel_fusion_ikj_5(alpha, beta, A, B, C, D):
    n = A.shape[0]
    temp = np.zeros((n, n), dtype=A.dtype)

    for i in prange(n):
        for k in prange(n): #2N^2
            A[i, k] *= alpha
            D[i, k] *= beta
            a = A[i, k]

            for j in prange(n): #2N^3
                temp[i, j] += a * B[k, j]
            

        for k in prange(n):
            t = temp[i, k]

            for j in prange(n): #2N^3
                D[i, j] += t * C[k, j]


# ---------------------------------------------------------
# Baseline 6: Blocked (Tiled) Parallel I Code
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def _2mm_blocked_parallel_6(alpha, beta, A, B, C, D):
    n = A.shape[0]
    bs = BLOCK_SIZE
    temp = np.zeros((n, n), dtype=A.dtype)

    num_i_blocks = (n + bs - 1) // bs

    # temp = (alpha * A) @ B
    for b in prange(num_i_blocks):
        i_block = b * bs
        i_end = min(i_block + bs, n)

        for i in range(i_block, i_end):
            for k in range(n):
                A[i, k] *= alpha

        for k_block in range(0, n, bs):
            k_end = min(k_block + bs, n)

            for i in range(i_block, i_end):
                temp_row = temp[i]
                for k in range(k_block, k_end):
                    a = A[i, k]
                    B_row = B[k]
                    for j in range(n):
                        temp_row[j] += a * B_row[j]

    # D = beta * D + temp @ C
    for b in prange(num_i_blocks):
        i_block = b * bs
        i_end = min(i_block + bs, n)

        for i in range(i_block, i_end):
            for j in range(n):
                D[i, j] *= beta

        for k_block in range(0, n, bs):
            k_end = min(k_block + bs, n)

            for i in range(i_block, i_end):
                D_row = D[i]
                for k in range(k_block, k_end):
                    t = temp[i, k]
                    C_row = C[k]
                    for j in range(n):
                        D_row[j] += t * C_row[j]


@njit(parallel=True, fastmath=True)
def _2mm_parallel_fusion_blocked_6(alpha, beta, A, B, C, D):
    n = A.shape[0]
    bs = BLOCK_SIZE
    temp = np.zeros((n, n), dtype=A.dtype)

    num_i_blocks = (n + bs - 1) // bs

    for b in prange(num_i_blocks):
        i_block = b * bs
        i_end = min(i_block + bs, n)

        # scale up
        for i in range(i_block, i_end):
            for j in range(n):
                A[i, j] *= alpha
                D[i, j] *= beta

        # temp = A @ B
        for k_block in range(0, n, bs):
            k_end = min(k_block + bs, n)

            for i in range(i_block, i_end):
                temp_row = temp[i]
                for k in range(k_block, k_end):
                    a = A[i, k]
                    B_row = B[k]
                    for j in range(n):
                        temp_row[j] += a * B_row[j]

        # D += temp @ C
        for k_block in range(0, n, bs):
            k_end = min(k_block + bs, n)

            for i in range(i_block, i_end):
                D_row = D[i]
                for k in range(k_block, k_end):
                    t = temp[i, k]
                    C_row = C[k]
                    for j in range(n):
                        D_row[j] += t * C_row[j]


# ---------------------------------------------------------
# Baseline 7: loop unrolling
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def _2mm_loop_unrolling_7(alpha, beta, A, B, C, D):
    n = A.shape[0]
    n4 = n - n % 4

    for i in prange(n):
        temp_row = np.zeros(n, dtype=A.dtype)

        for k in range(0, n4, 4):
            A[i, k]     *= alpha
            A[i, k + 1] *= alpha
            A[i, k + 2] *= alpha
            A[i, k + 3] *= alpha

            D[i, k]     *= beta
            D[i, k + 1] *= beta
            D[i, k + 2] *= beta
            D[i, k + 3] *= beta

            a0 = A[i, k]
            a1 = A[i, k + 1]
            a2 = A[i, k + 2]
            a3 = A[i, k + 3]

            for j in prange(n):
                temp_row[j] += a0 * B[k, j]
                temp_row[j] += a1 * B[k + 1, j]
                temp_row[j] += a2 * B[k + 2, j]
                temp_row[j] += a3 * B[k + 3, j]

        # tail
        for k in range(n4, n):
            A[i, k] *= alpha
            D[i, k] *= beta
            a = A[i, k]

            for j in prange(n):
                temp_row[j] += a * B[k, j]



        for k in range(0, n4, 4):
            t0 = temp_row[k]
            t1 = temp_row[k + 1]
            t2 = temp_row[k + 2]
            t3 = temp_row[k + 3]

            for j in prange(n):
                D[i, j] += t0 * C[k, j]
                D[i, j] += t1 * C[k + 1, j]
                D[i, j] += t2 * C[k + 2, j]
                D[i, j] += t3 * C[k + 3, j]

        # tail
        for k in range(n4, n):
            t = temp_row[k]

            for j in prange(n):
                D[i, j] += t * C[k, j]


# ---------------------------------------------------------
# Baseline 8: two-level blocking on i and k (no transpose)
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def _2mm_two_level_block_8(alpha, beta, A, B, C, D):
    n = A.shape[0]
    MC = L2_BLOCK_I
    KC = L2_BLOCK_K

    for task in prange((n + MC - 1) // MC):
        i0 = task * MC
        h = min(MC, n - i0)
        hr = h - h % 4
        T = np.zeros((h, n), dtype=A.dtype)

        # scale up
        for r in range(h):
            for j in range(n):
                D[i0 + r, j] *= beta

        # temp = alpha * A @ B
        for kb in range(0, n, KC):
            ke = min(kb + KC, n)
            kr = kb + (ke - kb) // 4 * 4

            for r in range(0, hr, 4):
                T0 = T[r]
                T1 = T[r + 1]
                T2 = T[r + 2]
                T3 = T[r + 3]

                for k in range(kb, kr, 4):
                    a0_0 = alpha * A[i0 + r, k]; a0_1 = alpha * A[i0 + r, k + 1]; a0_2 = alpha * A[i0 + r, k + 2]; a0_3 = alpha * A[i0 + r, k + 3]
                    a1_0 = alpha * A[i0 + r + 1, k]; a1_1 = alpha * A[i0 + r + 1, k + 1]; a1_2 = alpha * A[i0 + r + 1, k + 2]; a1_3 = alpha * A[i0 + r + 1, k + 3]
                    a2_0 = alpha * A[i0 + r + 2, k]; a2_1 = alpha * A[i0 + r + 2, k + 1]; a2_2 = alpha * A[i0 + r + 2, k + 2]; a2_3 = alpha * A[i0 + r + 2, k + 3]
                    a3_0 = alpha * A[i0 + r + 3, k]; a3_1 = alpha * A[i0 + r + 3, k + 1]; a3_2 = alpha * A[i0 + r + 3, k + 2]; a3_3 = alpha * A[i0 + r + 3, k + 3]
                    B0 = B[k]
                    B1 = B[k + 1]
                    B2 = B[k + 2]
                    B3 = B[k + 3]
                    for j in range(n):
                        m0 = B0[j]; m1 = B1[j]; m2 = B2[j]; m3 = B3[j]
                        T0[j] += a0_0 * m0 + a0_1 * m1 + a0_2 * m2 + a0_3 * m3
                        T1[j] += a1_0 * m0 + a1_1 * m1 + a1_2 * m2 + a1_3 * m3
                        T2[j] += a2_0 * m0 + a2_1 * m1 + a2_2 * m2 + a2_3 * m3
                        T3[j] += a3_0 * m0 + a3_1 * m1 + a3_2 * m2 + a3_3 * m3

                # tail
                for k in range(kr, ke):
                    a0 = alpha * A[i0 + r, k]
                    a1 = alpha * A[i0 + r + 1, k]
                    a2 = alpha * A[i0 + r + 2, k]
                    a3 = alpha * A[i0 + r + 3, k]
                    Bk = B[k]
                    for j in range(n):
                        m = Bk[j]
                        T0[j] += a0 * m
                        T1[j] += a1 * m
                        T2[j] += a2 * m
                        T3[j] += a3 * m

            # tail
            for r in range(hr, h):
                dr = T[r]
                for k in range(kb, ke):
                    c = alpha * A[i0 + r, k]
                    Bk = B[k]
                    for j in range(n):
                        dr[j] += c * Bk[j]

        # D += temp @ C
        for kb in range(0, n, KC):
            ke = min(kb + KC, n)
            kr = kb + (ke - kb) // 4 * 4

            for r in range(0, hr, 4):
                D0 = D[i0 + r]
                D1 = D[i0 + r + 1]
                D2 = D[i0 + r + 2]
                D3 = D[i0 + r + 3]

                for k in range(kb, kr, 4):
                    t0_0 = T[r, k]; t0_1 = T[r, k + 1]; t0_2 = T[r, k + 2]; t0_3 = T[r, k + 3]
                    t1_0 = T[r + 1, k]; t1_1 = T[r + 1, k + 1]; t1_2 = T[r + 1, k + 2]; t1_3 = T[r + 1, k + 3]
                    t2_0 = T[r + 2, k]; t2_1 = T[r + 2, k + 1]; t2_2 = T[r + 2, k + 2]; t2_3 = T[r + 2, k + 3]
                    t3_0 = T[r + 3, k]; t3_1 = T[r + 3, k + 1]; t3_2 = T[r + 3, k + 2]; t3_3 = T[r + 3, k + 3]
                    C0 = C[k]
                    C1 = C[k + 1]
                    C2 = C[k + 2]
                    C3 = C[k + 3]
                    for j in range(n):
                        m0 = C0[j]; m1 = C1[j]; m2 = C2[j]; m3 = C3[j]
                        D0[j] += t0_0 * m0 + t0_1 * m1 + t0_2 * m2 + t0_3 * m3
                        D1[j] += t1_0 * m0 + t1_1 * m1 + t1_2 * m2 + t1_3 * m3
                        D2[j] += t2_0 * m0 + t2_1 * m1 + t2_2 * m2 + t2_3 * m3
                        D3[j] += t3_0 * m0 + t3_1 * m1 + t3_2 * m2 + t3_3 * m3

                # tail
                for k in range(kr, ke):
                    t0 = T[r, k]
                    t1 = T[r + 1, k]
                    t2 = T[r + 2, k]
                    t3 = T[r + 3, k]
                    Ck = C[k]
                    for j in range(n):
                        m = Ck[j]
                        D0[j] += t0 * m
                        D1[j] += t1 * m
                        D2[j] += t2 * m
                        D3[j] += t3 * m

            # tail
            for r in range(hr, h):
                dr = D[i0 + r]
                for k in range(kb, ke):
                    c = T[r, k]
                    Ck = C[k]
                    for j in range(n):
                        dr[j] += c * Ck[j]


# ---------------------------------------------------------
# Baseline 9: register fusion of the two multiplications (temp never stored)
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def _2mm_register_fusion_4x3_9(alpha, beta, A, Bt, C, D):
    n = A.shape[0]
    MC = RF_MC
    NC = RF_NC

    for task in prange((n + MC - 1) // MC):
        i0 = task * MC
        h = min(MC, n - i0)
        h4 = h - h % 4

        # scale up
        for r in range(h):
            for jj in range(n):
                D[i0 + r, jj] *= beta

        for jb in range(0, n, NC):
            je = min(jb + NC, n)
            j3 = jb + (je - jb) // 3 * 3

            for r in range(0, h4, 4):
                a0 = A[i0 + r]
                a1 = A[i0 + r + 1]
                a2 = A[i0 + r + 2]
                a3 = A[i0 + r + 3]
                D0 = D[i0 + r]
                D1 = D[i0 + r + 1]
                D2 = D[i0 + r + 2]
                D3 = D[i0 + r + 3]

                for j in range(jb, j3, 3):
                    # step 1: temp[r:r+4, j:j+3] over all k, in registers
                    b0 = Bt[j]
                    b1 = Bt[j + 1]
                    b2 = Bt[j + 2]
                    s00 = 0.0; s01 = 0.0; s02 = 0.0
                    s10 = 0.0; s11 = 0.0; s12 = 0.0
                    s20 = 0.0; s21 = 0.0; s22 = 0.0
                    s30 = 0.0; s31 = 0.0; s32 = 0.0

                    for k in range(n):
                        x0 = b0[k]
                        x1 = b1[k]
                        x2 = b2[k]
                        y0 = a0[k]
                        s00 += y0 * x0; s01 += y0 * x1; s02 += y0 * x2
                        y1 = a1[k]
                        s10 += y1 * x0; s11 += y1 * x1; s12 += y1 * x2
                        y2 = a2[k]
                        s20 += y2 * x0; s21 += y2 * x1; s22 += y2 * x2
                        y3 = a3[k]
                        s30 += y3 * x0; s31 += y3 * x1; s32 += y3 * x2

                    t00 = alpha * s00; t01 = alpha * s01; t02 = alpha * s02
                    t10 = alpha * s10; t11 = alpha * s11; t12 = alpha * s12
                    t20 = alpha * s20; t21 = alpha * s21; t22 = alpha * s22
                    t30 = alpha * s30; t31 = alpha * s31; t32 = alpha * s32

                    # step 2: D[r:r+4, :] += tile @ C[j:j+3, :]
                    C0 = C[j]
                    C1 = C[j + 1]
                    C2 = C[j + 2]
                    for jj in range(n):
                        c0 = C0[jj]; c1 = C1[jj]; c2 = C2[jj]
                        D0[jj] += t00 * c0 + t01 * c1 + t02 * c2
                        D1[jj] += t10 * c0 + t11 * c1 + t12 * c2
                        D2[jj] += t20 * c0 + t21 * c1 + t22 * c2
                        D3[jj] += t30 * c0 + t31 * c1 + t32 * c2

                # tail
                for j in range(j3, je):
                    b = Bt[j]
                    s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
                    for k in range(n):
                        x = b[k]
                        s0 += a0[k] * x
                        s1 += a1[k] * x
                        s2 += a2[k] * x
                        s3 += a3[k] * x
                    t0 = alpha * s0; t1 = alpha * s1; t2 = alpha * s2; t3 = alpha * s3
                    Cj = C[j]
                    for jj in range(n):
                        c = Cj[jj]
                        D0[jj] += t0 * c
                        D1[jj] += t1 * c
                        D2[jj] += t2 * c
                        D3[jj] += t3 * c

            # tail
            for r in range(h4, h):
                a = A[i0 + r]
                Dr = D[i0 + r]
                for j in range(jb, je):
                    b = Bt[j]
                    s = 0.0
                    for k in range(n):
                        s += a[k] * b[k]
                    t = alpha * s
                    Cj = C[j]
                    for jj in range(n):
                        Dr[jj] += t * Cj[jj]


# ---------------------------------------------------------
# Baseline 10: blocked register fusion of the two multiplications (temp lives only in L1)
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def _2mm_blocked_register_fusion_4x3_10(alpha, beta, A, Bt, Ct, D):
    n = A.shape[0]
    MC = SF_MC
    KT = SF_KT
    KC = SF_KC
    n3 = n - n % 3

    for task in prange((n + MC - 1) // MC):
        i0 = task * MC
        h = min(MC, n - i0)
        h4 = h - h % 4
        S = np.empty((4, KT), dtype=A.dtype)  # temp strip, small enough for L1

        for jb in range(0, n, KT):
            je = min(jb + KT, n)
            sw = je - jb
            sw3 = sw - sw % 3
            first = jb == 0

            for r in range(0, h4, 4):
                a0 = A[i0 + r]
                a1 = A[i0 + r + 1]
                a2 = A[i0 + r + 2]
                a3 = A[i0 + r + 3]

                # step 1: S = alpha * temp[r:r+4, jb:je], 4x3 tiles, k cut into KC blocks;
                # S accumulates over the k blocks in L1, so it is complete before step 2
                for kb in range(0, n, KC):
                    ke = min(kb + KC, n)
                    kw = ke - kb
                    firstk = kb == 0
                    x0 = a0[kb:ke]
                    x1 = a1[kb:ke]
                    x2 = a2[kb:ke]
                    x3 = a3[kb:ke]

                    for t in range(0, sw3, 3):
                        b0 = Bt[jb + t, kb:ke]
                        b1 = Bt[jb + t + 1, kb:ke]
                        b2 = Bt[jb + t + 2, kb:ke]
                        s00 = 0.0; s01 = 0.0; s02 = 0.0
                        s10 = 0.0; s11 = 0.0; s12 = 0.0
                        s20 = 0.0; s21 = 0.0; s22 = 0.0
                        s30 = 0.0; s31 = 0.0; s32 = 0.0

                        for k in range(kw):
                            x0b = b0[k]
                            x1b = b1[k]
                            x2b = b2[k]
                            y0 = x0[k]
                            s00 += y0 * x0b; s01 += y0 * x1b; s02 += y0 * x2b
                            y1 = x1[k]
                            s10 += y1 * x0b; s11 += y1 * x1b; s12 += y1 * x2b
                            y2 = x2[k]
                            s20 += y2 * x0b; s21 += y2 * x1b; s22 += y2 * x2b
                            y3 = x3[k]
                            s30 += y3 * x0b; s31 += y3 * x1b; s32 += y3 * x2b

                        if firstk:
                            S[0, t] = alpha * s00; S[0, t + 1] = alpha * s01; S[0, t + 2] = alpha * s02
                            S[1, t] = alpha * s10; S[1, t + 1] = alpha * s11; S[1, t + 2] = alpha * s12
                            S[2, t] = alpha * s20; S[2, t + 1] = alpha * s21; S[2, t + 2] = alpha * s22
                            S[3, t] = alpha * s30; S[3, t + 1] = alpha * s31; S[3, t + 2] = alpha * s32
                        else:
                            S[0, t] += alpha * s00; S[0, t + 1] += alpha * s01; S[0, t + 2] += alpha * s02
                            S[1, t] += alpha * s10; S[1, t + 1] += alpha * s11; S[1, t + 2] += alpha * s12
                            S[2, t] += alpha * s20; S[2, t + 1] += alpha * s21; S[2, t + 2] += alpha * s22
                            S[3, t] += alpha * s30; S[3, t + 1] += alpha * s31; S[3, t + 2] += alpha * s32

                    # tail
                    for t in range(sw3, sw):
                        b = Bt[jb + t, kb:ke]
                        s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
                        for k in range(kw):
                            xb = b[k]
                            s0 += x0[k] * xb
                            s1 += x1[k] * xb
                            s2 += x2[k] * xb
                            s3 += x3[k] * xb
                        if firstk:
                            S[0, t] = alpha * s0; S[1, t] = alpha * s1; S[2, t] = alpha * s2; S[3, t] = alpha * s3
                        else:
                            S[0, t] += alpha * s0; S[1, t] += alpha * s1; S[2, t] += alpha * s2; S[3, t] += alpha * s3

                # step 2: D[r:r+4, :] (+)= S @ C[jb:je, :], 4x3 tiles of D, sum over the strip
                t0 = S[0, :sw]
                t1 = S[1, :sw]
                t2 = S[2, :sw]
                t3 = S[3, :sw]

                for jj in range(0, n3, 3):
                    c0 = Ct[jj, jb:je]
                    c1 = Ct[jj + 1, jb:je]
                    c2 = Ct[jj + 2, jb:je]
                    s00 = 0.0; s01 = 0.0; s02 = 0.0
                    s10 = 0.0; s11 = 0.0; s12 = 0.0
                    s20 = 0.0; s21 = 0.0; s22 = 0.0
                    s30 = 0.0; s31 = 0.0; s32 = 0.0

                    for t in range(sw):
                        x0 = c0[t]
                        x1 = c1[t]
                        x2 = c2[t]
                        y0 = t0[t]
                        s00 += y0 * x0; s01 += y0 * x1; s02 += y0 * x2
                        y1 = t1[t]
                        s10 += y1 * x0; s11 += y1 * x1; s12 += y1 * x2
                        y2 = t2[t]
                        s20 += y2 * x0; s21 += y2 * x1; s22 += y2 * x2
                        y3 = t3[t]
                        s30 += y3 * x0; s31 += y3 * x1; s32 += y3 * x2

                    if first:
                        D[i0 + r, jj] = beta * D[i0 + r, jj] + s00
                        D[i0 + r, jj + 1] = beta * D[i0 + r, jj + 1] + s01
                        D[i0 + r, jj + 2] = beta * D[i0 + r, jj + 2] + s02
                        D[i0 + r + 1, jj] = beta * D[i0 + r + 1, jj] + s10
                        D[i0 + r + 1, jj + 1] = beta * D[i0 + r + 1, jj + 1] + s11
                        D[i0 + r + 1, jj + 2] = beta * D[i0 + r + 1, jj + 2] + s12
                        D[i0 + r + 2, jj] = beta * D[i0 + r + 2, jj] + s20
                        D[i0 + r + 2, jj + 1] = beta * D[i0 + r + 2, jj + 1] + s21
                        D[i0 + r + 2, jj + 2] = beta * D[i0 + r + 2, jj + 2] + s22
                        D[i0 + r + 3, jj] = beta * D[i0 + r + 3, jj] + s30
                        D[i0 + r + 3, jj + 1] = beta * D[i0 + r + 3, jj + 1] + s31
                        D[i0 + r + 3, jj + 2] = beta * D[i0 + r + 3, jj + 2] + s32
                    else:
                        D[i0 + r, jj] += s00; D[i0 + r, jj + 1] += s01; D[i0 + r, jj + 2] += s02
                        D[i0 + r + 1, jj] += s10; D[i0 + r + 1, jj + 1] += s11; D[i0 + r + 1, jj + 2] += s12
                        D[i0 + r + 2, jj] += s20; D[i0 + r + 2, jj + 1] += s21; D[i0 + r + 2, jj + 2] += s22
                        D[i0 + r + 3, jj] += s30; D[i0 + r + 3, jj + 1] += s31; D[i0 + r + 3, jj + 2] += s32

                # tail
                for jj in range(n3, n):
                    c = Ct[jj, jb:je]
                    s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
                    for t in range(sw):
                        x = c[t]
                        s0 += t0[t] * x
                        s1 += t1[t] * x
                        s2 += t2[t] * x
                        s3 += t3[t] * x
                    if first:
                        D[i0 + r, jj] = beta * D[i0 + r, jj] + s0
                        D[i0 + r + 1, jj] = beta * D[i0 + r + 1, jj] + s1
                        D[i0 + r + 2, jj] = beta * D[i0 + r + 2, jj] + s2
                        D[i0 + r + 3, jj] = beta * D[i0 + r + 3, jj] + s3
                    else:
                        D[i0 + r, jj] += s0; D[i0 + r + 1, jj] += s1; D[i0 + r + 2, jj] += s2; D[i0 + r + 3, jj] += s3

            # tail: leftover rows, one row at a time with a 1-row strip
            for r in range(h4, h):
                a = A[i0 + r]
                for t in range(sw):
                    b = Bt[jb + t]
                    s = 0.0
                    for k in range(n):
                        s += a[k] * b[k]
                    S[0, t] = alpha * s
                t0 = S[0, :sw]
                for jj in range(n):
                    c = Ct[jj, jb:je]
                    s = 0.0
                    for t in range(sw):
                        s += t0[t] * c[t]
                    if first:
                        D[i0 + r, jj] = beta * D[i0 + r, jj] + s
                    else:
                        D[i0 + r, jj] += s


# ---------------------------------------------------------
# Baseline 11: blocked register micro kernels 2x2 / 4x4 on the original B, C
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def _2mm_MK_2x2_11(alpha, beta, A, B, C, D):
    n = A.shape[0]
    MC = DOT_MC
    NC = DOT_NC
    KC = DOT_KC

    for task in prange((n + MC - 1) // MC):
        i0 = task * MC
        h = min(MC, n - i0)
        h2 = h - h % 2
        temp = np.zeros((h, n), dtype=A.dtype)

        # temp = A @ B: temp[r, j] = sum_k A[i0 + r, k] * B[k, j]
        for kb in range(0, n, KC):
            ke = min(kb + KC, n)
            kw = ke - kb

            for jb in range(0, n, NC):
                je = min(jb + NC, n)
                j2 = jb + (je - jb) // 2 * 2

                for r in range(0, h2, 2):
                    a0 = A[i0 + r, kb:ke]
                    a1 = A[i0 + r + 1, kb:ke]

                    for j in range(jb, j2, 2):
                        s00 = 0.0; s01 = 0.0
                        s10 = 0.0; s11 = 0.0

                        for k in range(kw):
                            x0 = B[kb + k, j]
                            x1 = B[kb + k, j + 1]
                            y0 = a0[k]
                            s00 += y0 * x0; s01 += y0 * x1
                            y1 = a1[k]
                            s10 += y1 * x0; s11 += y1 * x1

                        temp[r, j] += s00; temp[r, j + 1] += s01
                        temp[r + 1, j] += s10; temp[r + 1, j + 1] += s11

                    # tail
                    for j in range(j2, je):
                        s0 = 0.0; s1 = 0.0
                        for k in range(kw):
                            x = B[kb + k, j]
                            s0 += a0[k] * x
                            s1 += a1[k] * x
                        temp[r, j] += s0
                        temp[r + 1, j] += s1

                # tail
                for r in range(h2, h):
                    a = A[i0 + r, kb:ke]
                    for j in range(jb, je):
                        s = 0.0
                        for k in range(kw):
                            s += a[k] * B[kb + k, j]
                        temp[r, j] += s

        # scale up
        for r in range(h):
            for j in range(n):
                temp[r, j] *= alpha
                D[i0 + r, j] *= beta

        # D += temp @ C: D[i0 + r, j] += sum_k temp[r, k] * C[k, j]
        for kb in range(0, n, KC):
            ke = min(kb + KC, n)
            kw = ke - kb

            for jb in range(0, n, NC):
                je = min(jb + NC, n)
                j2 = jb + (je - jb) // 2 * 2

                for r in range(0, h2, 2):
                    t0 = temp[r, kb:ke]
                    t1 = temp[r + 1, kb:ke]

                    for j in range(jb, j2, 2):
                        s00 = 0.0; s01 = 0.0
                        s10 = 0.0; s11 = 0.0

                        for k in range(kw):
                            x0 = C[kb + k, j]
                            x1 = C[kb + k, j + 1]
                            y0 = t0[k]
                            s00 += y0 * x0; s01 += y0 * x1
                            y1 = t1[k]
                            s10 += y1 * x0; s11 += y1 * x1

                        D[i0 + r, j] += s00; D[i0 + r, j + 1] += s01
                        D[i0 + r + 1, j] += s10; D[i0 + r + 1, j + 1] += s11

                    # tail
                    for j in range(j2, je):
                        s0 = 0.0; s1 = 0.0
                        for k in range(kw):
                            x = C[kb + k, j]
                            s0 += t0[k] * x
                            s1 += t1[k] * x
                        D[i0 + r, j] += s0
                        D[i0 + r + 1, j] += s1

                # tail
                for r in range(h2, h):
                    t = temp[r, kb:ke]
                    for j in range(jb, je):
                        s = 0.0
                        for k in range(kw):
                            s += t[k] * C[kb + k, j]
                        D[i0 + r, j] += s


@njit(parallel=True, fastmath=True)
def _2mm_MK_4x4_11(alpha, beta, A, B, C, D):
    n = A.shape[0]
    MC = DOT_MC
    NC = DOT_NC
    KC = DOT_KC

    for task in prange((n + MC - 1) // MC):
        i0 = task * MC
        h = min(MC, n - i0)
        h4 = h - h % 4
        temp = np.zeros((h, n), dtype=A.dtype)

        # temp = A @ B: temp[r, j] = sum_k A[i0 + r, k] * B[k, j]
        for kb in range(0, n, KC):
            ke = min(kb + KC, n)
            kw = ke - kb

            for jb in range(0, n, NC):
                je = min(jb + NC, n)
                j4 = jb + (je - jb) // 4 * 4

                for r in range(0, h4, 4):
                    a0 = A[i0 + r, kb:ke]
                    a1 = A[i0 + r + 1, kb:ke]
                    a2 = A[i0 + r + 2, kb:ke]
                    a3 = A[i0 + r + 3, kb:ke]

                    for j in range(jb, j4, 4):
                        s00 = 0.0; s01 = 0.0; s02 = 0.0; s03 = 0.0
                        s10 = 0.0; s11 = 0.0; s12 = 0.0; s13 = 0.0
                        s20 = 0.0; s21 = 0.0; s22 = 0.0; s23 = 0.0
                        s30 = 0.0; s31 = 0.0; s32 = 0.0; s33 = 0.0

                        for k in range(kw):
                            x0 = B[kb + k, j]
                            x1 = B[kb + k, j + 1]
                            x2 = B[kb + k, j + 2]
                            x3 = B[kb + k, j + 3]
                            y0 = a0[k]
                            s00 += y0 * x0; s01 += y0 * x1; s02 += y0 * x2; s03 += y0 * x3
                            y1 = a1[k]
                            s10 += y1 * x0; s11 += y1 * x1; s12 += y1 * x2; s13 += y1 * x3
                            y2 = a2[k]
                            s20 += y2 * x0; s21 += y2 * x1; s22 += y2 * x2; s23 += y2 * x3
                            y3 = a3[k]
                            s30 += y3 * x0; s31 += y3 * x1; s32 += y3 * x2; s33 += y3 * x3

                        temp[r, j] += s00; temp[r, j + 1] += s01; temp[r, j + 2] += s02; temp[r, j + 3] += s03
                        temp[r + 1, j] += s10; temp[r + 1, j + 1] += s11; temp[r + 1, j + 2] += s12; temp[r + 1, j + 3] += s13
                        temp[r + 2, j] += s20; temp[r + 2, j + 1] += s21; temp[r + 2, j + 2] += s22; temp[r + 2, j + 3] += s23
                        temp[r + 3, j] += s30; temp[r + 3, j + 1] += s31; temp[r + 3, j + 2] += s32; temp[r + 3, j + 3] += s33

                    # tail
                    for j in range(j4, je):
                        s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
                        for k in range(kw):
                            x = B[kb + k, j]
                            s0 += a0[k] * x
                            s1 += a1[k] * x
                            s2 += a2[k] * x
                            s3 += a3[k] * x
                        temp[r, j] += s0
                        temp[r + 1, j] += s1
                        temp[r + 2, j] += s2
                        temp[r + 3, j] += s3

                # tail
                for r in range(h4, h):
                    a = A[i0 + r, kb:ke]
                    for j in range(jb, je):
                        s = 0.0
                        for k in range(kw):
                            s += a[k] * B[kb + k, j]
                        temp[r, j] += s

        # scale up
        for r in range(h):
            for j in range(n):
                temp[r, j] *= alpha
                D[i0 + r, j] *= beta

        # D += temp @ C: D[i0 + r, j] += sum_k temp[r, k] * C[k, j]
        for kb in range(0, n, KC):
            ke = min(kb + KC, n)
            kw = ke - kb

            for jb in range(0, n, NC):
                je = min(jb + NC, n)
                j4 = jb + (je - jb) // 4 * 4

                for r in range(0, h4, 4):
                    t0 = temp[r, kb:ke]
                    t1 = temp[r + 1, kb:ke]
                    t2 = temp[r + 2, kb:ke]
                    t3 = temp[r + 3, kb:ke]

                    for j in range(jb, j4, 4):
                        s00 = 0.0; s01 = 0.0; s02 = 0.0; s03 = 0.0
                        s10 = 0.0; s11 = 0.0; s12 = 0.0; s13 = 0.0
                        s20 = 0.0; s21 = 0.0; s22 = 0.0; s23 = 0.0
                        s30 = 0.0; s31 = 0.0; s32 = 0.0; s33 = 0.0

                        for k in range(kw):
                            x0 = C[kb + k, j]
                            x1 = C[kb + k, j + 1]
                            x2 = C[kb + k, j + 2]
                            x3 = C[kb + k, j + 3]
                            y0 = t0[k]
                            s00 += y0 * x0; s01 += y0 * x1; s02 += y0 * x2; s03 += y0 * x3
                            y1 = t1[k]
                            s10 += y1 * x0; s11 += y1 * x1; s12 += y1 * x2; s13 += y1 * x3
                            y2 = t2[k]
                            s20 += y2 * x0; s21 += y2 * x1; s22 += y2 * x2; s23 += y2 * x3
                            y3 = t3[k]
                            s30 += y3 * x0; s31 += y3 * x1; s32 += y3 * x2; s33 += y3 * x3

                        D[i0 + r, j] += s00; D[i0 + r, j + 1] += s01; D[i0 + r, j + 2] += s02; D[i0 + r, j + 3] += s03
                        D[i0 + r + 1, j] += s10; D[i0 + r + 1, j + 1] += s11; D[i0 + r + 1, j + 2] += s12; D[i0 + r + 1, j + 3] += s13
                        D[i0 + r + 2, j] += s20; D[i0 + r + 2, j + 1] += s21; D[i0 + r + 2, j + 2] += s22; D[i0 + r + 2, j + 3] += s23
                        D[i0 + r + 3, j] += s30; D[i0 + r + 3, j + 1] += s31; D[i0 + r + 3, j + 2] += s32; D[i0 + r + 3, j + 3] += s33

                    # tail
                    for j in range(j4, je):
                        s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
                        for k in range(kw):
                            x = C[kb + k, j]
                            s0 += t0[k] * x
                            s1 += t1[k] * x
                            s2 += t2[k] * x
                            s3 += t3[k] * x
                        D[i0 + r, j] += s0
                        D[i0 + r + 1, j] += s1
                        D[i0 + r + 2, j] += s2
                        D[i0 + r + 3, j] += s3

                # tail
                for r in range(h4, h):
                    t = temp[r, kb:ke]
                    for j in range(jb, je):
                        s = 0.0
                        for k in range(kw):
                            s += t[k] * C[kb + k, j]
                        D[i0 + r, j] += s




# ---------------------------------------------------------
# Baseline 12: transposed B, C + blocked register micro kernels 2x2 / 4x4 / 4x3
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def _2mm_transposed_MK_2x2_12(alpha, beta, A, Bt, Ct, D):
    n = A.shape[0]
    MC = DOT_MC
    NC = DOT_NC
    KC = DOT_KC

    for task in prange((n + MC - 1) // MC):
        i0 = task * MC
        h = min(MC, n - i0)
        h2 = h - h % 2
        temp = np.empty((h, n), dtype=A.dtype)  # fully written by the first k block

        # temp = alpha * A @ B: temp[r, j] = alpha * sum_k A[i0 + r, k] * Bt[j, k]
        for kb in range(0, n, KC):
            ke = min(kb + KC, n)
            kw = ke - kb
            first = kb == 0

            for jb in range(0, n, NC):
                je = min(jb + NC, n)
                j2 = jb + (je - jb) // 2 * 2

                for r in range(0, h2, 2):
                    a0 = A[i0 + r, kb:ke]
                    a1 = A[i0 + r + 1, kb:ke]

                    for j in range(jb, j2, 2):
                        b0 = Bt[j, kb:ke]
                        b1 = Bt[j + 1, kb:ke]
                        s00 = 0.0; s01 = 0.0
                        s10 = 0.0; s11 = 0.0

                        for k in range(kw):
                            x0 = b0[k]
                            x1 = b1[k]
                            y0 = a0[k]
                            s00 += y0 * x0; s01 += y0 * x1
                            y1 = a1[k]
                            s10 += y1 * x0; s11 += y1 * x1

                        if first:
                            temp[r, j] = alpha * s00
                            temp[r, j + 1] = alpha * s01
                            temp[r + 1, j] = alpha * s10
                            temp[r + 1, j + 1] = alpha * s11
                        else:
                            temp[r, j] += alpha * s00
                            temp[r, j + 1] += alpha * s01
                            temp[r + 1, j] += alpha * s10
                            temp[r + 1, j + 1] += alpha * s11

                    # tail
                    for j in range(j2, je):
                        b = Bt[j, kb:ke]
                        s0 = 0.0; s1 = 0.0
                        for k in range(kw):
                            x = b[k]
                            s0 += a0[k] * x
                            s1 += a1[k] * x
                        if first:
                            temp[r, j] = alpha * s0
                            temp[r + 1, j] = alpha * s1
                        else:
                            temp[r, j] += alpha * s0
                            temp[r + 1, j] += alpha * s1

                # tail
                for r in range(h2, h):
                    a = A[i0 + r, kb:ke]
                    for j in range(jb, je):
                        b = Bt[j, kb:ke]
                        s = 0.0
                        for k in range(kw):
                            s += a[k] * b[k]
                        if first:
                            temp[r, j] = alpha * s
                        else:
                            temp[r, j] += alpha * s

        # D = beta * D + temp @ C: D[i0 + r, j] = beta * D[i0 + r, j] + sum_k temp[r, k] * Ct[j, k]
        for kb in range(0, n, KC):
            ke = min(kb + KC, n)
            kw = ke - kb
            first = kb == 0

            for jb in range(0, n, NC):
                je = min(jb + NC, n)
                j2 = jb + (je - jb) // 2 * 2

                for r in range(0, h2, 2):
                    t0 = temp[r, kb:ke]
                    t1 = temp[r + 1, kb:ke]

                    for j in range(jb, j2, 2):
                        c0 = Ct[j, kb:ke]
                        c1 = Ct[j + 1, kb:ke]
                        s00 = 0.0; s01 = 0.0
                        s10 = 0.0; s11 = 0.0

                        for k in range(kw):
                            x0 = c0[k]
                            x1 = c1[k]
                            y0 = t0[k]
                            s00 += y0 * x0; s01 += y0 * x1
                            y1 = t1[k]
                            s10 += y1 * x0; s11 += y1 * x1

                        if first:
                            D[i0 + r, j] = beta * D[i0 + r, j] + s00
                            D[i0 + r, j + 1] = beta * D[i0 + r, j + 1] + s01
                            D[i0 + r + 1, j] = beta * D[i0 + r + 1, j] + s10
                            D[i0 + r + 1, j + 1] = beta * D[i0 + r + 1, j + 1] + s11
                        else:
                            D[i0 + r, j] += s00
                            D[i0 + r, j + 1] += s01
                            D[i0 + r + 1, j] += s10
                            D[i0 + r + 1, j + 1] += s11

                    # tail
                    for j in range(j2, je):
                        c = Ct[j, kb:ke]
                        s0 = 0.0; s1 = 0.0
                        for k in range(kw):
                            x = c[k]
                            s0 += t0[k] * x
                            s1 += t1[k] * x
                        if first:
                            D[i0 + r, j] = beta * D[i0 + r, j] + s0
                            D[i0 + r + 1, j] = beta * D[i0 + r + 1, j] + s1
                        else:
                            D[i0 + r, j] += s0
                            D[i0 + r + 1, j] += s1

                # tail
                for r in range(h2, h):
                    t = temp[r, kb:ke]
                    for j in range(jb, je):
                        c = Ct[j, kb:ke]
                        s = 0.0
                        for k in range(kw):
                            s += t[k] * c[k]
                        if first:
                            D[i0 + r, j] = beta * D[i0 + r, j] + s
                        else:
                            D[i0 + r, j] += s


@njit(parallel=True, fastmath=True)
def _2mm_transposed_MK_4x4_12(alpha, beta, A, Bt, Ct, D):
    n = A.shape[0]
    MC = DOT_MC
    NC = DOT_NC
    KC = DOT_KC

    for task in prange((n + MC - 1) // MC):
        i0 = task * MC
        h = min(MC, n - i0)
        h4 = h - h % 4
        temp = np.empty((h, n), dtype=A.dtype)  # fully written by the first k block

        # temp = alpha * A @ B: temp[r, j] = alpha * sum_k A[i0 + r, k] * Bt[j, k]
        for kb in range(0, n, KC):
            ke = min(kb + KC, n)
            kw = ke - kb
            first = kb == 0

            for jb in range(0, n, NC):
                je = min(jb + NC, n)
                j4 = jb + (je - jb) // 4 * 4

                for r in range(0, h4, 4):
                    a0 = A[i0 + r, kb:ke]
                    a1 = A[i0 + r + 1, kb:ke]
                    a2 = A[i0 + r + 2, kb:ke]
                    a3 = A[i0 + r + 3, kb:ke]

                    for j in range(jb, j4, 4):
                        b0 = Bt[j, kb:ke]
                        b1 = Bt[j + 1, kb:ke]
                        b2 = Bt[j + 2, kb:ke]
                        b3 = Bt[j + 3, kb:ke]
                        s00 = 0.0; s01 = 0.0; s02 = 0.0; s03 = 0.0
                        s10 = 0.0; s11 = 0.0; s12 = 0.0; s13 = 0.0
                        s20 = 0.0; s21 = 0.0; s22 = 0.0; s23 = 0.0
                        s30 = 0.0; s31 = 0.0; s32 = 0.0; s33 = 0.0

                        for k in range(kw):
                            x0 = b0[k]
                            x1 = b1[k]
                            x2 = b2[k]
                            x3 = b3[k]
                            y0 = a0[k]
                            s00 += y0 * x0; s01 += y0 * x1; s02 += y0 * x2; s03 += y0 * x3
                            y1 = a1[k]
                            s10 += y1 * x0; s11 += y1 * x1; s12 += y1 * x2; s13 += y1 * x3
                            y2 = a2[k]
                            s20 += y2 * x0; s21 += y2 * x1; s22 += y2 * x2; s23 += y2 * x3
                            y3 = a3[k]
                            s30 += y3 * x0; s31 += y3 * x1; s32 += y3 * x2; s33 += y3 * x3

                        if first:
                            temp[r, j] = alpha * s00
                            temp[r, j + 1] = alpha * s01
                            temp[r, j + 2] = alpha * s02
                            temp[r, j + 3] = alpha * s03
                            temp[r + 1, j] = alpha * s10
                            temp[r + 1, j + 1] = alpha * s11
                            temp[r + 1, j + 2] = alpha * s12
                            temp[r + 1, j + 3] = alpha * s13
                            temp[r + 2, j] = alpha * s20
                            temp[r + 2, j + 1] = alpha * s21
                            temp[r + 2, j + 2] = alpha * s22
                            temp[r + 2, j + 3] = alpha * s23
                            temp[r + 3, j] = alpha * s30
                            temp[r + 3, j + 1] = alpha * s31
                            temp[r + 3, j + 2] = alpha * s32
                            temp[r + 3, j + 3] = alpha * s33
                        else:
                            temp[r, j] += alpha * s00
                            temp[r, j + 1] += alpha * s01
                            temp[r, j + 2] += alpha * s02
                            temp[r, j + 3] += alpha * s03
                            temp[r + 1, j] += alpha * s10
                            temp[r + 1, j + 1] += alpha * s11
                            temp[r + 1, j + 2] += alpha * s12
                            temp[r + 1, j + 3] += alpha * s13
                            temp[r + 2, j] += alpha * s20
                            temp[r + 2, j + 1] += alpha * s21
                            temp[r + 2, j + 2] += alpha * s22
                            temp[r + 2, j + 3] += alpha * s23
                            temp[r + 3, j] += alpha * s30
                            temp[r + 3, j + 1] += alpha * s31
                            temp[r + 3, j + 2] += alpha * s32
                            temp[r + 3, j + 3] += alpha * s33

                    # tail
                    for j in range(j4, je):
                        b = Bt[j, kb:ke]
                        s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
                        for k in range(kw):
                            x = b[k]
                            s0 += a0[k] * x
                            s1 += a1[k] * x
                            s2 += a2[k] * x
                            s3 += a3[k] * x
                        if first:
                            temp[r, j] = alpha * s0
                            temp[r + 1, j] = alpha * s1
                            temp[r + 2, j] = alpha * s2
                            temp[r + 3, j] = alpha * s3
                        else:
                            temp[r, j] += alpha * s0
                            temp[r + 1, j] += alpha * s1
                            temp[r + 2, j] += alpha * s2
                            temp[r + 3, j] += alpha * s3

                # tail
                for r in range(h4, h):
                    a = A[i0 + r, kb:ke]
                    for j in range(jb, je):
                        b = Bt[j, kb:ke]
                        s = 0.0
                        for k in range(kw):
                            s += a[k] * b[k]
                        if first:
                            temp[r, j] = alpha * s
                        else:
                            temp[r, j] += alpha * s

        # D = beta * D + temp @ C: D[i0 + r, j] = beta * D[i0 + r, j] + sum_k temp[r, k] * Ct[j, k]
        for kb in range(0, n, KC):
            ke = min(kb + KC, n)
            kw = ke - kb
            first = kb == 0

            for jb in range(0, n, NC):
                je = min(jb + NC, n)
                j4 = jb + (je - jb) // 4 * 4

                for r in range(0, h4, 4):
                    t0 = temp[r, kb:ke]
                    t1 = temp[r + 1, kb:ke]
                    t2 = temp[r + 2, kb:ke]
                    t3 = temp[r + 3, kb:ke]

                    for j in range(jb, j4, 4):
                        c0 = Ct[j, kb:ke]
                        c1 = Ct[j + 1, kb:ke]
                        c2 = Ct[j + 2, kb:ke]
                        c3 = Ct[j + 3, kb:ke]
                        s00 = 0.0; s01 = 0.0; s02 = 0.0; s03 = 0.0
                        s10 = 0.0; s11 = 0.0; s12 = 0.0; s13 = 0.0
                        s20 = 0.0; s21 = 0.0; s22 = 0.0; s23 = 0.0
                        s30 = 0.0; s31 = 0.0; s32 = 0.0; s33 = 0.0

                        for k in range(kw):
                            x0 = c0[k]
                            x1 = c1[k]
                            x2 = c2[k]
                            x3 = c3[k]
                            y0 = t0[k]
                            s00 += y0 * x0; s01 += y0 * x1; s02 += y0 * x2; s03 += y0 * x3
                            y1 = t1[k]
                            s10 += y1 * x0; s11 += y1 * x1; s12 += y1 * x2; s13 += y1 * x3
                            y2 = t2[k]
                            s20 += y2 * x0; s21 += y2 * x1; s22 += y2 * x2; s23 += y2 * x3
                            y3 = t3[k]
                            s30 += y3 * x0; s31 += y3 * x1; s32 += y3 * x2; s33 += y3 * x3

                        if first:
                            D[i0 + r, j] = beta * D[i0 + r, j] + s00
                            D[i0 + r, j + 1] = beta * D[i0 + r, j + 1] + s01
                            D[i0 + r, j + 2] = beta * D[i0 + r, j + 2] + s02
                            D[i0 + r, j + 3] = beta * D[i0 + r, j + 3] + s03
                            D[i0 + r + 1, j] = beta * D[i0 + r + 1, j] + s10
                            D[i0 + r + 1, j + 1] = beta * D[i0 + r + 1, j + 1] + s11
                            D[i0 + r + 1, j + 2] = beta * D[i0 + r + 1, j + 2] + s12
                            D[i0 + r + 1, j + 3] = beta * D[i0 + r + 1, j + 3] + s13
                            D[i0 + r + 2, j] = beta * D[i0 + r + 2, j] + s20
                            D[i0 + r + 2, j + 1] = beta * D[i0 + r + 2, j + 1] + s21
                            D[i0 + r + 2, j + 2] = beta * D[i0 + r + 2, j + 2] + s22
                            D[i0 + r + 2, j + 3] = beta * D[i0 + r + 2, j + 3] + s23
                            D[i0 + r + 3, j] = beta * D[i0 + r + 3, j] + s30
                            D[i0 + r + 3, j + 1] = beta * D[i0 + r + 3, j + 1] + s31
                            D[i0 + r + 3, j + 2] = beta * D[i0 + r + 3, j + 2] + s32
                            D[i0 + r + 3, j + 3] = beta * D[i0 + r + 3, j + 3] + s33
                        else:
                            D[i0 + r, j] += s00
                            D[i0 + r, j + 1] += s01
                            D[i0 + r, j + 2] += s02
                            D[i0 + r, j + 3] += s03
                            D[i0 + r + 1, j] += s10
                            D[i0 + r + 1, j + 1] += s11
                            D[i0 + r + 1, j + 2] += s12
                            D[i0 + r + 1, j + 3] += s13
                            D[i0 + r + 2, j] += s20
                            D[i0 + r + 2, j + 1] += s21
                            D[i0 + r + 2, j + 2] += s22
                            D[i0 + r + 2, j + 3] += s23
                            D[i0 + r + 3, j] += s30
                            D[i0 + r + 3, j + 1] += s31
                            D[i0 + r + 3, j + 2] += s32
                            D[i0 + r + 3, j + 3] += s33

                    # tail
                    for j in range(j4, je):
                        c = Ct[j, kb:ke]
                        s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
                        for k in range(kw):
                            x = c[k]
                            s0 += t0[k] * x
                            s1 += t1[k] * x
                            s2 += t2[k] * x
                            s3 += t3[k] * x
                        if first:
                            D[i0 + r, j] = beta * D[i0 + r, j] + s0
                            D[i0 + r + 1, j] = beta * D[i0 + r + 1, j] + s1
                            D[i0 + r + 2, j] = beta * D[i0 + r + 2, j] + s2
                            D[i0 + r + 3, j] = beta * D[i0 + r + 3, j] + s3
                        else:
                            D[i0 + r, j] += s0
                            D[i0 + r + 1, j] += s1
                            D[i0 + r + 2, j] += s2
                            D[i0 + r + 3, j] += s3

                # tail
                for r in range(h4, h):
                    t = temp[r, kb:ke]
                    for j in range(jb, je):
                        c = Ct[j, kb:ke]
                        s = 0.0
                        for k in range(kw):
                            s += t[k] * c[k]
                        if first:
                            D[i0 + r, j] = beta * D[i0 + r, j] + s
                        else:
                            D[i0 + r, j] += s


# ---------------------------------------------------------
# Baseline 12 (4x3): 4 rows of A x 3 rows of Bt / Ct, 12 accumulators
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def _2mm_transposed_MK_4x3_12(alpha, beta, A, Bt, Ct, D):
    n = A.shape[0]
    MC = DOT_MC
    NC = DOT_NC
    KC = DOT_KC

    for task in prange((n + MC - 1) // MC):
        i0 = task * MC
        h = min(MC, n - i0)
        h4 = h - h % 4
        temp = np.empty((h, n), dtype=A.dtype)  # fully written by the first k block

        # temp = alpha * A @ B: temp[r, j] = alpha * sum_k A[i0 + r, k] * Bt[j, k]
        for kb in range(0, n, KC):
            ke = min(kb + KC, n)
            kw = ke - kb
            first = kb == 0

            for jb in range(0, n, NC):
                je = min(jb + NC, n)
                j3 = jb + (je - jb) // 3 * 3

                for r in range(0, h4, 4):
                    a0 = A[i0 + r, kb:ke]
                    a1 = A[i0 + r + 1, kb:ke]
                    a2 = A[i0 + r + 2, kb:ke]
                    a3 = A[i0 + r + 3, kb:ke]

                    for j in range(jb, j3, 3):
                        b0 = Bt[j, kb:ke]
                        b1 = Bt[j + 1, kb:ke]
                        b2 = Bt[j + 2, kb:ke]
                        s00 = 0.0; s01 = 0.0; s02 = 0.0
                        s10 = 0.0; s11 = 0.0; s12 = 0.0
                        s20 = 0.0; s21 = 0.0; s22 = 0.0
                        s30 = 0.0; s31 = 0.0; s32 = 0.0

                        for k in range(kw):
                            x0 = b0[k]
                            x1 = b1[k]
                            x2 = b2[k]
                            y0 = a0[k]
                            s00 += y0 * x0; s01 += y0 * x1; s02 += y0 * x2
                            y1 = a1[k]
                            s10 += y1 * x0; s11 += y1 * x1; s12 += y1 * x2
                            y2 = a2[k]
                            s20 += y2 * x0; s21 += y2 * x1; s22 += y2 * x2
                            y3 = a3[k]
                            s30 += y3 * x0; s31 += y3 * x1; s32 += y3 * x2

                        if first:
                            temp[r, j] = alpha * s00
                            temp[r, j + 1] = alpha * s01
                            temp[r, j + 2] = alpha * s02
                            temp[r + 1, j] = alpha * s10
                            temp[r + 1, j + 1] = alpha * s11
                            temp[r + 1, j + 2] = alpha * s12
                            temp[r + 2, j] = alpha * s20
                            temp[r + 2, j + 1] = alpha * s21
                            temp[r + 2, j + 2] = alpha * s22
                            temp[r + 3, j] = alpha * s30
                            temp[r + 3, j + 1] = alpha * s31
                            temp[r + 3, j + 2] = alpha * s32
                        else:
                            temp[r, j] += alpha * s00
                            temp[r, j + 1] += alpha * s01
                            temp[r, j + 2] += alpha * s02
                            temp[r + 1, j] += alpha * s10
                            temp[r + 1, j + 1] += alpha * s11
                            temp[r + 1, j + 2] += alpha * s12
                            temp[r + 2, j] += alpha * s20
                            temp[r + 2, j + 1] += alpha * s21
                            temp[r + 2, j + 2] += alpha * s22
                            temp[r + 3, j] += alpha * s30
                            temp[r + 3, j + 1] += alpha * s31
                            temp[r + 3, j + 2] += alpha * s32

                    # tail
                    for j in range(j3, je):
                        b = Bt[j, kb:ke]
                        s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
                        for k in range(kw):
                            x = b[k]
                            s0 += a0[k] * x
                            s1 += a1[k] * x
                            s2 += a2[k] * x
                            s3 += a3[k] * x
                        if first:
                            temp[r, j] = alpha * s0
                            temp[r + 1, j] = alpha * s1
                            temp[r + 2, j] = alpha * s2
                            temp[r + 3, j] = alpha * s3
                        else:
                            temp[r, j] += alpha * s0
                            temp[r + 1, j] += alpha * s1
                            temp[r + 2, j] += alpha * s2
                            temp[r + 3, j] += alpha * s3

                # tail
                for r in range(h4, h):
                    a = A[i0 + r, kb:ke]
                    for j in range(jb, je):
                        b = Bt[j, kb:ke]
                        s = 0.0
                        for k in range(kw):
                            s += a[k] * b[k]
                        if first:
                            temp[r, j] = alpha * s
                        else:
                            temp[r, j] += alpha * s

        # D = beta * D + temp @ C: D[i0 + r, j] = beta * D[i0 + r, j] + sum_k temp[r, k] * Ct[j, k]
        for kb in range(0, n, KC):
            ke = min(kb + KC, n)
            kw = ke - kb
            first = kb == 0

            for jb in range(0, n, NC):
                je = min(jb + NC, n)
                j3 = jb + (je - jb) // 3 * 3

                for r in range(0, h4, 4):
                    t0 = temp[r, kb:ke]
                    t1 = temp[r + 1, kb:ke]
                    t2 = temp[r + 2, kb:ke]
                    t3 = temp[r + 3, kb:ke]

                    for j in range(jb, j3, 3):
                        c0 = Ct[j, kb:ke]
                        c1 = Ct[j + 1, kb:ke]
                        c2 = Ct[j + 2, kb:ke]
                        s00 = 0.0; s01 = 0.0; s02 = 0.0
                        s10 = 0.0; s11 = 0.0; s12 = 0.0
                        s20 = 0.0; s21 = 0.0; s22 = 0.0
                        s30 = 0.0; s31 = 0.0; s32 = 0.0

                        for k in range(kw):
                            x0 = c0[k]
                            x1 = c1[k]
                            x2 = c2[k]
                            y0 = t0[k]
                            s00 += y0 * x0; s01 += y0 * x1; s02 += y0 * x2
                            y1 = t1[k]
                            s10 += y1 * x0; s11 += y1 * x1; s12 += y1 * x2
                            y2 = t2[k]
                            s20 += y2 * x0; s21 += y2 * x1; s22 += y2 * x2
                            y3 = t3[k]
                            s30 += y3 * x0; s31 += y3 * x1; s32 += y3 * x2

                        if first:
                            D[i0 + r, j] = beta * D[i0 + r, j] + s00
                            D[i0 + r, j + 1] = beta * D[i0 + r, j + 1] + s01
                            D[i0 + r, j + 2] = beta * D[i0 + r, j + 2] + s02
                            D[i0 + r + 1, j] = beta * D[i0 + r + 1, j] + s10
                            D[i0 + r + 1, j + 1] = beta * D[i0 + r + 1, j + 1] + s11
                            D[i0 + r + 1, j + 2] = beta * D[i0 + r + 1, j + 2] + s12
                            D[i0 + r + 2, j] = beta * D[i0 + r + 2, j] + s20
                            D[i0 + r + 2, j + 1] = beta * D[i0 + r + 2, j + 1] + s21
                            D[i0 + r + 2, j + 2] = beta * D[i0 + r + 2, j + 2] + s22
                            D[i0 + r + 3, j] = beta * D[i0 + r + 3, j] + s30
                            D[i0 + r + 3, j + 1] = beta * D[i0 + r + 3, j + 1] + s31
                            D[i0 + r + 3, j + 2] = beta * D[i0 + r + 3, j + 2] + s32
                        else:
                            D[i0 + r, j] += s00
                            D[i0 + r, j + 1] += s01
                            D[i0 + r, j + 2] += s02
                            D[i0 + r + 1, j] += s10
                            D[i0 + r + 1, j + 1] += s11
                            D[i0 + r + 1, j + 2] += s12
                            D[i0 + r + 2, j] += s20
                            D[i0 + r + 2, j + 1] += s21
                            D[i0 + r + 2, j + 2] += s22
                            D[i0 + r + 3, j] += s30
                            D[i0 + r + 3, j + 1] += s31
                            D[i0 + r + 3, j + 2] += s32

                    # tail
                    for j in range(j3, je):
                        c = Ct[j, kb:ke]
                        s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
                        for k in range(kw):
                            x = c[k]
                            s0 += t0[k] * x
                            s1 += t1[k] * x
                            s2 += t2[k] * x
                            s3 += t3[k] * x
                        if first:
                            D[i0 + r, j] = beta * D[i0 + r, j] + s0
                            D[i0 + r + 1, j] = beta * D[i0 + r + 1, j] + s1
                            D[i0 + r + 2, j] = beta * D[i0 + r + 2, j] + s2
                            D[i0 + r + 3, j] = beta * D[i0 + r + 3, j] + s3
                        else:
                            D[i0 + r, j] += s0
                            D[i0 + r + 1, j] += s1
                            D[i0 + r + 2, j] += s2
                            D[i0 + r + 3, j] += s3

                # tail
                for r in range(h4, h):
                    t = temp[r, kb:ke]
                    for j in range(jb, je):
                        c = Ct[j, kb:ke]
                        s = 0.0
                        for k in range(kw):
                            s += t[k] * c[k]
                        if first:
                            D[i0 + r, j] = beta * D[i0 + r, j] + s
                        else:
                            D[i0 + r, j] += s


# ---------------------------------------------------------
# Baseline 13: Reference NumPy dot and BLAS
# ---------------------------------------------------------
def _2mm_np_dot_13(alpha, beta, A, B, C, D):
    D[:] = alpha * np.dot(np.dot(A, B), C) + beta * D

def _2mm_at_operator_13(alpha, beta, A, B, C, D):
    D[:] = alpha * ((A @ B) @ C) + beta * D

def _2mm_np_matmul_13(alpha, beta, A, B, C, D):
    D[:] = alpha * np.matmul(np.matmul(A, B), C) + beta * D


# ---------------------------------------------------------
# Baseline 14: BLAS with block
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def _2mm_np_dot_block_14(alpha, beta, A, B, C, D):
    mr = BLAS_BLOCK_SIZE
    n = A.shape[0]
    for task in prange((n + mr - 1) // mr):
        i0 = task * mr
        i1 = min(i0 + mr, n)
        h = i1 - i0
        buf = np.empty((2, h, n), dtype=A.dtype)
        tmp = buf[0]
        out = buf[1]

        for i in prange(i0, i1):
            for j in prange(n):
                A[i, j] *= alpha

        np.dot(A[i0:i1], B, tmp)
        np.dot(tmp, C, out)

        for i in prange(i0, i1):
            for j in prange(n):
                D[i, j] = beta * D[i, j] + out[i - i0, j]


@njit(parallel=True, fastmath=True)
def _2mm_np_matmul_block_14(alpha, beta, A, B, C, D):
    mr = BLAS_BLOCK_SIZE
    n = A.shape[0]
    for task in prange((n + mr - 1) // mr):
        i0 = task * mr
        i1 = min(i0 + mr, n)

        for i in prange(i0, i1):
            for j in prange(n):
                A[i, j] *= alpha

        temp = A[i0:i1] @ B
        out = temp @ C

        for i in prange(i0, i1):
            for j in prange(n):
                D[i, j] = beta * D[i, j] + out[i - i0, j]


# ---------------------------------------------------------
# Baseline 15: NumPy dot on transposed B, C

# ---------------------------------------------------------
def _2mm_transposed_np_dot_15(alpha, beta, A, Bt, Ct, D):
    D[:] = alpha * np.dot(np.dot(A, Bt.T), Ct.T) + beta * D


# ---------------------------------------------------------
# Baseline 16: blocked NumPy dot on transposed B, C
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def _2mm_transposed_np_dot_block_16(alpha, beta, A, Bt, Ct, D):
    mr = BLAS_BLOCK_SIZE
    n = A.shape[0]
    B = Bt.T
    C = Ct.T
    for task in prange((n + mr - 1) // mr):
        i0 = task * mr
        i1 = min(i0 + mr, n)
        h = i1 - i0
        buf = np.empty((2, h, n), dtype=A.dtype)
        tmp = buf[0]
        out = buf[1]

        for i in prange(i0, i1):
            for j in prange(n):
                A[i, j] *= alpha

        np.dot(A[i0:i1], B, tmp)
        np.dot(tmp, C, out)

        for i in prange(i0, i1):
            for j in prange(n):
                D[i, j] = beta * D[i, j] + out[i - i0, j]


# ---------------------------------------------------------
# Execution & Benchmarking Routine
# ---------------------------------------------------------
def run_benchmark(matrix_size=512):
    global N
    N = matrix_size

    np.random.seed(42)
    alpha = np.float64(np.random.uniform(-1.0, 1.0))
    beta = np.float64(np.random.uniform(-1.0, 1.0))
    A = np.random.randn(N, N).astype(np.float64)
    B = np.random.randn(N, N).astype(np.float64)
    C = np.random.randn(N, N).astype(np.float64)
    D = np.random.randn(N, N).astype(np.float64)

    A_org = A.copy()
    D_org = D.copy()

    # B, C stored transposed for the baselines that read Bt, Ct
    Bt = B.T.copy()
    Ct = C.T.copy()
    transposed_input = (
        _2mm_blocked_register_fusion_4x3_10,
        _2mm_transposed_MK_2x2_12,
        _2mm_transposed_MK_4x4_12,
        _2mm_transposed_MK_4x3_12,
        _2mm_transposed_np_dot_15,
        _2mm_transposed_np_dot_block_16,
    )
    bt_c_input = (_2mm_register_fusion_4x3_9,)  # Bt and the original C

    # Compute ground truth reference solution for correctness verification
    D_expected = alpha * np.dot(np.dot(A, B), C) + beta * D
    total_flops = 4.0 * (N ** 3) + 2.0 * (N ** 2) # 4N^3 + 2N^2

    def measure(fn, warmup=True, reps=9):
        if fn in transposed_input:
            Bx, Cx = Bt, Ct
        elif fn in bt_c_input:
            Bx, Cx = Bt, C
        else:
            Bx, Cx = B, C

        if warmup:
            A[:] = A_org
            D[:] = D_org
            fn(alpha, beta, A, Bx, Cx, D)

        # Correctness check against reference matrix D_expected.
        # A is restored as well: some kernels scale it in place.
        A[:] = A_org
        D[:] = D_org
        fn(alpha, beta, A, Bx, Cx, D)
        is_correct = np.allclose(D, D_expected, rtol=1e-5, atol=1e-5)

        # Each rep is timed on its own; resetting A and D stays outside the timer.
        # The median of the reps is reported (robust to a single disturbed run).
        times = []
        for _ in range(reps):
            A[:] = A_org
            D[:] = D_org
            start = time.perf_counter()
            fn(alpha, beta, A, Bx, Cx, D)
            times.append(time.perf_counter() - start)
        elapsed = float(np.median(times))
        gflops = (total_flops / elapsed) / 1e9

        return gflops, elapsed, is_correct

    results = []

    # 0. Pure Python, run at the full N so its GFLOP/s and speedups share total_flops.
    # Runtime grows as N^3 (roughly 2 minutes at N=512).
    A[:] = A_org
    D[:] = D_org

    t0 = time.perf_counter()
    _2mm_python_0(alpha, beta, A, B, C, D)
    py_elapsed = time.perf_counter() - t0
    py_gflops = (total_flops / py_elapsed) / 1e9
    py_correct = np.allclose(D, D_expected, rtol=1e-5, atol=1e-5)

    results.append(("0_Python_Naive", py_gflops, py_elapsed, py_correct))

    # Baseline functions list
    functions = [
        ("1_Numba_Naive", _2mm_numba_1),
        ("2_ijk_ijk", _2mm_ijk_ijk_2),
        ("2_ijk_ikj", _2mm_ijk_ikj_2),
        ("2_ijk_jik", _2mm_ijk_jik_2),
        # ("2_ijk_jki", _2mm_ijk_jki_2),
        # ("2_ijk_kij", _2mm_ijk_kij_2),
        # ("2_ijk_kji", _2mm_ijk_kji_2),
        # ("2_ikj_ijk", _2mm_ikj_ijk_2),
        ("2_ikj_ikj", _2mm_ikj_ikj_2),
        # ("2_ikj_jik", _2mm_ikj_jik_2),
        # ("2_ikj_jki", _2mm_ikj_jki_2),
        ("2_ikj_kij", _2mm_ikj_kij_2),
        # ("2_ikj_kji", _2mm_ikj_kji_2),
        # ("2_jik_ijk", _2mm_jik_ijk_2),
        # ("2_jik_ikj", _2mm_jik_ikj_2),
        # ("2_jik_jik", _2mm_jik_jik_2),
        # ("2_jik_jki", _2mm_jik_jki_2),
        # ("2_jik_kij", _2mm_jik_kij_2),
        # ("2_jik_kji", _2mm_jik_kji_2),
        # ("2_jki_ijk", _2mm_jki_ijk_2),
        # ("2_jki_ikj", _2mm_jki_ikj_2),
        # ("2_jki_jik", _2mm_jki_jik_2),
        # ("2_jki_jki", _2mm_jki_jki_2),
        # ("2_jki_kij", _2mm_jki_kij_2),
        # ("2_jki_kji", _2mm_jki_kji_2),
        # ("2_kij_ijk", _2mm_kij_ijk_2),
        # ("2_kij_ikj", _2mm_kij_ikj_2),
        # ("2_kij_jik", _2mm_kij_jik_2),
        # ("2_kij_jki", _2mm_kij_jki_2),
        # ("2_kij_kij", _2mm_kij_kij_2),
        # ("2_kij_kji", _2mm_kij_kji_2),
        # ("2_kji_ijk", _2mm_kji_ijk_2),
        # ("2_kji_ikj", _2mm_kji_ikj_2),
        # ("2_kji_jik", _2mm_kji_jik_2),
        # ("2_kji_jki", _2mm_kji_jki_2),
        # ("2_kji_kij", _2mm_kji_kij_2),
        # ("2_kji_kji", _2mm_kji_kji_2),
        ("3_Fusion_ikj", _2mm_fusion_ikj_3),
        ("4_Opt_Flags_Fusion_ikj", _2mm_opt_flags_fusion_ikj_4),
        ("5_Parallel_i", _2mm_parallel_i_5),
        ("5_Parallel_Fusion_ikj", _2mm_parallel_fusion_ikj_5),
        ("6_Blocked_Parallel_i",_2mm_blocked_parallel_6),
        ("6_Blocked_Parallel_Fusion_ikj", _2mm_parallel_fusion_blocked_6),
        ("7_Loop_Unrolling", _2mm_loop_unrolling_7),
        ("8_Two_Level_Block", _2mm_two_level_block_8),
        ("9_Register_Fusion_4x3", _2mm_register_fusion_4x3_9),
        ("10_Blocked_Register_Fusion_4x3", _2mm_blocked_register_fusion_4x3_10),
        ("11_MK_2x2", _2mm_MK_2x2_11),
        ("11_MK_4x4", _2mm_MK_4x4_11),
        ("12_Transposed_MK_2x2", _2mm_transposed_MK_2x2_12),
        ("12_Transposed_MK_4x4", _2mm_transposed_MK_4x4_12),
        ("12_Transposed_MK_4x3", _2mm_transposed_MK_4x3_12),
        ("13_Np_Dot", _2mm_np_dot_13),
        #("13_At_Operator", _2mm_at_operator_13),
        #("13_Np_Matmul", _2mm_np_matmul_13),
        ("14_Np_Dot_Block", _2mm_np_dot_block_14),
        #("14_Np_Matmul_Block", _2mm_np_matmul_block_14),
        ("15_Transposed_Np_Dot", _2mm_transposed_np_dot_15),
        ("16_Transposed_Np_Dot_Block", _2mm_transposed_np_dot_block_16),
    ]

    for name, fn in functions:
        gflops, elapsed, is_correct = measure(fn)
        results.append((name, gflops, elapsed, is_correct))

    return results

# ---------------------------------------------------------
# Formatting and Output Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    # Get user input for matrix dimension N
    if len(sys.argv) > 1:
        try:
            N_input = int(sys.argv[1])
        except ValueError:
            N_input = 512
    else:
        N_input = 512
    # Optional second argument: output image path
    img_path = sys.argv[2] if len(sys.argv) > 2 else f"2mm_benchmark_N{N_input}.png"

    print(f"\nRunning Matrix Multiplication Benchmarks for Matrix Size {N_input}x{N_input}...\n")
    benchmark_data = run_benchmark(N_input)

    py_elapsed = benchmark_data[0][2]  # Reference execution time for pure Python naive

    # Table Header Formatting
    header = f"| {'Baseline Implementation':<33} | {'GFLOP/s':<10} | {'Abs Speedup':<12} | {'Rel Speedup':<12} | {'Correct':<8} |"
    divider = "-" * len(header)

    print(divider)
    print(header)
    print(divider)

    prev_elapsed = None

    for name, gflops, elapsed, is_correct in benchmark_data:
        abs_speedup = py_elapsed / elapsed
        rel_speedup = (prev_elapsed / elapsed) if prev_elapsed is not None else 1.0
        status = "PASS" if is_correct else "FAIL"

        print(f"| {name:<33} | {gflops:10.3f} | {abs_speedup:12.2f}x | {rel_speedup:12.2f}x | {status:<8} |")
        prev_elapsed = elapsed

    print(divider)

    # Plotting Output
    names = [row[0] for row in benchmark_data]
    gflops_vals = [row[1] for row in benchmark_data]

    plt.figure(figsize=(16, 6))
    bars = plt.bar(names, gflops_vals, color="skyblue", edgecolor="navy")

    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + (0.02 * max(gflops_vals)),
            f"{yval:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.ylabel("GFLOP/s (Higher is better)")
    plt.title(f"Numba 2MM Benchmark Performance (N={N_input})")
    plt.xticks(rotation=45, ha="right")
    plt.yscale("log")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    # save the plot as a PNG file (plt.show() does nothing on a headless SLURM node)
    plt.savefig(img_path, dpi=300)
    print(f"Plot saved to {img_path}")