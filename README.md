# 2MM Optimization

2MM (from PolyBench) is two matrix multiplications, with two scaling:

```
D = alpha * A @ B @ C + beta * D
```

A, B, C, D are n x n FP64 matrices. The baselines evaluate it in this order:

1. **Scale:** `A *= alpha` and `D *= beta`.
2. **First matmul:** `temp = A @ B`.
3. **Second matmul:** `D += temp @ C`.

### Flop count

```python
# 1. scaling                                  -> 2n^2
for i in range(n):
    for j in range(n):
        A[i, j] *= alpha
        D[i, j] *= beta

# 2. temp = A @ B                             -> 2n^3
for i in range(n):
    for j in range(n):
        for k in range(n):
            temp[i, j] += A[i, k] * B[k, j]

# 3. D += temp @ C                            -> 2n^3
for i in range(n):
    for j in range(n):
        for k in range(n):
            D[i, j] += temp[i, k] * C[k, j]
```

Flop and complexity analysis:

1. Scaling: 2n^2, O(n^2)
2. First product: 2n^3, O(n^3)
3. Second product: 2n^3, O(n^3)

**Total = 4n^3 + 2n^2,  O(n^3)**

So, we calculate GFLOP/s in the following equation:  
`(4n^3 + 2n^2) / run_time / 1e9`

## Setup

All benchmarks run on the ECE server. Each job gets one CPU with one physical core. 

| Hardware and parameters | Details                                                                                                 |
| ----------------------- | ------------------------------------------------------------------------------------------------------- |
| CPU                     | Intel Core Ultra 7 265 (8 P-cores + 12 E-cores); jobs run on a P-core                                   |
| SIMD                    | AVX2 + FMA, 16 `ymm` registers. Each register can have 4 FP64 (double) values. Can run 2 FMA per cycle. |
| Frequency               | 5.3 GHz                                                                                                 |
| Caches (per P-core)     | L1D 48 KB, L2 3 MB; L3 30 MB shared                                                                     |
| Peak performance        | 5.3 GHz x 2 FMA x 4 doubles x 2 flops/FMA = **84.8 GFLOP/s**                                            |

Hyperparameters used in this benchark are picked from the best performance during the sweep:

| Name | Value | What does it do? | Used in which benchmark? |
|---|---|---|---|
| `BLOCK_SIZE` | 16 | Tile size for i and k | 6 |
| `L2_BLOCK_I`, `L2_BLOCK_K` | 32, 128 | Outer (L2) block: rows of A per task; k-block depth (rows of B / C kept in L2). Inner register block is fixed at 4 x 4 in the code | 8 |
| `RF_MC`, `RF_NC` | 64, 48 | Rows of A per task; columns of temp (rows of Bt / C) per block. Inner register tile is fixed at 4 x 3 in the code | 9 |
| `SF_MC`, `SF_KT`, `SF_KC` | 256, 384, 512 | Outer block: rows of A per task; width of the temp strip kept in L1; k-block depth. Inner register tile is fixed at 4 x 3 in the code | 10 |
| `DOT_MC`, `DOT_NC`, `DOT_KC` | 128, 192, 512 | Rows of A, columns of B / C, and k depth per cache block | 11, 12 |
| `BLAS_BLOCK_SIZE` | 512 | Rows of A per BLAS call | 14, 16 |

## Baseline Overview

1. Pure Python
2. Numba JIT (`@njit`)
3. Loop interchange
4. Loop fusion
5. Compiler flags (`fastmath`)
6. Parallel loops (`prange`)
7. Loop blocking (tiling)
8. Loop unrolling
9. Two-level blocking on i and k (L2 block + register block)
10. Register fusion
11. Blocked register fusion
12. Micro kernels
13. Micro kernels with transposed B and C
14. BLAS
15. BLAS with block
16. BLAS with transposed B and C
17. BLAS with block, transposed B and C

---

## Baselines 0, 1: Naive ijk

Baseline 0 is the navie implementation, as shown below.  
Baseline 1 enable the numba (@njit).

```python
@njit                                    # Baseline 1 only
def _2MM(alpha, beta, A, B, C, D):
    for i in range(n):                   # scale
        for j in range(n):
            A[i, j] *= alpha; D[i, j] *= beta
    for i in range(n):                   # 1st matmul: temp = A @ B
        for j in range(n):
            for k in range(n):
                temp[i, j] += A[i, k] * B[k, j]
    for i in range(n):                   # 2nd matmul: D += temp @ C
        for j in range(n):
            for k in range(n):
                D[i, j] += temp[i, k] * C[k, j]
```

## Baseline 2: Loop Interchange

We have 3 loop iterators (i, j, k) for each matmul and 2 matmuls. There are 6 combinations for each matmul. Total of 6x6=36 combinations. We test all 36 combinations and find that i, k, j performs best. No loop interchange for the scale up.

```python
for i in range(n):                       # scale
    for j in range(n):
        A[i, j] *= alpha; D[i, j] *= beta
for i in range(n):                       # 1st matmul, order ikj
    for k in range(n):
        for j in range(n):               
            temp[i, j] += A[i, k] * B[k, j]
for i in range(n):                       # 2nd matmul, order ikj
    for k in range(n):
        for j in range(n):
            D[i, j] += temp[i, k] * C[k, j]
```

## Baselines 3, 4: Loop Fusion (ikj)

We can fuse the loop i for the second matmul into the first matmul to reduce loop overhead. Instead of finishing the full matrix (temp), we can finish the row of temp and then start the second matmul.  
Baseline 4 is the same code with `fastmath=True`, which lets the compiler reorder floating-point operations and use FMA / SIMD.

```python
@njit(fastmath=True)                     
def _2MM_fused(alpha, beta, A, B, C, D):
    for i in range(n):                   # one i loop for both matmuls
        D_i = D[i]
        temp_row[:] = 0
        for k in range(n):               # 1st matmul: temp_row = A[i] @ B
            A[i, k] *= alpha; D_i[k] *= beta     # scale row i
            a = A[i, k]; B_k = B[k]
            for j in range(n):
                temp_row[j] += a * B_k[j]
        for k in range(n):               # 2nd matmul: D[i] += temp_row @ C
            t = temp_row[k]; C_k = C[k]
            for j in range(n):
                D_i[j] += t * C_k[j]
```

## Baseline 5: Parallel Loops

`prange` over rows i: each thread owns its rows of temp and D, so there are no races. Based on the loop fusion version.

```python
for i in prange(n):                      # prange
    D_i = D[i]; temp_i = temp[i]
    for k in range(n):                   # 1st matmul
        A[i, k] *= alpha; D_i[k] *= beta
        a = A[i, k]; B_k = B[k]
        for j in range(n):
            temp_i[j] += a * B_k[j]
    for k in range(n):                   # 2nd matmul
        t = temp_i[k]; C_k = C[k]
        for j in range(n):
            D_i[j] += t * C_k[j]
```

## Baseline 6: Blocking

Cut i and k into square blocks with `BLOCK_SIZE` = 16 in A. 16 is determined from the sweep. 

The 16 x n block of B rows stays in L1 cache while all 16 rows of the i block use it, so B is read from memory n / 16 times instead of n times.

![Baseline 6 animation](doc/visual/gifs/2mm_baseline_6.gif)

```python
for ib in prange(0, n, BLOCK_SIZE):            
    ...                                        # scale rows ib .. ib + 16 of A and D
    for kb in range(0, n, BLOCK_SIZE):         
        for i in range(ib, ib + BLOCK_SIZE):   # 1st matmul: temp = A @ B
            temp_i = temp[i]
            for k in range(kb, kb + BLOCK_SIZE):
                a = A[i, k]; B_k = B[k]        
                for j in range(n):
                    temp_i[j] += a * B_k[j]
        # 2nd matmul: same loops on temp and C -> D
        ...
```

## Baseline 7: Loop Unrolling

Fused ikj with k unrolled by 4 for both matmul. We pick the 4 contigus element in A's row in the k loop, and pick 4 elements in the across the entire B's column in the j loop.

![Baseline 7 animation](doc/visual/gifs/2mm_baseline_7.gif)

```python
for i in prange(n):
    temp_row[:] = 0
    for k in range(0, n, 4):                   # 1st matmul, k unrolled by 4
        ...                                    # scale A[i, k:k+4] and D[i, k:k+4]
        a0 = A[i, k]; ...; a3 = A[i, k + 3]    # 4 contiguous values of row i of A
        B0 = B[k]; ...; B3 = B[k + 3]          # 4 rows of B
        for j in range(n):
            temp_row[j] += a0 * B0[j]
            temp_row[j] += a1 * B1[j]
            temp_row[j] += a2 * B2[j]
            temp_row[j] += a3 * B3[j]
    # 2nd matmul: same, k unrolled by 4 on temp_row and C -> D[i]
```

## Baseline 8: Two-Level Blocking

Baseline 8 apply two level of blocks in i and k loop.

- **Outer block:** `L2_BLOCK_I` = 32 for i and `L2_BLOCK_K` = 128 for k.
- **Inner block:** 4 for i and 4 for k.

![Baseline 8 animation](doc/visual/gifs/2mm_baseline_8.gif)

```python
for i0 in prange(0, n, L2_BLOCK_I):                      # outer
    for kb in range(0, n, L2_BLOCK_K):                   # outer
        for r in range(i0, i0 + L2_BLOCK_I, 4):          # inner: 4 rows, 1st matmul: temp = A @ B
            T0 = temp[r]; ...; T3 = temp[r + 3]
            for k in range(kb, kb + L2_BLOCK_K, 4):      # inner: 4 values of k
                a0_0 = A[r, k]; ...; a3_3 = A[r + 3, k + 3]   # 16 coefficients
                B0 = B[k]; ...; B3 = B[k + 3]
                for j in range(n):                       
                    T0[j] += a0_0 * B0[j] + a0_1 * B1[j] + a0_2 * B2[j] + a0_3 * B3[j]
                    ...                                  # T1 .. T3
    # 2nd matmul: same loops on temp and C -> D
```

## Baseline 9: Register Fusion

Baselines 0–8 finish a whole matrix, row or block of temp before the second matmul reads it.

Baseline 9 passes temp to the second matmul one 4x3 tile at a time. It computes a 4x3=12 values, then uses it right away to update 4 full rows of D: `D[4 rows, :] += tile @ C[3 rows, :]`. `temp` is never written to memory, we reduce the write overhead of temp. We transpose the B to have regular access.

![Baseline 9 animation](doc/visual/gifs/2mm_baseline_9.gif)

```python
for jb in range(0, n, RF_NC):                    # outer: 48 columns of temp
    for i in range(0, RF_MC, 4):                 # inner: 4 rows of A
        a0 = A[i]; ...; a3 = A[i + 3]
        D0 = D[i]; ...; D3 = D[i + 3]
        for j in range(jb, jb + RF_NC, 3):       # inner: 4x3 tile of temp
            b0 = Bt[j]; b1 = Bt[j + 1]; b2 = Bt[j + 2]
            C0 = C[j];  C1 = C[j + 1];  C2 = C[j + 2]
            s00 = 0.0; ...                       # 12 accumulators
            for k in range(n):                   # 1st matmul: tile of temp
                s00 += a0[k] * b0[k]; ...
            for jj in range(n):                  # 2nd matmul: tile -> 4 rows of D
                D0[jj] += s00 * C0[jj] + s01 * C1[jj] + s02 * C2[jj]
                ...                              # D1 .. D3
```

## Baseline 10: Blocked Register Fusion

Baseline 10 is Baseline 9 with two levels of blocking on temp. After the outer block in temp is complete, it is used immediately for the second matamul. 

- **Outter:** a 4 x `SF_KT` = 384, form a 4x384 block.
- **Inner:** a 4x3 tile of temp, 12 accumulators.

![Baseline 10 animation](doc/visual/gifs/2mm_baseline_10.gif)

```python
for jb in range(0, n, SF_KT):                    # outer: strip of 384 temp columns
    for r in range(0, SF_MC, 4):                 # 4 rows of A
        a0 = A[r]; ...; a3 = A[r + 3]
        for t in range(0, SF_KT, 3):             # 1st matmul, inner: 4x3 tile of temp
            b0 = Bt[jb + t]; b1 = Bt[jb + t + 1]; b2 = Bt[jb + t + 2]
            s00 = 0.0; ...                       # 12 accumulators
            for k in range(n):
                s00 += a0[k] * b0[k]; ...
            S[0, t] = s00; ...                   # fill the strip S (4 x 384)
        S0 = S[0]; ...; S3 = S[3]
        for jj in range(0, n, 3):                # S is full -> 2nd matmul, inner: 4x3 tile of D
            c0 = Ct[jj]; c1 = Ct[jj + 1]; c2 = Ct[jj + 2]
            s00 = 0.0; ...                       # 12 accumulators
            for t in range(SF_KT):
                s00 += S0[t] * c0[jb + t]; ...
            D[r, jj] += s00; ...
```

## Baseline 11: Blocked Micro Kernel

Baseline 11 computes each matmul with a register micro kernel (MK): a 2x2 or 4x4 tile of the  
output. Kept it i j k order. Micro kernel only write back once after all the element in the kernel is computed. In this way, it reduce the multiple write (or update) in the final result. 

The blocking is `DOT_MC` x `DOT_NC` x `DOT_KC` = 128 x 192 x 512

![Baseline 11 animation](doc/visual/gifs/2mm_baseline_11.gif)

```python
for i0 in prange(0, n, DOT_MC):                  # outer: 128 rows of A per task
    for kb in range(0, n, DOT_KC):               # outer: k block of 512
        for jb in range(0, n, DOT_NC):           # outer: 192 columns of temp
            for r in range(i0, i0 + DOT_MC, 2):  # inner: 2 rows of A
                a0 = A[r]; a1 = A[r + 1]
                for j in range(jb, jb + DOT_NC, 2):      # inner: 2x2 tile of temp
                    s00 = 0.0; s01 = 0.0; s10 = 0.0; s11 = 0.0
                    for k in range(kb, kb + DOT_KC):     # 1st matmul
                        x0 = B[k, j]; x1 = B[k, j + 1]   # column walk, stride n
                        s00 += a0[k] * x0; s01 += a0[k] * x1
                        s10 += a1[k] * x0; s11 += a1[k] * x1
                    temp[r, j] += s00; ...
    # 2nd matmul: same loops on temp and C -> D
```

## Baseline 12: Blocked Micro Kernel on Transposed B, C

Baseline 12 is Baseline 11 with B and C stored transposed (`Bt` = B^T, `Ct` = C^T, made outside  
the timed call). The k loop now reads rows of A and of `Bt` / `Ct` contiguously, so the loads are  
unit-stride and vectorize. Besides 2x2 and 4x4, it adds a 4x3 tile (12 accumulators); the  
pseudo code below is the 4x3 version.

![Baseline 12 animation](doc/visual/gifs/2mm_baseline_12.gif)

```python
for i0 in prange(0, n, DOT_MC):                  # outer: 128 rows of A per task
    for kb in range(0, n, DOT_KC):               # outer: k block of 512
        for jb in range(0, n, DOT_NC):           # outer: 192 columns of temp
            for r in range(i0, i0 + DOT_MC, 4):  # inner: 4 rows of A
                a0 = A[r]; ...; a3 = A[r + 3]
                for j in range(jb, jb + DOT_NC, 3):      # inner: 4x3 tile of temp
                    b0 = Bt[j]; b1 = Bt[j + 1]; b2 = Bt[j + 2]   # rows of Bt, contiguous
                    s00 = 0.0; ...                       # 12 accumulators
                    for k in range(kb, kb + DOT_KC):     # 1st matmul
                        s00 += a0[k] * b0[k]; s01 += a0[k] * b1[k]; ...
                    temp[r, j] += s00; ...
    # 2nd matmul: same loops on temp and Ct -> D
```

Why the 4x3 micro kernel reaches the best performance, even better than the BLAS (`np.dot`) operation. Potentional reason may be it maximizes the use of all 16 registers in AVX2.

The 4x3 kernel loads 4 consecutive values of one row of A into one register, and three rows of Bᵀ into three registers. For each row of A, it does an element-wise multiply of the A register with each of the three Bᵀ registers, and adds the products into three accumulator registers. After all four rows of A are done, 12 registers hold the accumulated results of the 4x3 output tile. So, 4x3 kernel use 1+3+12, exactly all 16 registers.

![4x3 register animation](doc/visual/gifs/2mm_reg_4x3.gif)

## Baselines 13–16: Library References

- **13:** BLAS (`np.dot`) on the original B and C.
- **14:** the same, blocked over rows of A (512 rows per task).
- **15, 16:** the same as 13 and 14, but given the transposed inputs `Bt` and `Ct`, to make sure the sequential reading.

```python
out = alpha * np.dot(np.dot(A, B), C) + beta * D             # 13_Np_Dot
np.dot(A[i0:i1], B, tmp); np.dot(tmp, C, out)                # 14_Np_Dot_Block, per 512-row block
out = alpha * np.dot(np.dot(A, Bt.T), Ct.T) + beta * D       # 15_Transposed_Np_Dot
np.dot(A[i0:i1], Bt.T, tmp); np.dot(tmp, Ct.T, out)          # 16_Transposed_Np_Dot_Block
```

---

## Results (GFLOP/s, single core)

All numbers were measured on the ECE server with the setup above, one full `sbatch run_bench.sh` run per size (N = 512: job 31179, N = 1024: job 31652). Every baseline passes the correctness check against `np.dot`. Two sizes are measured: N = 512 and N = 1024.

| Baseline                       | N = 512 | N = 1024 |
| ------------------------------ | ------: | -------: |
| 0_Python_Naive                 | 0.013   | 0.013    |
| 1_Numba_Naive                  | 2.6     | 0.73     |
| 2_ijk_ijk                      | 2.6     | 0.73     |
| 2_ijk_ikj                      | 4.7     | 1.4      |
| 2_ijk_jik                      | 2.5     | 0.71     |
| 2_ikj_ikj                      | 23.2    | 12.4     |
| 2_ikj_kij                      | 23.8    | 11.6     |
| 3_Fusion_ikj                   | 15.7    | 12.5     |
| 4_Opt_Flags_Fusion_ikj         | 15.8    | 12.4     |
| 5_Parallel_i                   | 23.2    | 12.5     |
| 5_Parallel_Fusion_ikj          | 15.7    | 12.5     |
| 6_Blocked_Parallel_i           | 26.5    | 24.9     |
| 6_Blocked_Parallel_Fusion_ikj  | 26.5    | 24.7     |
| 7_Loop_Unrolling               | 16.2    | 12.3     |
| 8_Two_Level_Block              | 55.7    | 55.7     |
| 9_Register_Fusion_4x3          | 54.4    | 48.9     |
| 10_Blocked_Register_Fusion_4x3 | 58.3    | 47.5     |
| 11_MK_2x2                      | 7.9     | 3.6      |
| 11_MK_4x4                      | 16.2    | 12.1     |
| 12_Transposed_MK_2x2           | 43.3    | 42.3     |
| 12_Transposed_MK_4x4           | 37.2    | 36.7     |
| 12_Transposed_MK_4x3           | 73.5    | 70.8     |
| 13_Np_Dot                      | 58.0    | 67.9     |
| 14_Np_Dot_Block                | 70.4    | 71.3     |
| 15_Transposed_Np_Dot           | 67.7    | 67.6     |
| 16_Transposed_Np_Dot_Block     | 70.3    | 71.0     |

The two plots show the same runs as bar charts of GFLOP/s on a log scale. (Please run sbatch run_bench.sh on the ECE server to get the plots below)

**N = 512**

![N=512](doc/2mm_numba_bench_512.png)

**N = 1024**

![N=1024](doc/2mm_numba_bench_1024.png)

## Design Space

| Dimension | Options | Count |
|---|---|---:|
| JIT (`@njit`) | off / on | 2 |
| `fastmath` | off / on | 2 |
| Parallel (`prange`) | off / on | 2 |
| Loop order | 3! per matmul, 2 matmuls | 36 |
| Fusion of the two matmuls | full matrix / full row / full block / full 2 level block | 4 |
| Blocking | 0 / 1 / 2 levels | 3 |
| Register blocking | none / block / 2 leve block | 3 |
| Layout of B, C | original / B transposed / C transposed / both transposed | 4 |

Total combinations: 2·2·2·36·4·3·3·4 = 41 472.
Valid combinations (`fastmath` and `prange` require `@njit`): 25 920.

| Baseline | Combinations covered |
|---|---:|
| 0 | 1 |
| 1, 2 | 36 |
| 3, 4 | 2 |
| 5 (parallel i, fusion) | 2 |
| 6 (parallel i, fusion) | 2 |
| 7, 8, 9, 10 | 4 |
| 11, 12 | 2 |
| **Total** | **49** |

Implemented: 49 / 25 920 ≈ 0.19 %.

## AST (navie baseline)

```mermaid
graph TD
  F["FunctionDef: 2MM(alpha, beta, A, B, C, D)"]
  F --> T0["Assign: temp = empty(n, n)"]
  F --> L1["For i (scale up)"]
  F --> L2["For i (1st matmul)"]
  F --> L3["For i (2nd matmul)"]

  L1 --> L1j["For j"]
  L1j --> S1["AugAssign *="]
  S1 --> S1t["A[i, j]"]
  S1 --> S1v["alpha"]
  L1j --> S2["AugAssign *="]
  S2 --> S2t["D[i, j]"]
  S2 --> S2v["beta"]

  L2 --> L2j["For j"]
  L2j --> S0["Assign: temp[i, j] = 0"]
  L2j --> L2k["For k"] --> S3["AugAssign +="]
  S3 --> S3t["temp[i, j]"]
  S3 --> S3m["Mult *"]
  S3m --> S3a["A[i, k]"]
  S3m --> S3b["B[k, j]"]

  L3 --> L3j["For j"] --> L3k["For k"] --> S4["AugAssign +="]
  S4 --> S4t["D[i, j]"]
  S4 --> S4m["Mult *"]
  S4m --> S4a["temp[i, k]"]
  S4m --> S4b["C[k, j]"]
```

## DFG (navie baseline)

Circles are the constants introduced: alpha, beta, and 0 (initial value of temp).

```mermaid
graph LR
  alpha((alpha)) --> A1["A' = alpha · A"]
  A0[A] --> A1
  beta((beta)) --> D1["D' = beta · D"]
  D0[D] --> D1
  zero((0)) --> T["temp = A' · B"]
  A1 --> T
  B[B] --> T
  T --> D2["D'' = D' + temp · C"]
  C[C] --> D2
  D1 --> D2
```

## Conclusion

- **Best hand-written kernel vs BLAS:** 12_Transposed_MK_4x3 reaches 73.5 GFLOP/s at N = 512  
(87 % of the 84.8 GFLOP/s peak) and 70.8 at N = 1024. The best BLAS gives 70.4 and 71.3.
- **Plain vs blocked BLAS:** blocking over rows of A helps little. At N = 1024 they are within 5 %
(67.9 vs 71.3, 67.6 vs 71.0). At N = 512, 13 (58.0) is the only outlier; 15 does the same
work at 67.7, so this gap is probably noise.
- **Original vs transposed B, C:** no difference for BLAS: 15 / 16 match 13 / 14. BLAS  
handles a transposed view internally. For the hand-written kernels, the layout matters  
most: 11 → 12 goes from 3.6 to 42.3 GFLOP/s (2x2, N = 1024).

---

# Swiftpack

Swiftpack explores compact tensor and matrix transformations in 
Python, the project is in its early stages of development.

## Requirements

- Python 3.10+
- `numpy`
- `numba`
- `matplotlib` for the benchmark plots

## Installation

The project can be installed in editable mode from the repository root:

```bash
python -m pip install -e .
```

For running the benchmark and demo exactly as shipped in this repo, install the extra runtime packages listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

That file adds `scipy` and `matplotlib` on top of the core package dependencies from `pyproject.toml`.

## Quick usage example

You can also import the package directly in your own code:

```python
import numpy as np
from swiftpack import swiftpack, AutoTileAndParallelizeScheduler


@swiftpack(scheduler=AutoTileAndParallelizeScheduler(), parallel=True, fastmath=True)
def matmul(A, B, C):
    n = A.shape[0]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C[i, j] += A[i, k] * B[k, j]


N = 256
A = np.random.randn(N, N).astype(np.float64)
B = np.random.randn(N, N).astype(np.float64)
C = np.zeros((N, N), dtype=np.float64)

matmul(A, B, C)
```

For details, see [documentation](https://swiftware-lab.github.io/swiftpack/).
