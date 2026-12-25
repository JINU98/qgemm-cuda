## CUDA warm-up (grayscale)

**Goal:** write and run a first kernel from scratch, outside notebooks.

**What I learned**
- A kernel is written from one thread's point of view. Each thread computes its global index from its block index, the block size and its position in the block.
- The grid is rounded up so every element gets a thread, so the last block has extra threads. **A bounds check is mandatory.**
- Every CUDA program follows the same pattern: allocate on the host → allocate on the GPU → copy in → launch → copy back → check against the CPU.
- CUDA API calls return error codes instead of crashing. Without checking them, failures are silent. A `CHECK` macro wraps each call and prints the error and line number. Kernel launches return nothing, so I check `cudaGetLastError()` right after each launch.

---

## Data types and number formats

**What I learned**
- `int8_t`, `int32_t` and `size_t` are standard C/C++ types, not CUDA ones. The number in the name guarantees the width; plain `int` is 32 bits on every platform I use, but the standard only promises at least 16.
- `size_t` is unsigned and 64-bit here. I use it for byte counts and allocation sizes so large products can't overflow; plain `int` is fine for loop indices.
- CUDA-specific types so far: `dim3` (block and grid sizes), `cudaError_t`, `cudaEvent_t`.
- **Naming trap:** CUDA's `int4` is a vector of four 32-bit ints (used for 16-byte loads), *not* a 4-bit integer. CUDA has no 4-bit integer type; INT4 values are packed two per byte.
- Low-precision formats for LLMs:
  - 16-bit: FP16 (E5M10, max about 65,504) and BF16 (E8M7, FP32's range).
  - 8-bit: FP8 E4M3 (more precision) and E5M2 (more range), and INT8.
  - Below 8 bits: FP6, FP4 E2M1 and INT4; ternary (BitNet, about 1.58 bits) and binary.
  - **Block-scaled formats** (MXFP8/6/4, NVFP4) give each small block of values its own scale, which makes 4- and 6-bit values usable. Blackwell runs them on Tensor Cores.
- Recent GPUs lack fast INT4 Tensor Core instructions, so INT4 kernels usually unpack the weights to INT8 or FP16 in registers ("weight-only" quantization).

---

## Why INT8 GEMMs accumulate in 32 bits

- The largest int8 × int8 product is (−128) × (−128) = 16,384.
- One output sums K products. At K = 4096 the worst case is 4096 × 16,384 ≈ **67 million**.
- Typical random values partly cancel, but are still about √K × 5,500 ≈ **350,000**: about 10× the INT16 limit (32,767) and 5× FP16's (65,504).
- So the accumulator must be int32 (limit about 2.1 billion). Tensor Cores do the same: int8 in, int32 out.
- **16-bit output is still possible, through dequantization.** Each int8 value stands for a real value times a scale, so the real output is the integer sum × the X row's scale × the W column's scale. With realistic scales (activations about 0.02, weights about 0.001) the result shrinks back to normal activation sizes and fits in FP16. The order is what matters: accumulate in int32 → convert to float → apply the scales → convert to FP16. This is the "fused dequant epilogue" planned for v7. For now I keep int32 output, so the correctness check stays exact.

---

## Registers and the memory hierarchy

- A thread's intermediate values (the running sum, conversions, the scaled result) live in **registers**. Only the final result is written to global memory. That's what "fused" means.
- From fastest to slowest: registers (per thread) → shared memory (per block) → L1/L2 caches → global memory (GDDR7). Most of the optimization ladder moves data up this list.
- Registers are 32-bit slots with no type of their own; the instruction decides how to read the bits. A lone int8 wastes 24 of 32 bits. Packing 4 int8 values per register is what `dp4a` and Tensor Core operands use.
- If a kernel needs more registers than it has, values **spill** to "local memory", which is really slow global memory. `nvcc -Xptxas -v` reports register use and spills.

---

## Matrix layout for LLM layers

- PyTorch stores a linear layer's weight as **[out_features, in_features]**, i.e. N×K. The layer computes **Y = X × Wᵀ**.
- I never build Wᵀ. Column j of Wᵀ is row j of W, so each thread walks **along row j of W**: address = j × K + l. Each output is the dot product of row i of X with row j of W.
- In row-major storage, address = row × (row length) + column. W's row length is **K**, not N.
- Llama-3-8B shapes (K → N): Q and O 4096 → 4096; K and V 4096 → 1024 (grouped-query attention: 8 KV heads × 128); gate and up 4096 → 14336; down 14336 → 4096.
- M is the number of tokens: 1 for decode (memory-bound), 16 for a small batch, 128 for a short prefill (moving towards compute-bound).
- cuBLAS is column-major. Calling it with "TN" (transpose W, not X) computes the row-major Y = X·Wᵀ without copying anything, and it's cuBLAS's preferred INT8 layout.

---

## v0, naive INT8 GEMM

**Design:** one thread per output element; a 16×16 block; x → columns (N), y → rows (M); int8 inputs, int32 accumulation and output. Exact match against a CPU reference.

**Timing method:** 5 warm-up launches, then CUDA events around 20 launches, with a synchronize before reading. CPU timers don't work because launches are asynchronous. TOPS = 2 × M × N × K ÷ seconds ÷ 10¹², computed in `double` because 2 × M × N × K is about 4.3 billion and overflows `int`.

| Shape (M × N × K) | Time | TOPS | Correctness |
|---|---|---|---|
| 128 × 4096 × 1024 | 0.661 ms | 1.62 | PASS |
| 128 × 4096 × 4096 | 2.633 ms | 1.63 | PASS |

**Analysis**
- Time scales exactly with K (×4.0) and TOPS stays flat: **no data reuse**. Bigger problems get no more efficient.
- Effective bandwidth is about 7–10 GB/s from the minimum data moved, **under 1%** of the 5090's roughly 1.8 TB/s.
- Why it's slow:
  1. a warp's 32 threads read 32 different W rows, K bytes apart, so the reads are scattered across memory;
  2. every thread re-reads its whole X row and W row, so there's **no reuse**;
  3. there's **one int8 per instruction**, using 8 of each register's 32 bits.

**Bugs I hit (and how I found them)**
- **The random fill cast before the arithmetic.** Dividing `(int8_t)rand()` by `RAND_MAX` uses integer division and always gives 0, so the test would "pass" on all-zero data. Then `(int8_t)rand() % 256 - 128` only worked through overflow wrap-around. Fix: do the arithmetic first, cast last. *Rule: cast the final value, not the first.*
- **W's row length in the CPU check.** I used N instead of K. It was hidden because K = N; testing a shape with K ≠ N exposed it. *Rule: always test non-square shapes.*
- **The comma operator.** Removing `fmaxf` but keeping `(a, b)` compiled silently and kept only the last element's difference. Replaced with an exact mismatch count.
- **Float CPU reference.** A float holds whole numbers exactly only up to about 16.7 million, and sums reach about 67 million, so a float check could report false failures. The CPU sum is int32 now.
- **Byte counts.** Changing the types without changing the element size in `cudaMemcpy` would have read 4× past the end of the int8 arrays.
- **Integer promotion:** int8 operands are automatically promoted to `int` before arithmetic, so the multiply is already 32-bit. I still cast explicitly for clarity.
- **Float rounding in the FP32 kernel:** the GPU fuses multiply and add (FMA, rounded once), while the CPU rounds twice. A difference of 0.000366 was normal, and it's one reason INT8 gives a cleaner, exact check.

**Next:** v1. Remap threads so a warp's neighbouring threads read neighbouring bytes of W.
