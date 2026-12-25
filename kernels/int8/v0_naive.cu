#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <stdint.h>


#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    printf("CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)



__global__ void matmul_k(const int8_t *a, const int8_t *b, int32_t *result,
                         int m, int k, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= m || j >= n) return;

    int32_t partial_sum = 0;
    for (int l = 0; l < k; ++l) {
	// partial_sum += a[(i*k)+l] * b[(l*n)+j];
        partial_sum += (int32_t)a[(i*k)+l] * (int32_t)b[(j*k)+l]; // casting happens anyways, for a transposed matrix j and l chnages
    }
    result[(i*n)+j] = partial_sum;
}

void fill_random(int8_t *x, int count) {
    for (int i = 0; i < count; i++) {
        x[i] = (int8_t)(rand() % 256 - 128);
    }
}

int main(void) {
    int m = 128, k = 4096, n = 4096;

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

//    float *a      = (float *)malloc(m * k * sizeof(float));  // 100 x 64
//    float *b      = (float *)malloc(k * n * sizeof(float));  // 64 x 50
//    float *result = (float *)malloc(m * n * sizeof(float));  // 100 x 50

    int8_t  *a      = (int8_t  *)malloc((size_t)m * k * sizeof(int8_t));   // X: M x K
    int8_t  *b      = (int8_t  *)malloc((size_t)n * k * sizeof(int8_t));   // W: N x K
    int32_t *result = (int32_t *)malloc((size_t)m * n * sizeof(int32_t));  // Y: M x N

    srand(42);
    fill_random(a, m*k);
    fill_random(b, k*n);

    // added: GPU memory, and copy the inputs over
    int8_t *d_a, *d_b;
    int32_t *d_result;

    CHECK(cudaMalloc(&d_a, m * k * sizeof(int8_t)));
    CHECK(cudaMalloc(&d_b, k * n * sizeof(int8_t)));
    CHECK(cudaMalloc(&d_result, m * n * sizeof(int32_t)));

    CHECK(cudaMemcpy(d_a, a, m * k * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, b, k * n * sizeof(int8_t), cudaMemcpyHostToDevice));

    dim3 threadsPerBlock(16, 16);
    dim3 blocksperGrid((n+15)/16, (m+15)/16);
    for (int i=0; i<5; i++){
	matmul_k<<<blocksperGrid, threadsPerBlock>>>(d_a, d_b, d_result, m, k, n);
	}
    CHECK(cudaEventRecord(start));
    for (int i=0; i<20; i++){
        matmul_k<<<blocksperGrid, threadsPerBlock>>>(d_a, d_b, d_result, m, k, n);
   	}
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    
    float ms_per_launch = ms / 20.0f;
    double tops = 2.0 * m * n * k / (ms_per_launch / 1000.0) / 1e12;
    printf("M=%d N=%d K=%d  time: %.3f ms  throughput: %.2f TOPS\n", m, n, k, ms_per_launch, tops);

//    matmul_k<<<blocksperGrid, threadsPerBlock>>>(d_a, d_b, d_result, m, k, n);

    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(result, d_result, m * n * sizeof(int32_t), cudaMemcpyDeviceToHost));


    // added: compare every element with the CPU
    long mismatches = 0;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            int32_t sum = 0;
            for (int l = 0; l < k; l++) sum += a[(i*k)+l] * b[(j*k)+l];
            //max_diff = (max_diff, (sum - result[(i*n)+j]));
	    if (sum != result[(i*n)+j]) mismatches++;
        }
    }
    //printf("max difference: %g\n", max_diff);
    printf("mismatches: %ld (%s)\n", mismatches, mismatches == 0 ? "PASS" : "FAIL");


    CHECK(cudaFree(d_a));
    CHECK(cudaFree(d_b));
    CHECK(cudaFree(d_result));

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    free(a);
    free(b);
    free(result);
    return 0;
}
