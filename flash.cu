#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void forward_kernel(const float *Q, const float *K, const float *V, const int N, const int d,
                               const int Tc, const int Tr, const int Bc, const int Br, const float softmax_scale,
                               float *l, float *m, float *O)
{
    int tx = threadIdx.x;
    int bx = blockIdx.x; // batch index
    int by = blockIdx.y; // head index
    int bz = blockIdx.z; // Q tile index (replaces loop over Tr)

    int qkv_offset = (bx * gridDim.y * N * d) + (by * N * d); // gridDim.y = nh
    int lm_offset = (bx * gridDim.y * N) + (by * N);          // offset for l and m

    extern __shared__ float sram[];
    int tile_size = Br * d;    // size of Qi, Oi
    int kv_tile_size = Bc * d; // size of Kj, Vj
    float *Qi = sram;
    float *Oi = &sram[tile_size];
    float *Kj = &sram[tile_size * 2];
    float *Vj = &sram[tile_size * 2 + kv_tile_size];

    // load Qi and Oi to SRAM (one Q tile per block)
    for (int x = 0; x < d; x++)
    {
        Qi[(tx * d) + x] = Q[qkv_offset + (tile_size * bz) + (tx * d) + x];
        Oi[(tx * d) + x] = O[qkv_offset + (tile_size * bz) + (tx * d) + x];
    }

    for (int j = 0; j < Tc; j++)
    {
        // load Kj, Vj to SRAM
        for (int x = 0; x < d; x++)
        {
            Kj[(tx * d) + x] = K[qkv_offset + (kv_tile_size * j) + (tx * d) + x];
            Vj[(tx * d) + x] = V[qkv_offset + (kv_tile_size * j) + (tx * d) + x];
        }
        __syncthreads(); // such that the inner loop can use the correct Kj, Vj

        float row_m = m[lm_offset + (Br * bz) + tx];
        float row_l = l[lm_offset + (Br * bz) + tx];

        for (int k = 0; k < Bc; k++)
        {
            float sum = 0;
            for (int x = 0; x < d; x++)
            {
                sum += Qi[(tx * d) + x] * Kj[(k * d) + x];
            }
            sum *= softmax_scale;
            float dotprod = sum;

            float row_m_prev = row_m;
            float row_l_prev = row_l;

            row_m = fmaxf(row_m, dotprod);
            row_l = row_l_prev * __expf(row_m_prev - row_m) + __expf(dotprod - row_m);

            // update Oi in shared memory
            for (int x = 0; x < d; x++)
            {
                Oi[(tx * d) + x] = (Oi[(tx * d) + x] * (row_l_prev / row_l) * __expf(row_m_prev - row_m)) + (__expf(dotprod - row_m) * Vj[(k * d) + x] / row_l);
            }
        }

        m[lm_offset + (Br * bz) + tx] = row_m;
        l[lm_offset + (Br * bz) + tx] = row_l;

        __syncthreads(); // otherwise, thread can use the wrong Kj, Vj in inner loop
    }

    for (int x = 0; x < d; x++)
    {
        O[qkv_offset + (tile_size * bz) + (tx * d) + x] = Oi[(tx * d) + x];
    }
}

torch::Tensor forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V)
{
    // TODO: determine Bc, Br dynamically
    const int Bc = 32;
    const int Br = 32;

    const int B = Q.size(0);
    const int nh = Q.size(1);
    const int N = Q.size(2);
    const int d = Q.size(3);

    const int Tc = ceil((float)N / Bc);
    const int Tr = ceil((float)N / Br);
    const float softmax_scale = 1.0 / sqrt(d);

    // Initialize O, l, m to HBM
    auto O = torch::zeros_like(Q);
    auto l = torch::zeros({B, nh, N});
    auto m = torch::full({B, nh, N}, -INFINITY);
    torch::Device device(torch::kCUDA);
    l = l.to(device);
    m = m.to(device);

    // Calculate SRAM size needed per block
    // const int sram_size = (3 * Bc * d * sizeof(float)) + (Bc * Br * sizeof(float));  // Qi, Kj, Vj, S
    const int sram_size = (4 * Bc * d * sizeof(float)); // Qi, Oi, Kj, Vj (no S matrix)
    int max_sram_size;
    cudaDeviceGetAttribute(&max_sram_size, cudaDevAttrMaxSharedMemoryPerBlock, 0);
    printf("Max shared memory: %d, requested shared memory: %d \\n", max_sram_size, sram_size);

    // dim3 grid_dim(B, nh); // batch_size x num_heads (when looping over Tr inside kernel)
    dim3 grid_dim(B, nh, Tr); // batch_size x num_heads x Tr (one block per Q tile)
    dim3 block_dim(Br);       // Br threads per block

    forward_kernel<<<grid_dim, block_dim, sram_size>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
        N, d, Tc, Tr, Bc, Br, softmax_scale,
        l.data_ptr<float>(), m.data_ptr<float>(), O.data_ptr<float>());
    return O;
}