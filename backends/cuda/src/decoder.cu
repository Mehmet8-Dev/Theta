#include "weights.cuh"

extern "C" __global__ void embedding_row(const unsigned char *weights, float *x,
                                          unsigned row, unsigned dim, unsigned kind) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    unsigned index = row * dim + i;
    x[i] = kind == 0 ? reinterpret_cast<const float *>(weights)[index]
                     : weight(weights, index, kind);
}

extern "C" __global__ void rms(const float *x, const float *weights, float *out,
                                unsigned dim, float eps) {
    __shared__ float work[128];
    unsigned lane = threadIdx.x;
    float squares = 0.f;
    for (unsigned i = lane; i < dim; i += 128) squares += x[i] * x[i];
    work[lane] = squares;
    __syncthreads();
    for (unsigned d = 64; d; d >>= 1) {
        if (lane < d) work[lane] += work[lane + d];
        __syncthreads();
    }
    float scale = 1.f / sqrtf(work[0] / float(dim) + eps);
    for (unsigned i = lane; i < dim; i += 128)
        out[i] = weights[i] * (x[i] * scale);
}

extern "C" __global__ void residual(float *x, const float *delta, unsigned dim) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) x[i] += delta[i];
}

extern "C" __global__ void swiglu(float *gate, const float *up, unsigned dim) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) gate[i] = gate[i] / (1.f + expf(-gate[i])) * up[i];
}

// select_row returns a stripe-local row in a float. It uses an out-of-range
// row to report invalid logits. Preserve that failure across all stripes.
extern "C" __global__ void merge_winner(const float *candidate, unsigned *winner,
                                         unsigned offset, unsigned rows) {
    float row = candidate[0], score = candidate[1];
    if (!(row >= 0.f && row < float(rows)) || !isfinite(score)) {
        winner[0] = ~0u;
        winner[1] = __float_as_uint(score);
        return;
    }
    unsigned id = offset + unsigned(row);
    if (offset == 0 || (winner[0] != ~0u && score > __uint_as_float(winner[1]))) {
        winner[0] = id;
        winner[1] = __float_as_uint(score);
    }
}
