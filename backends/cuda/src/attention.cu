// KV pages contain one key row followed by one value row. All addressing
// starts from the request's device page table and the model's layer arena.
extern "C" __global__ void rotate_store(float *qkv, float *kv, const unsigned *pages,
                                        const float *frequency, unsigned pos,
                                        unsigned queries, unsigned width, unsigned dim) {
    unsigned i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= queries + width) return;
    float sine, cosine;
    sincosf(float(pos) * frequency[(i % dim) / 2], &sine, &cosine);
    float a = qkv[i], b = qkv[i + 1];
    float x = a * cosine - b * sine;
    float y = a * sine + b * cosine;
    if (i < queries) {
        qkv[i] = x;
        qkv[i + 1] = y;
    } else {
        unsigned local = i - queries;
        float *page = kv + (2 * width) * pages[pos];
        page[local] = x;
        page[local + 1] = y;
        page[width + local] = qkv[queries + width + local];
        page[width + local + 1] = qkv[queries + width + local + 1];
    }
}

extern "C" __global__ void score_rows(const float *q, const float *kv, const unsigned *pages,
                                       float *scores, unsigned length, unsigned width,
                                       unsigned dim, unsigned heads_per_kv, float scale) {
    // Four independent warps per CTA. One dot product per warp.
    unsigned token = blockIdx.x * 4 + threadIdx.x / 32;
    if (token >= length) return;
    unsigned lane = threadIdx.x % 32, head = blockIdx.y;
    const float *query = q + head * dim;
    const float *key = kv + (2 * width) * pages[token] + head / heads_per_kv * dim;
    float score = 0.f;
    for (unsigned j = lane; j < dim; j += 32) score += query[j] * key[j];
    for (unsigned d = 16; d; d >>= 1) score += __shfl_down_sync(0xffffffff, score, d);
    if (lane == 0) scores[head * length + token] = score / scale;
}

extern "C" __global__ void normalize_scores(float *scores, unsigned length) {
    __shared__ float work[128];
    unsigned i = threadIdx.x;
    float *row = scores + blockIdx.x * length;
    float peak = -__int_as_float(0x7f800000);
    for (unsigned t = i; t < length; t += 128) peak = fmaxf(peak, row[t]);
    work[i] = peak;
    __syncthreads();
    for (unsigned d = 64; d; d >>= 1) {
        if (i < d) work[i] = fmaxf(work[i], work[i + d]);
        __syncthreads();
    }
    peak = work[0];
    __syncthreads(); // Every thread reads the maximum before work gets reused.
    float total = 0.f;
    for (unsigned t = i; t < length; t += 128) {
        row[t] = expf(row[t] - peak);
        total += row[t];
    }
    work[i] = total;
    __syncthreads();
    for (unsigned d = 64; d; d >>= 1) {
        if (i < d) work[i] += work[i + d];
        __syncthreads();
    }
    total = work[0];
    for (unsigned t = i; t < length; t += 128) row[t] /= total;
}

extern "C" __global__ void mix_values(const float *scores, const float *kv,
                                       const unsigned *pages, float *out,
                                       unsigned length, unsigned width, unsigned dim,
                                       unsigned heads_per_kv) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x, head = blockIdx.y;
    if (j >= dim) return;
    unsigned col = head / heads_per_kv * dim + j;
    const float *row = scores + head * length;
    float value = 0.f;
    for (unsigned t = 0; t < length; ++t)
        value += row[t] * kv[(2 * width) * pages[t] + width + col];
    out[head * dim + j] = value;
}
