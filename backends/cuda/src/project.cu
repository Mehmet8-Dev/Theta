// ABI: [output float count, columns or heads, inner width or KV offset, operation].
// Kernel::new enforces every bound, including 128 scores per query head.
extern "C" __global__ void project(const float *x, const float *w, float *y,
                                 unsigned count, unsigned n, unsigned k, unsigned op) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (op == 0) {
        float sum = 0;
        for (unsigned j=0; j<k; ++j)
            sum = fmaf(x[(i/n)*k+j], w[(i%n)*k+j], sum);
        y[i] = sum;
    } else if (op == 1) {
        y[i] = x[i] + w[i];
    } else if (op == 2) {
        y[i] = x[i] / (1.f + expf(-x[i])) * w[i];
    } else if (op == 3) {
        if (i >= count/64) return;
        unsigned row = i*64;
        float sum = 0;
        for (unsigned j=0; j<64; ++j) sum += x[row+j]*x[row+j];
        float scale = 1.f/sqrtf(sum/64.f + 1e-5f);
        for (unsigned j=0; j<64; ++j) y[row+j] = x[row+j]*(scale*w[j]);
    } else if (op == 4) {
        if (i >= count/2) return;
        unsigned p = 2*i;
        y[p] = x[p]*w[p+1] - x[p+1]*w[p];
        y[p+1] = x[p]*w[p] + x[p+1]*w[p+1];
    } else {
        if (i >= count/8) return;
        unsigned end = k + i/n + 1, stride = 4*n, head = ((i%n)/2)*8;
        unsigned values = k*stride + count/2;
        float scores[128], peak = -3.402823466e38f;
        for (unsigned t=0; t<end; ++t) {
            float dot = 0;
            for (unsigned j=0; j<8; ++j) dot += x[i*8+j]*w[t*stride+head+j];
            scores[t] = dot/sqrtf(8.f);
            peak = fmaxf(peak,scores[t]);
        }
        float total = 0;
        for (unsigned t=0; t<end; ++t) total += (scores[t] = expf(scores[t]-peak));
        for (unsigned j=0; j<8; ++j) {
            float acc = 0;
            for (unsigned t=0; t<end; ++t)
                acc += (scores[t]/total)*w[values+t*stride+head+j];
            y[i*8+j] = acc;
        }
    }
}
