#include <ggml.h>
#include <ggml-cpu.h>

// One graph contains two leaves and one operation. Rust owns every data buffer.
#define GRAPH_SIZE 8

size_t theta_graph_bytes(void) {
    return 3 * ggml_tensor_overhead() + ggml_graph_overhead_custom(GRAPH_SIZE, false);
}

// Return 1 when a larger workspace is needed, 0 on success, -1 on failure.
// All pointers are borrowed synchronously. Shapes and lengths are checked in Rust.
int theta_matmul(int m, int k, int n, const float *x, const float *wt, float *y,
                 void *arena, void *work, size_t *work_bytes) {
    struct ggml_init_params params = {
        .mem_size = theta_graph_bytes(), .mem_buffer = arena, .no_alloc = true
    };
    struct ggml_context *ctx = ggml_init(params);
    if (!ctx) return -1;
    // GGML stores the innermost axis first. Its product computes X times WT^T.
    struct ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    a->data = (void *)x;
    b->data = (void *)wt;
    struct ggml_tensor *out = ggml_mul_mat(ctx, b, a);
    out->data = y;
    struct ggml_cgraph *graph = ggml_new_graph_custom(ctx, GRAPH_SIZE, false);
    ggml_build_forward_expand(graph, out);
    struct ggml_cplan plan = ggml_graph_plan(graph, 1, NULL);
    int status;
    if (plan.work_size > *work_bytes) {
        *work_bytes = plan.work_size;
        status = 1;
    } else {
        plan.work_data = work;
        status = ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS ? 0 : -1;
    }
    ggml_free(ctx);
    return status;
}
