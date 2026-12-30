"""A single Llama layer with a fixed context and Core ML-owned KV buffers."""

from .gguf import check


def convert_layer(spec, group):
    import coremltools as ct
    import numpy as np
    from coremltools.converters.mil.mil import Builder as mb, types

    width, heads, kv, context = (spec[key] for key in ("dim", "heads", "kv", "context"))
    dim = width // heads
    state_shape = (kv, context, dim)
    token_positions = np.arange(context, dtype=np.int32)
    angles = token_positions[:, None] * spec["base"] ** (-np.arange(0, dim, 2) / dim)
    cos, sin = (fn(angles).astype(np.float16) for fn in (np.cos, np.sin))
    groups = np.arange(heads, dtype=np.int32) // (heads // kv)
    if "attn_qkv" in group:
        q, k, v = np.split(group["attn_qkv"], [width, width + kv * dim])
    else:
        q, k, v = (group[f"attn_{op}"] for op in ("q", "k", "v"))
    if "ffn_swiglu" in group:
        gate, up = np.split(group["ffn_swiglu"], 2)
    else:
        gate, up = (group[f"ffn_{op}"] for op in ("gate", "up"))

    def weight(value):
        with np.errstate(over="ignore"):
            half = value.astype(np.float16)
        check(np.isfinite(half).all(), "ANE layer weight exceeds FP16 storage")
        return half

    def linear(x, values):
        return mb.linear(x=x, weight=weight(values))

    def norm(x, key):
        full = mb.cast(x=x, dtype="fp32")
        mean = mb.reduce_mean(x=mb.square(x=full), axes=[1], keep_dims=True)
        scaled = mb.mul(x=full, y=mb.rsqrt(x=mb.add(x=mean, y=np.float32(spec["eps"]))))
        return mb.cast(x=mb.mul(x=scaled, y=group[key].reshape(1, width)), dtype="fp16")

    @mb.program(
        input_specs=[mb.TensorSpec((1, width), dtype=types.fp32),
                     mb.TensorSpec((1,), dtype=types.int32),
                     mb.StateTensorSpec(state_shape, dtype=types.fp16),
                     mb.StateTensorSpec(state_shape, dtype=types.fp16)],
        opset_version=ct.target.iOS18,
    )
    def program(hidden, position, keys, values):
        x = mb.cast(x=hidden, dtype="fp16")
        attn = norm(hidden, "attn_norm")
        c, s = (mb.gather(x=a, indices=position, axis=0) for a in (cos, sin))

        def rotate(projected, count):
            pairs = mb.reshape(x=projected, shape=(count, dim // 2, 2))
            a = mb.slice_by_index(x=pairs, begin=[0, 0, 0], end=[count, dim // 2, 1],
                                  squeeze_mask=[False, False, True])
            b = mb.slice_by_index(x=pairs, begin=[0, 0, 1], end=[count, dim // 2, 2],
                                  squeeze_mask=[False, False, True])
            rotated = mb.stack(values=[mb.sub(x=mb.mul(x=a, y=c), y=mb.mul(x=b, y=s)),
                                       mb.add(x=mb.mul(x=a, y=s), y=mb.mul(x=b, y=c))], axis=2)
            return mb.reshape(x=rotated, shape=(count, 1, dim))

        def update(state, row):
            current = mb.read_state(input=state)
            at_position = mb.equal(x=token_positions.reshape(1, context, 1), y=position)
            updated = mb.select(cond=at_position, a=row, b=current)
            return mb.coreml_update_state(state=state, value=updated)

        query = rotate(linear(attn, q), heads)
        cached_k = update(keys, rotate(linear(attn, k), kv))
        cached_v = update(values, mb.reshape(x=linear(attn, v), shape=(kv, 1, dim)))
        k_rows = mb.gather(x=cached_k, indices=groups, axis=0)
        v_rows = mb.gather(x=cached_v, indices=groups, axis=0)
        logits = mb.matmul(x=mb.mul(x=query, y=np.float16(dim ** -0.5)), y=k_rows, transpose_y=True)
        visible = mb.less_equal(x=token_positions, y=position)
        masked = mb.select(cond=visible, a=logits, b=np.float16(-65504))
        attended = mb.matmul(x=mb.softmax(x=masked, axis=-1), y=v_rows)
        residual = mb.add(x=x, y=linear(mb.reshape(x=attended, shape=(1, width)), group["attn_output"]))
        ff = norm(residual, "ffn_norm")
        gated = mb.mul(x=mb.silu(x=linear(ff, gate)), y=linear(ff, up))
        return mb.cast(x=mb.add(x=residual, y=linear(gated, group["ffn_down"])),
                       dtype="fp32", name="result")

    return ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT32, skip_model_load=True)
