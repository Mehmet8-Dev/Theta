use infer_cpu::{matmul, matmul_cancellable};
use infer_tensor::{Error, Layout, Pool, Tensor};

fn matrix(pool: &Pool, shape: [usize; 2], data: &[f32]) -> Tensor {
    Tensor::from_slice(pool, Layout::contiguous(&shape).unwrap(), data).unwrap()
}

#[test]
fn asymmetric_product_has_row_major_orientation() {
    let pool = Pool::new(65536);
    let x = matrix(&pool, [2, 3], &[1., 2., 3., 4., 5., 6.]);
    let w = matrix(&pool, [3, 2], &[1., 2., 3., 4., 5., 6.]);
    let y = matmul(&pool, &x, &w).unwrap();
    assert_eq!(y.layout().shape(), &[2, 2]);
    assert_eq!(y.data(), &[22., 28., 49., 64.]);
    assert_eq!(pool.usage().active_bytes, 64);
}

#[test]
fn theta_matches_independent_scalar_reference() {
    let mut seed = 42_u32;
    let mut random = |len: usize| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                2. * (seed as f32 / u32::MAX as f32) - 1.
            })
            .collect::<Vec<_>>()
    };
    let pool = Pool::new(1 << 20);
    for (m, k, n) in [(4, 8, 7), (1, 1, 1), (65, 17, 13), (3, 128, 32), (9, 1, 5)] {
        let x = matrix(&pool, [m, k], &random(m * k));
        let w = matrix(&pool, [k, n], &random(k * n));
        let y = matmul(&pool, &x, &w).unwrap();
        let mut max_error = 0_f64;
        for i in 0..m {
            for j in 0..n {
                let expected: f64 = (0..k)
                    .map(|p| f64::from(x.data()[i * k + p]) * f64::from(w.data()[p * n + j]))
                    .sum();
                let error = (f64::from(y.data()[i * n + j]) - expected).abs();
                assert!(error <= 1e-5 + 1e-5 * expected.abs(), "{i},{j}: {error}");
                max_error = max_error.max(error);
            }
        }
        println!("{m}x{k}x{n} max_abs_error={max_error:e}");
    }
    assert_eq!(pool.usage().active_bytes, 0);
}

#[test]
fn cancelled_after_first_native_block_releases_every_temporary() {
    let pool = Pool::new(65536);
    let x = matrix(&pool, [65, 2], &[1.; 130]);
    let w = matrix(&pool, [2, 1], &[3., 4.]);
    let baseline = pool.usage().active_bytes;
    let mut checks = 0;
    let result = matmul_cancellable(&pool, &x, &w, || {
        checks += 1;
        checks == 4 // entry, pack, first block, second block
    });
    assert!(matches!(result, Err(Error::Cancelled)));
    assert_eq!(pool.usage().peak_active_bytes, baseline + 65 * 4 + 2 * 4);
    assert_eq!(pool.usage().active_bytes, baseline);
    assert_eq!(matmul(&pool, &x, &w).unwrap().data(), &[7.; 65]);
    assert_eq!(pool.usage().active_bytes, baseline);
}

#[test]
fn packed_weights_have_an_exact_budget_and_rollback() {
    let pool = Pool::new(15);
    let x = matrix(&pool, [1, 1], &[2.]);
    let w = matrix(&pool, [1, 1], &[3.]);
    assert!(matches!(matmul(&pool, &x, &w), Err(Error::Budget)));
    let usage = pool.usage();
    assert_eq!(usage.active_bytes, 8);
    assert_eq!(usage.peak_active_bytes, 12);
    assert!(usage.active_bytes + usage.cached_bytes <= 15);
    let exact = Pool::new(8);
    assert_eq!(matmul(&exact, &x, &w).unwrap().data(), &[6.]);
}

#[test]
fn rejects_invalid_shapes_lengths_and_nonfinite_values() {
    let pool = Pool::new(65536);
    let x = matrix(&pool, [1, 2], &[1., 2.]);
    assert!(matches!(matmul(&pool, &x, &x), Err(Error::Shape)));
    assert_eq!(
        infer_cpu::multiply_rows(&[1.], x.data(), 2, &mut [0.]),
        Err(Error::Shape)
    );
    assert_eq!(
        infer_cpu::multiply_rows(x.data(), x.data(), 2, &mut []),
        Err(Error::Length)
    );
    let w = matrix(&pool, [2, 1], &[0., f32::NAN]);
    assert!(matches!(matmul(&pool, &x, &w), Err(Error::NonFinite)));
    let w = matrix(&pool, [2, 1], &[0., f32::MAX]);
    assert!(matches!(matmul(&pool, &x, &w), Err(Error::NonFinite)));
}
