use infer_tensor::{DType, Device, Error, Layout, Pool, Tensor};

#[test]
fn validates_metadata_before_reserving_storage() {
    let layout = Layout::checked(&[2, 3, 4], &[12, 4, 1]).unwrap();
    assert_eq!(layout.bytes(), 96);
    assert_eq!(layout.dtype(), DType::F32);
    for dims in [&[][..], &[0], &[1; 5]] {
        assert_eq!(Layout::contiguous(dims), Err(Error::Shape));
    }
    assert_eq!(Layout::checked(&[2, 3], &[1, 2]), Err(Error::Stride));
    assert_eq!(Layout::checked(&[2, 3], &[3]), Err(Error::Stride));
    assert_eq!(Layout::contiguous(&[usize::MAX, 2]), Err(Error::Overflow));
    assert_eq!(
        Layout::contiguous(&[isize::MAX as usize]),
        Err(Error::Overflow)
    );
    let pool = Pool::new(96);
    assert!(matches!(
        Tensor::from_slice(&pool, layout, &[0.0]),
        Err(Error::Length)
    ));
    assert_eq!(pool.usage().peak_active_bytes, 0);
}

#[test]
fn exact_reuse_clears_contents_and_eviction_preserves_limit() {
    let pool = Pool::new(16);
    let small = Layout::contiguous(&[2]).unwrap();
    let first = Tensor::from_slice(&pool, small, &[8., 9.]).unwrap();
    let ptr = first.data().as_ptr();
    assert_eq!(first.device(), Device::Cpu);
    drop(first);
    assert_eq!(pool.usage().cached_bytes, 8);
    let second = Tensor::zeros(&pool, small).unwrap();
    assert_eq!(second.data().as_ptr(), ptr);
    assert_eq!(second.data(), &[0., 0.]);
    drop(second);
    let full = Tensor::zeros(&pool, Layout::contiguous(&[4]).unwrap()).unwrap();
    assert_eq!(pool.usage().cached_bytes, 0);
    drop(full);
    pool.trim();
    assert_eq!(pool.usage().cached_bytes, 0);
    assert_eq!(pool.usage().active_bytes, 0);
}

#[test]
fn concurrent_reservations_share_one_budget() {
    let pool = Pool::new(16);
    let layout = Layout::contiguous(&[3]).unwrap();
    let held = Tensor::zeros(&pool, layout).unwrap();
    std::thread::scope(|scope| {
        scope.spawn(|| assert!(matches!(Tensor::zeros(&pool, layout), Err(Error::Budget))));
    });
    assert_eq!(pool.usage().active_bytes, 12);
    drop(held);
    assert_eq!(pool.usage().peak_active_bytes, 12);
    assert_eq!(pool.usage().active_bytes, 0);
}
