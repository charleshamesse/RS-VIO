//! Test utilities and assertion macros for comprehensive testing
//!
//! Provides:
//! - Parametric test generation
//! - Assertion helpers for complex types
//! - Test setup/teardown patterns
//! - Benchmarking macros

/// Macro for parametric test generation
///
/// # Example
/// ```ignore
/// parametric_test!(
///     test_feature_extraction,
///     [640, 800, 1024],
///     [480, 600, 768]
/// );
/// ```
#[macro_export]
macro_rules! parametric_test {
    ($test_name:ident, $values:expr) => {
        paste::paste! {
            #[test]
            fn [<$test_name _param>]() {
                for value in &$values {
                    $test_name(*value);
                }
            }
        }
    };
}

/// Macro for batch assertions on collections
///
/// # Example
/// ```ignore
/// assert_all!(vec![1, 2, 3], |x| *x > 0 && *x < 10);
/// ```
#[macro_export]
macro_rules! assert_all {
    ($collection:expr, $predicate:expr) => {
        for item in $collection {
            assert!(
                $predicate(&item),
                "assertion failed for item: {:?}",
                item
            );
        }
    };
}

/// Macro for asserting collection length
///
/// # Example
/// ```ignore
/// assert_len!(vec![1, 2, 3], 3);
/// ```
#[macro_export]
macro_rules! assert_len {
    ($collection:expr, $expected:expr) => {
        assert_eq!(
            $collection.len(),
            $expected,
            "collection length mismatch"
        );
    };
}

/// Macro for asserting None or Some with message
///
/// # Example
/// ```ignore
/// assert_some!(result, "operation should return Some");
/// assert_none!(result, "operation should return None");
/// ```
#[macro_export]
macro_rules! assert_some {
    ($option:expr) => {
        assert!($option.is_some(), "expected Some, got None");
    };
    ($option:expr, $msg:expr) => {
        assert!($option.is_some(), "expected Some, got None: {}", $msg);
    };
}

#[macro_export]
macro_rules! assert_none {
    ($option:expr) => {
        assert!($option.is_none(), "expected None, got Some");
    };
    ($option:expr, $msg:expr) => {
        assert!($option.is_none(), "expected None, got Some: {}", $msg);
    };
}

/// Macro for asserting OK or Err with message
///
/// # Example
/// ```ignore
/// assert_ok!(result, "operation should succeed");
/// assert_err!(result, "operation should fail");
/// ```
#[macro_export]
macro_rules! assert_ok {
    ($result:expr) => {
        assert!($result.is_ok(), "expected Ok, got Err: {:?}", $result);
    };
    ($result:expr, $msg:expr) => {
        assert!($result.is_ok(), "expected Ok: {}", $msg);
    };
}

#[macro_export]
macro_rules! assert_err {
    ($result:expr) => {
        assert!($result.is_err(), "expected Err, got Ok");
    };
    ($result:expr, $msg:expr) => {
        assert!($result.is_err(), "expected Err: {}", $msg);
    };
}

/// Macro for setup test with custom teardown
///
/// # Example
/// ```ignore
/// test_with_setup!(
///     setup: { let x = 42; },
///     test: { assert_eq!(x, 42); }
/// );
/// ```
#[macro_export]
macro_rules! test_with_setup {
    (setup: $setup:block, test: $test:block) => {
        {
            $setup;
            $test;
        }
    };
}

/// Macro for asserting matrix equality
///
/// # Example
/// ```ignore
/// assert_matrix_eq!(matrix1, matrix2, 1e-6);
/// ```
#[macro_export]
macro_rules! assert_matrix_eq {
    ($m1:expr, $m2:expr, $eps:expr) => {
        assert_eq!(
            $m1.len(),
            $m2.len(),
            "matrix sizes differ"
        );
        for (i, (a, b)) in $m1.iter().zip($m2.iter()).enumerate() {
            let diff = ((*a - *b) as f64).abs();
            assert!(
                diff < $eps,
                "matrix element [{}] differs: {} vs {}",
                i,
                a,
                b
            );
        }
    };
}

/// Macro for iterative testing with state
///
/// # Example
/// ```ignore
/// iter_test!(for i in 0..100 => {
///     let result = process(i);
///     assert!(result.is_ok());
/// });
/// ```
#[macro_export]
macro_rules! iter_test {
    (for $var:ident in $range:expr => $body:block) => {
        for $var in $range {
            $body
        }
    };
}

/// Macro for property-based testing
///
/// # Example
/// ```ignore
/// property_test!(|x: f64| {
///     assert!(x >= 0.0 && x <= 1.0);
/// }, samples: 100);
/// ```
#[macro_export]
macro_rules! property_test {
    ($property:expr, samples: $n:expr) => {
        for _ in 0..$n {
            let test_input = rand::random();
            assert!($property(test_input));
        }
    };
}

/// Macro for benchmark with automatic reporting
///
/// # Example
/// ```ignore
/// bench!("algorithm", {
///     expensive_computation()
/// }, iterations: 100);
/// ```
#[macro_export]
macro_rules! bench {
    ($name:expr, $block:block, iterations: $n:expr) => {
        {
            let start = std::time::Instant::now();
            for _ in 0..$n {
                { $block };
            }
            let elapsed = start.elapsed();
            let avg = elapsed.as_secs_f64() / $n as f64;
            println!("{}: total={:?}, avg={:?}", $name, elapsed, avg);
        }
    };
}

/// Macro for stress testing with panic recovery
///
/// # Example
/// ```ignore
/// stress_test!(|i| {
///     process_data(i)
/// }, threads: 8, iterations: 1000);
/// ```
#[macro_export]
macro_rules! stress_test {
    ($work:expr, threads: $t:expr, iterations: $n:expr) => {
        {
            use std::sync::Arc;
            use std::sync::atomic::{AtomicUsize, Ordering};
            
            let counter = Arc::new(AtomicUsize::new(0));
            let mut handles = vec![];
            
            for _ in 0..$t {
                let counter_clone = Arc::clone(&counter);
                let handle = std::thread::spawn(move || {
                    for i in 0..$n {
                        let _ = std::panic::catch_unwind(
                            std::panic::AssertUnwindSafe(|| {
                                $work(i)
                            })
                        );
                        counter_clone.fetch_add(1, Ordering::Relaxed);
                    }
                });
                handles.push(handle);
            }
            
            for handle in handles {
                let _ = handle.join();
            }
            
            let completed = counter.load(Ordering::Relaxed);
            println!("Stress test completed: {}/{} operations", completed, $t * $n);
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_assert_all_macro() {
        let values: Vec<i32> = vec![1, 2, 3, 4, 5];
        assert_all!(values, |x: &i32| *x > 0 && *x < 10);
    }

    #[test]
    fn test_assert_len_macro() {
        let vec = vec![1, 2, 3];
        assert_len!(vec, 3);
    }

    #[test]
    fn test_assert_some_macro() {
        let value = Some(42);
        assert_some!(value);
    }

    #[test]
    fn test_assert_ok_macro() {
        let result: Result<i32, String> = Ok(42);
        assert_ok!(result);
    }

    #[test]
    fn test_assert_matrix_eq_macro() {
        let m1: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        let m2: Vec<f64> = vec![1.00001, 2.00001, 3.00001, 4.00001];
        assert_matrix_eq!(m1, m2, 1e-3);
    }

    #[test]
    fn test_iter_test_macro() {
        iter_test!(for i in 0..5 => {
            assert!(i >= 0 && i < 5);
        });
    }
}
