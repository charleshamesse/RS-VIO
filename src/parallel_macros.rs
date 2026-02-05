//! Parallel Processing and Threading Macros
//!
//! Provides safe abstractions for parallel computation patterns:
//! - Rayon parallel iteration helpers
//! - Thread spawning with error handling
//! - Scoped thread patterns
//! - Work queue patterns
//! - Parallel reduction patterns

/// Execute a closure in a rayon thread pool and collect results
#[macro_export]
macro_rules! par_map {
    ($iter:expr, $closure:expr) => {
        {
            use rayon::prelude::*;
            $iter.par_iter().map($closure).collect::<Vec<_>>()
        }
    };
}

/// Execute a closure in parallel with filtering
#[macro_export]
macro_rules! par_filter_map {
    ($iter:expr, $closure:expr) => {
        {
            use rayon::prelude::*;
            $iter.par_iter().filter_map($closure).collect::<Vec<_>>()
        }
    };
}

/// Parallel reduction with an initial value
#[macro_export]
macro_rules! par_reduce {
    ($iter:expr, $init:expr, $closure:expr) => {
        {
            use rayon::prelude::*;
            $iter
                .par_iter()
                .fold(|| $init, $closure)
                .reduce(|| $init, $closure)
        }
    };
}

/// Parallel sum of numeric values
#[macro_export]
macro_rules! par_sum {
    ($iter:expr) => {
        {
            use rayon::prelude::*;
            $iter.par_iter().sum()
        }
    };
}

/// Parallel average of numeric values
#[macro_export]
macro_rules! par_avg {
    ($iter:expr) => {
        {
            use rayon::prelude::*;
            let sum: f64 = $iter.par_iter().map(|x| *x as f64).sum();
            sum / $iter.len() as f64
        }
    };
}

/// Spawn a thread with error handling and name
#[macro_export]
macro_rules! spawn_thread {
    ($name:expr, $closure:expr) => {
        {
            std::thread::Builder::new()
                .name($name.to_string())
                .spawn($closure)
                .unwrap_or_else(|e| {
                    log::error!("Failed to spawn thread '{}': {}", $name, e);
                    panic!("Thread spawn failed")
                })
        }
    };
}

/// Wait for thread and handle result
#[macro_export]
macro_rules! join_thread {
    ($handle:expr, $context:expr) => {
        {
            match $handle.join() {
                Ok(result) => result,
                Err(_) => {
                    log::error!("Thread panicked: {}", $context);
                    return Err(anyhow::anyhow!("Thread panicked: {}", $context));
                }
            }
        }
    };
}

/// Create scoped threads for parallel work with lifetime safety
#[macro_export]
macro_rules! scoped_threads {
    ($data:expr, $closure:expr) => {
        {
            std::thread::scope(|s| {
                let handles: Vec<_> = $data
                    .into_iter()
                    .map(|item| {
                        s.spawn(move || {
                            ($closure)(item)
                        })
                    })
                    .collect();

                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| {
                        log::error!("Scoped thread panicked");
                        panic!("Scoped thread failure")
                    }))
                    .collect::<Vec<_>>()
            })
        }
    };
}

/// Execute async code using tokio
#[macro_export]
macro_rules! async_block {
    ($closure:expr) => {
        {
            let rt = tokio::runtime::Runtime::new().unwrap_or_else(|e| {
                log::error!("Failed to create tokio runtime: {}", e);
                panic!("Runtime creation failed")
            });

            rt.block_on($closure)
        }
    };
}

/// Batch parallel processing with configurable batch size
#[macro_export]
macro_rules! par_batch {
    ($items:expr, batch_size=$size:expr, $closure:expr) => {
        {
            use rayon::prelude::*;
            $items
                .chunks($size)
                .par_bridge()
                .flat_map(|chunk| {
                    chunk.iter().map($closure).collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        }
    };
}

/// Parallel fold (map-reduce) operation
#[macro_export]
macro_rules! par_fold {
    ($iter:expr, $init:expr, $map_fn:expr, $reduce_fn:expr) => {
        {
            use rayon::prelude::*;
            $iter
                .par_iter()
                .fold(|| $init, $map_fn)
                .reduce(|| $init, $reduce_fn)
        }
    };
}

/// Wait for multiple threads to complete
#[macro_export]
macro_rules! join_all_threads {
    ($handles:expr) => {
        {
            $handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        log::error!("Thread panicked in join_all");
                        panic!("Thread panicked")
                    })
                })
                .collect::<Vec<_>>()
        }
    };
}

/// Parallel iteration with early termination
#[macro_export]
macro_rules! par_find {
    ($iter:expr, $predicate:expr) => {
        {
            use rayon::prelude::*;
            $iter.par_iter().find_any($predicate)
        }
    };
}

/// Parallel any/all checks
#[macro_export]
macro_rules! par_any {
    ($iter:expr, $predicate:expr) => {
        {
            use rayon::prelude::*;
            $iter.par_iter().any($predicate)
        }
    };
}

#[macro_export]
macro_rules! par_all {
    ($iter:expr, $predicate:expr) => {
        {
            use rayon::prelude::*;
            $iter.par_iter().all($predicate)
        }
    };
}

/// Parallel sort (in-place)
#[macro_export]
macro_rules! par_sort {
    ($vec:expr) => {
        {
            use rayon::prelude::*;
            $vec.par_sort_unstable();
        }
    };
}

/// Parallel sort by key
#[macro_export]
macro_rules! par_sort_by {
    ($vec:expr, $key_fn:expr) => {
        {
            use rayon::prelude::*;
            $vec.par_sort_by_key($key_fn);
        }
    };
}

/// Execute code with a timeout (approximate)
#[macro_export]
macro_rules! with_timeout {
    ($duration:expr, $closure:expr) => {
        {
            use std::sync::{Arc, Mutex};
            use std::sync::atomic::{AtomicBool, Ordering};

            let result = Arc::new(Mutex::new(None));
            let done = Arc::new(AtomicBool::new(false));

            let result_clone = result.clone();
            let done_clone = done.clone();

            let handle = std::thread::spawn(move || {
                let res = $closure;
                *result_clone.lock().unwrap() = Some(res);
                done_clone.store(true, Ordering::SeqCst);
            });

            std::thread::sleep($duration);

            if done.load(Ordering::SeqCst) {
                result.lock().unwrap().take()
            } else {
                log::warn!("Operation timed out after {:?}", $duration);
                None
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_map() {
        let data = vec![1, 2, 3, 4, 5];
        let result = par_map!(data, |x| x * 2);
        assert_eq!(result, vec![2, 4, 6, 8, 10]);
    }

    #[test]
    fn test_par_sum() {
        let data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result: f64 = par_sum!(data);
        assert!((result - 15.0).abs() < 1e-10);
    }

    #[test]
    fn test_par_avg() {
        let data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result: f64 = par_avg!(data);
        assert!((result - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_par_sort() {
        let mut data = vec![5, 2, 8, 1, 9];
        par_sort!(data);
        assert_eq!(data, vec![1, 2, 5, 8, 9]);
    }
}
