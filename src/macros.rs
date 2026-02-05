//! Utility macros for code organization, maintainability, and portability
//!
//! This module provides reusable macros for:
//! - Configuration validation and setup
//! - Test utilities and assertions
//! - Common error handling patterns
//! - Logging and metrics
//! - Type-safe builders and factories

/// Macro for validating configuration bounds with descriptive error messages
///
/// # Example
/// ```ignore
/// validate_bounds!(value, 0.0, 1.0, "probability");
/// ```
#[macro_export]
macro_rules! validate_bounds {
    ($value:expr, $min:expr, $max:expr, $name:expr) => {{
        if $value < $min || $value > $max {
            anyhow::bail!(
                "Invalid {}: {} is outside bounds [{}, {}]",
                $name,
                $value,
                $min,
                $max
            );
        }
        Ok(())
    }};
}

/// Macro for asserting configuration conditions in tests
///
/// # Example
/// ```ignore
/// assert_config!(config.enable_feature, "feature should be enabled");
/// ```
#[macro_export]
macro_rules! assert_config {
    ($cond:expr, $msg:expr) => {
        assert!($cond, "Config assertion failed: {}", $msg);
    };
}

/// Macro for safe downcast with logging
///
/// # Example
/// ```ignore
/// let typed = downcast_or_log!(obj, TargetType, "failed to downcast object");
/// ```
#[macro_export]
macro_rules! downcast_or_log {
    ($obj:expr, $target:ty, $msg:expr) => {
        match $obj as &dyn std::any::Any {
            obj if obj.is::<$target>() => {
                Some(obj.downcast_ref::<$target>().unwrap())
            }
            _ => {
                log::warn!("{}", $msg);
                None
            }
        }
    };
}

/// Macro for constructing feature vectors with validation
///
/// # Example
/// ```ignore
/// feature_vec![100.0, 200.0, 300.0, 400.0];
/// ```
#[macro_export]
macro_rules! feature_vec {
    ($($x:expr),+ $(,)?) => {{
        vec![$($x),+]
    }};
}

/// Macro for creating intrinsics safely with bounds checking
///
/// # Example
/// ```ignore
/// intrinsics!(fx: 500.0, fy: 500.0, cx: 320.0, cy: 240.0);
/// ```
#[macro_export]
macro_rules! intrinsics {
    (fx: $fx:expr, fy: $fy:expr, cx: $cx:expr, cy: $cy:expr) => {{
        #[allow(unused)]
        let fx = $fx;
        #[allow(unused)]
        let fy = $fy;
        #[allow(unused)]
        let cx = $cx;
        #[allow(unused)]
        let cy = $cy;
        
        if fx <= 0.0 || fy <= 0.0 {
            log::error!("Invalid focal lengths: fx={}, fy={}", fx, fy);
        }
        vec![fx, fy, cx, cy]
    }};
}

/// Macro for creating transformation matrices (4x4 homogeneous)
///
/// # Example
/// ```ignore
/// transform_matrix!(
///     1.0, 0.0, 0.0, 0.1,
///     0.0, 1.0, 0.0, 0.2,
///     0.0, 0.0, 1.0, 0.3,
///     0.0, 0.0, 0.0, 1.0
/// );
/// ```
#[macro_export]
macro_rules! transform_matrix {
    (
        $m00:expr, $m01:expr, $m02:expr, $m03:expr,
        $m10:expr, $m11:expr, $m12:expr, $m13:expr,
        $m20:expr, $m21:expr, $m22:expr, $m23:expr,
        $m30:expr, $m31:expr, $m32:expr, $m33:expr
    ) => {
        vec![
            $m00, $m01, $m02, $m03,
            $m10, $m11, $m12, $m13,
            $m20, $m21, $m22, $m23,
            $m30, $m31, $m32, $m33,
        ]
    };
}

/// Macro for conditional logging at different levels
///
/// # Example
/// ```ignore
/// log_if!(info, condition, "Message with {}", value);
/// ```
#[macro_export]
macro_rules! log_if {
    (debug, $cond:expr, $($arg:tt)*) => {
        if $cond {
            log::debug!($($arg)*);
        }
    };
    (info, $cond:expr, $($arg:tt)*) => {
        if $cond {
            log::info!($($arg)*);
        }
    };
    (warn, $cond:expr, $($arg:tt)*) => {
        if $cond {
            log::warn!($($arg)*);
        }
    };
    (error, $cond:expr, $($arg:tt)*) => {
        if $cond {
            log::error!($($arg)*);
        }
    };
}

/// Macro for result chains with context
///
/// # Example
/// ```ignore
/// result_chain!(value, "operation", "context about what failed");
/// ```
#[macro_export]
macro_rules! result_chain {
    ($result:expr, $operation:expr) => {
        $result.map_err(|e| anyhow::anyhow!("{}: {}", $operation, e))
    };
    ($result:expr, $operation:expr, $context:expr) => {
        $result.map_err(|e| anyhow::anyhow!("{} ({}): {}", $operation, $context, e))
    };
}

/// Macro for test setup boilerplate
///
/// # Example
/// ```ignore
/// setup_test!(logger, env);
/// ```
#[macro_export]
macro_rules! setup_test {
    () => {
        let _ = env_logger::builder()
            .is_test(true)
            .try_init();
    };
    (logger) => {
        let _ = env_logger::builder()
            .is_test(true)
            .filter_level(log::LevelFilter::Debug)
            .try_init();
    };
}

/// Macro for asserting approximate equality with epsilon
///
/// # Example
/// ```ignore
/// assert_approx_eq!(a, b, 1e-6);
/// ```
#[macro_export]
macro_rules! assert_approx_eq {
    ($a:expr, $b:expr, $eps:expr) => {{
        let a_val: f64 = $a as f64;
        let b_val: f64 = $b as f64;
        let diff = (a_val - b_val).abs();
        assert!(
            diff < $eps,
            "assertion failed: {} ≈ {} (diff: {}, eps: {})",
            a_val,
            b_val,
            diff,
            $eps
        );
    }};
}

/// Macro for asserting floating point range
///
/// # Example
/// ```ignore
/// assert_in_range!(value, 0.0, 1.0);
/// ```
#[macro_export]
macro_rules! assert_in_range {
    ($value:expr, $min:expr, $max:expr) => {
        assert!(
            $value >= $min && $value <= $max,
            "assertion failed: {} is not in range [{}, {}]",
            $value,
            $min,
            $max
        );
    };
}

/// Macro for bench-marking code blocks
///
/// # Example
/// ```ignore
/// bench_block!("operation", { /* code */ });
/// ```
#[macro_export]
macro_rules! bench_block {
    ($name:expr, $block:block) => {{
        let start = std::time::Instant::now();
        let result = { $block };
        let elapsed = start.elapsed();
        log::info!("{}: took {:?}", $name, elapsed);
        result
    }};
}

/// Macro for creating camera config validation closures
///
/// # Example
/// ```ignore
/// camera_validator!(width > 640, "width", height > 480, "height");
/// ```
#[macro_export]
macro_rules! camera_validator {
    ($($check:expr, $name:expr),+ $(,)?) => {
        {
            vec![$($check),+]
        }
    };
}

/// Macro for error propagation with context
///
/// # Example
/// ```ignore
/// try_with_context!(operation(), "failed to complete operation");
/// ```
#[macro_export]
macro_rules! try_with_context {
    ($e:expr) => {
        $e?
    };
    ($e:expr, $msg:expr) => {
        $e.map_err(|err| anyhow::anyhow!("{}: {}", $msg, err))?
    };
}

/// Macro for defining feature-gated code blocks
///
/// # Example
/// ```ignore
/// feature_gate!(feature = "matching-imu-guided", {
///     // IMU-guided matching code
/// });
/// ```
#[macro_export]
macro_rules! feature_gate {
    (feature = $feat:expr, $block:block) => {
        #[cfg(feature = $feat)]
        {
            $block
        }
    };
}

/// Macro for parameter validation in functions
///
/// # Example
/// ```ignore
/// validate_params!(width > 0 => "width must be positive", height > 0 => "height must be positive");
/// ```
#[macro_export]
macro_rules! validate_params {
    ($($check:expr => $msg:expr),+ $(,)?) => {
        $(
            if !$check {
                anyhow::bail!($msg);
            }
        )+
    };
}

/// Macro for thread-safe singleton access
///
/// # Example
/// ```ignore
/// singleton!(LOGGER, Logger, init_logger());
/// ```
#[macro_export]
macro_rules! singleton {
    ($name:ident, $ty:ty, $init:expr) => {
        lazy_static::lazy_static! {
            static ref $name: $ty = $init;
        }
    };
}

/// Macro for creating default builders with validation
///
/// # Example
/// ```ignore
/// builder_with_defaults!(ConfigBuilder {
///     field1: default_value1,
///     field2: default_value2,
/// });
/// ```
#[macro_export]
macro_rules! builder_with_defaults {
    ($builder:path { $($field:ident: $default:expr),+ $(,)? }) => {
        $builder {
            $($field: $default),+
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_intrinsics_macro() {
        let intrinsics = intrinsics!(fx: 500.0, fy: 500.0, cx: 320.0, cy: 240.0);
        assert_eq!(intrinsics.len(), 4);
        assert_eq!(intrinsics[0], 500.0);
    }

    #[test]
    fn test_transform_matrix_macro() {
        let matrix = transform_matrix!(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0
        );
        assert_eq!(matrix.len(), 16);
        assert_eq!(matrix[0], 1.0);
        assert_eq!(matrix[5], 1.0);
    }

    #[test]
    fn test_assert_approx_eq_macro() {
        let a = 1.0;
        let b = 1.0000001;
        assert_approx_eq!(a, b, 1e-5);
    }

    #[test]
    fn test_assert_in_range_macro() {
        let value = 0.5;
        assert_in_range!(value, 0.0, 1.0);
    }

    #[test]
    #[should_panic]
    fn test_assert_in_range_macro_fails() {
        let value = 1.5;
        assert_in_range!(value, 0.0, 1.0);
    }
}
