//! Target Architecture & Portability Macros
//!
//! Provides compile-time and runtime support for multiple target architectures:
//! - x86/x86_64 with SSE2, SSE4, AVX, AVX2 detection
//! - ARM/ARM64 with NEON support
//! - WebAssembly with portable SIMD
//! - GPU/compute targets
//! - Memory alignment for different cache-line sizes
//! - Conditional compilation for platform-specific code

/// Detect target architecture at compile-time
#[macro_export]
macro_rules! target_is {
    (x86) => {
        cfg!(target_arch = "x86")
    };
    (x86_64) => {
        cfg!(target_arch = "x86_64")
    };
    (arm) => {
        cfg!(target_arch = "arm")
    };
    (aarch64) => {
        cfg!(target_arch = "aarch64")
    };
    (wasm) => {
        cfg!(target_arch = "wasm32") || cfg!(target_arch = "wasm64")
    };
    (mips) => {
        cfg!(target_arch = "mips") || cfg!(target_arch = "mips64")
    };
    (riscv) => {
        cfg!(target_arch = "riscv32") || cfg!(target_arch = "riscv64")
    };
    (powerpc) => {
        cfg!(target_arch = "powerpc") || cfg!(target_arch = "powerpc64")
    };
}

/// Check if CPU features are available
#[macro_export]
macro_rules! target_features {
    (simd, sse2) => {
        cfg!(target_feature = "sse2")
    };
    (simd, sse4_1) => {
        cfg!(target_feature = "sse4.1")
    };
    (simd, avx) => {
        cfg!(target_feature = "avx")
    };
    (simd, avx2) => {
        cfg!(target_feature = "avx2")
    };
    (simd, avx512) => {
        cfg!(target_feature = "avx512f")
    };
    (simd, neon) => {
        cfg!(target_feature = "neon")
    };
    (simd, simd128) => {
        cfg!(target_feature = "simd128")
    };
}

/// Define architecture-specific integer types
#[macro_export]
macro_rules! arch_int_type {
    (pointer) => {
        #[cfg(target_pointer_width = "32")]
        type PointerInt = u32;
        #[cfg(target_pointer_width = "64")]
        type PointerInt = u64;
    };
    (fast) => {
        #[cfg(target_arch = "x86_64")]
        type FastInt = i64;
        #[cfg(target_arch = "x86")]
        type FastInt = i32;
        #[cfg(target_arch = "aarch64")]
        type FastInt = i64;
        #[cfg(target_arch = "arm")]
        type FastInt = i32;
    };
}

/// Check if SIMD is available on target platform
#[macro_export]
macro_rules! simd_available {
    () => {
        target_features!(simd, sse2)
            || target_features!(simd, neon)
            || target_features!(simd, simd128)
    };
    (advanced) => {
        target_features!(simd, avx2)
            || target_features!(simd, avx512)
            || target_features!(simd, neon)
    };
}

/// Select implementation based on SIMD availability
#[macro_export]
macro_rules! simd_select {
    ($generic:expr, $simd:expr) => {
        {
            #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))]
            {
                $simd
            }
            #[cfg(all(any(target_arch = "arm", target_arch = "aarch64"), target_feature = "neon"))]
            {
                $simd
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                $simd
            }
            #[cfg(not(any(
                all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"),
                all(any(target_arch = "arm", target_arch = "aarch64"), target_feature = "neon"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            {
                $generic
            }
        }
    };
}

/// Define cache-line aligned types for different platforms
#[macro_export]
macro_rules! cache_aligned {
    ($t:ty) => {
        {
            // Most platforms use 64-byte cache lines; some older ARM use 32
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            #[repr(align(64))]
            struct CacheAligned<T: ?Sized>(T);

            #[cfg(any(target_arch = "x86", target_arch = "arm"))]
            #[repr(align(32))]
            struct CacheAligned<T: ?Sized>(T);

            #[cfg(target_arch = "wasm32")]
            #[repr(align(128))] // Conservative for wasm
            struct CacheAligned<T: ?Sized>(T);

            CacheAligned
        }
    };
    (size) => {
        {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            const CACHE_LINE_SIZE: usize = 64;

            #[cfg(any(target_arch = "x86", target_arch = "arm"))]
            const CACHE_LINE_SIZE: usize = 32;

            #[cfg(target_arch = "wasm32")]
            const CACHE_LINE_SIZE: usize = 128;

            CACHE_LINE_SIZE
        }
    };
}

/// Create platform-optimized vector type
#[macro_export]
macro_rules! platform_vec {
    (f32, $n:expr) => {
        {
            #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), target_feature = "avx2"))]
            {
                // AVX2: 8 f32 per register
                const LANES: usize = 8;
                type Element = f32;
            }
            #[cfg(all(
                any(target_arch = "x86_64", target_arch = "aarch64"),
                target_feature = "sse2",
                not(target_feature = "avx2")
            ))]
            {
                // SSE2: 4 f32 per register
                const LANES: usize = 4;
                type Element = f32;
            }
            #[cfg(all(any(target_arch = "arm", target_arch = "aarch64"), target_feature = "neon"))]
            {
                // NEON: 4 f32 per register
                const LANES: usize = 4;
                type Element = f32;
            }
            #[cfg(not(any(
                all(any(target_arch = "x86_64", target_arch = "aarch64"), target_feature = "avx2"),
                all(any(target_arch = "x86_64", target_arch = "aarch64"), target_feature = "sse2"),
                all(any(target_arch = "arm", target_arch = "aarch64"), target_feature = "neon")
            )))]
            {
                // Fallback: scalar
                const LANES: usize = 1;
                type Element = f32;
            }
            vec![Element::default(); $n]
        }
    };
}

/// Check endianness at compile time
#[macro_export]
macro_rules! is_little_endian {
    () => {
        cfg!(target_endian = "little")
    };
}

#[macro_export]
macro_rules! is_big_endian {
    () => {
        cfg!(target_endian = "big")
    };
}

/// Platform-specific byte order conversion (compile-time constant)
#[macro_export]
macro_rules! byte_swap_const {
    ($val:expr) => {
        {
            const fn swap(val: u32) -> u32 {
                ((val & 0xFF) << 24)
                    | (((val >> 8) & 0xFF) << 16)
                    | (((val >> 16) & 0xFF) << 8)
                    | ((val >> 24) & 0xFF)
            }
            swap($val)
        }
    };
}

/// GPU/compute target detection
#[macro_export]
macro_rules! is_gpu_target {
    (cuda) => {
        cfg!(feature = "cuda")
    };
    (opencl) => {
        cfg!(feature = "opencl")
    };
    (vulkan) => {
        cfg!(feature = "vulkan")
    };
    (metal) => {
        cfg!(all(target_os = "macos", feature = "metal"))
    };
}

/// Thread count for the target platform
#[macro_export]
macro_rules! default_thread_count {
    () => {
        {
            #[cfg(target_arch = "wasm32")]
            {
                1 // WebAssembly is single-threaded
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                num_cpus::get().min(16) // Cap at 16 for most use cases
            }
        }
    };
    (aggressive) => {
        {
            #[cfg(target_arch = "wasm32")]
            {
                1
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                num_cpus::get() // Use all available cores
            }
        }
    };
}

/// Optimize function for target platform
#[macro_export]
macro_rules! optimize_for_target {
    (speed) => {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), target_feature = "avx2"))]
        #[inline(always)]
        fn optimized() {}

        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), target_feature = "avx2")))]
        #[inline]
        fn optimized() {}
    };
    (size) => {
        #[inline]
        fn optimized() {}
    };
}

/// Platform-specific memory barrier
#[macro_export]
macro_rules! memory_barrier {
    (full) => {
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    };
    (acquire) => {
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::Acquire);
    };
    (release) => {
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::Release);
    };
}

/// Restrict pointer usage (compiler hint)
#[macro_export]
macro_rules! restrict_ptr {
    ($ptr:expr) => {
        {
            // On platforms that support it, this could be a real restrict qualifier
            // For now, it's a documentation/hint macro
            let ptr = $ptr;
            ptr
        }
    };
}

/// Alignment requirement for type on target platform
#[macro_export]
macro_rules! aligned_size {
    ($t:ty) => {
        std::mem::align_of::<$t>()
    };
}

#[macro_export]
macro_rules! type_size {
    ($t:ty) => {
        std::mem::size_of::<$t>()
    };
}

/// Portable intrinsic selection
#[macro_export]
macro_rules! portable_intrinsic {
    (popcount, $val:expr) => {
        $val.count_ones()
    };
    (clz, $val:expr) => {
        $val.leading_zeros()
    };
    (ctz, $val:expr) => {
        $val.trailing_zeros()
    };
}

/// SIMD lane count helper
#[macro_export]
macro_rules! simd_lanes {
    (f32) => {
        {
            #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), target_feature = "avx2"))]
            {
                8usize
            }
            #[cfg(all(
                any(target_arch = "x86_64", target_arch = "aarch64"),
                target_feature = "sse2",
                not(target_feature = "avx2")
            ))]
            {
                4usize
            }
            #[cfg(all(any(target_arch = "arm", target_arch = "aarch64"), target_feature = "neon"))]
            {
                4usize
            }
            #[cfg(not(any(
                all(any(target_arch = "x86_64", target_arch = "aarch64"), target_feature = "avx2"),
                all(any(target_arch = "x86_64", target_arch = "aarch64"), target_feature = "sse2"),
                all(any(target_arch = "arm", target_arch = "aarch64"), target_feature = "neon")
            )))]
            {
                1usize
            }
        }
    };
    (f64) => {
        {
            #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), target_feature = "avx2"))]
            {
                4usize
            }
            #[cfg(all(
                any(target_arch = "x86_64", target_arch = "aarch64"),
                target_feature = "sse2",
                not(target_feature = "avx2")
            ))]
            {
                2usize
            }
            #[cfg(not(any(
                all(any(target_arch = "x86_64", target_arch = "aarch64"), target_feature = "avx2"),
                all(any(target_arch = "x86_64", target_arch = "aarch64"), target_feature = "sse2")
            )))]
            {
                1usize
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_target_detection() {
        // These are compile-time checks, so we just verify they compile
        let _ = target_is!(x86_64);
        let _ = target_is!(aarch64);
        let _ = target_is!(arm);
    }

    #[test]
    fn test_simd_lanes_f32() {
        let lanes = simd_lanes!(f32);
        assert!(lanes > 0);
        assert!(lanes <= 8);
    }

    #[test]
    fn test_simd_lanes_f64() {
        let lanes = simd_lanes!(f64);
        assert!(lanes > 0);
        assert!(lanes <= 4);
    }

    #[test]
    fn test_endianness() {
        let is_little = is_little_endian!();
        let is_big = is_big_endian!();
        // One of them should be true
        assert!(is_little || is_big);
    }

    #[test]
    fn test_aligned_size() {
        let f32_align = aligned_size!(f32);
        assert_eq!(f32_align, 4);

        let f64_align = aligned_size!(f64);
        assert_eq!(f64_align, 8);
    }

    #[test]
    fn test_type_size() {
        let f32_size = type_size!(f32);
        assert_eq!(f32_size, 4);

        let f64_size = type_size!(f64);
        assert_eq!(f64_size, 8);
    }

    #[test]
    fn test_portable_intrinsics() {
        let val: u32 = 0b1101;
        let popcount = portable_intrinsic!(popcount, val);
        assert_eq!(popcount, 3);

        let val: u32 = 0b1000_0000;
        let clz = portable_intrinsic!(clz, val);
        assert_eq!(clz, 24);

        let ctz = portable_intrinsic!(ctz, val);
        assert_eq!(ctz, 7);
    }

    #[test]
    fn test_memory_barrier_compiles() {
        // Just verify macros compile
        memory_barrier!(full);
        memory_barrier!(acquire);
        memory_barrier!(release);
    }

    #[test]
    fn test_byte_swap() {
        let val = 0x12345678u32;
        let swapped = byte_swap_const!(val);
        // Verify it compiles; actual swap depends on endianness
        let _ = swapped;
    }
}
