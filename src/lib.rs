#[macro_use]
pub mod macros;

#[macro_use]
pub mod config_macros;

#[macro_use]
pub mod test_macros;

#[macro_use]
pub mod type_macros;

#[macro_use]
pub mod target_macros;

#[macro_use]
pub mod nalgebra_macros;

#[macro_use]
pub mod parallel_macros;

pub mod datasets;
pub mod estimator;
pub mod evaluation;
pub mod feature_tracker;
pub mod optimization;
pub mod types;
pub mod viewers;

// Re-export commonly used types for convenience
pub use datasets::config::Config;
pub use datasets::euroc_player::EurocPlayer;
pub use datasets::fourseasons_player::FourSeasonsPlayer;
pub use datasets::tum_vi_player::TUMVIPlayer;
pub use datasets::{PlayerConfig, PlayerResult};
pub use evaluation::{
    calculate_ate, calculate_rpe, EstimatedTrajectory, GroundTruthPose, GroundTruthTrajectory,
    TrajectoryEvaluation,
};
