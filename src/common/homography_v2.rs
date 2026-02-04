use apex_solver::manifold::{so3, se3};
use faer::traits::math_utils::sqrt;
use nalgebra as na;
use na::{DVector, DMatrix, Vector2, Vector3, Matrix3};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand::rngs::StdRng;

use homography::{HomographyComputation};
use homography::geo::{Point, Line};

pub struct HomographyDecomposition {
    t: na::Vector3<f64>,

    R: na::Matrix3<f64>,

    d: f64,

    n: na::Vector3<f64>,

    T: se3::SE3,
    score: u32,
}

pub struct Homography {
    tresh: f64,
    error_multiplier2: f64,
    fts_c1: Vec<na::Vector2<f64>>,
    fts_c2: Vec<na::Vector2<f64>>,
    pub inliers: Vec<bool>,
    T_c2_from_c1: se3::SE3,
    H_c2_from_c1: na::Matrix3<f64>,
    decompositions: Vec<HomographyDecomposition>,
}

impl Homography {
    pub fn new(
        tresh: f64,
        error_multiplier2: f64,
        fts_c1: Vec<na::Vector2<f64>>,
        fts_c2: Vec<na::Vector2<f64>>,
    ) -> Self {
        Self {
            tresh,
            error_multiplier2,
            fts_c1,
            fts_c2,
            inliers: Vec::new(),
            T_c2_from_c1: se3::SE3::identity(),
            H_c2_from_c1: na::Matrix3::<f64>::identity(),
            decompositions: Vec::new(),
        }
    }

    pub fn get_homography(&self) -> na::Matrix3<f64> {
        self.H_c2_from_c1.clone()
    }

    /// Calculate homography from plane parameters 
    /// # Arguments
    /// * `n_c1` - normal vector of the plane in camera 1 frame
    /// * `xyz_c1` - a point on the plane in camera 1 frame
    pub fn calc_from_plane_params(&mut self, n_c1: na::Vector3<f64>, xyz_c1: na::Vector3<f64>) {
        let d = n_c1.dot(&xyz_c1);

        self.H_c2_from_c1 = self.T_c2_from_c1.rotation_so3().rotation_matrix()
            + self.T_c2_from_c1.translation() * n_c1.transpose() / d;
    }

    pub fn calc_from_matches(&mut self) {
        let mut homography_computation = HomographyComputation::new();
        for i in 0..self.fts_c1.len() {
            let p1 = Point::new(self.fts_c1[i][0], self.fts_c1[i][1]);
            let p2 = Point::new(self.fts_c2[i][0], self.fts_c2[i][1]);
            homography_computation.add_point_correspondence(p1, p2);
        }
        let restrictions = homography_computation.get_restrictions();
        let result = restrictions.compute();
        self.H_c2_from_c1 = result.matrix;
    }

    pub fn compute_matches_inliers(&mut self) -> usize {
        let mut n_inliers = 0;
        self.inliers.resize(self.fts_c1.len(), false);

        for i in 0..self.fts_c1.len() {
            let pts = &self.fts_c1[i];
            let unprojected = self.unproject2d(pts);
            let transformed = self.H_c2_from_c1 * unprojected;
            let projected = self.project2d(&transformed);
            
            let err = self.fts_c2[i] - projected;
            let err_px = self.error_multiplier2 * err.norm();

            self.inliers[i] = err_px < self.tresh;
            n_inliers += self.inliers[i] as usize;
            }

        n_inliers
    }

    pub fn compute_se3_from_matches_inliers(&mut self) -> Result<bool, std::io::Error> {
        self.calc_from_matches();
        self.decompose()?;
        self.compute_matches_inliers();
        self.find_best_decomposition()?;
        self.T_c2_from_c1 = self.decompositions[0].T.clone();

        return Ok(true)
    }

    pub fn decompose(&mut self) -> Result<&Vec<HomographyDecomposition>, std::io::Error> {
        self.decompositions = Vec::new();

        let svd = na::SVD::new(self.H_c2_from_c1.clone(), true, true);

        let singular_values = svd.singular_values;

        let d1 = singular_values[0].abs();
        let d2 = singular_values[1].abs();
        let d3 = singular_values[2].abs();

        let U = svd.u.unwrap();
        let V_t = svd.v_t.unwrap();

        let s = if (U.determinant() * V_t.determinant()) < 0.0 { -1.0 } else { 1.0 };

        let d_prime_pm = d2;
    
        
        if d1 != d2 && d2 != d3 {
            // General case: 4 solutions
            
        } else if d1 == d2 && d2 != d3 {
            // Special case: 2 solutions
            return Err(std::io::Error::new(std::io::ErrorKind::Other, "FATAL Homography Initialization:
                 This motion case is not implemented or is degenerate. Try again."));
        } else if d1 != d2 && d2 == d3 {
            // Special case: 2 solutions
            return Err(std::io::Error::new(std::io::ErrorKind::Other, "FATAL Homography Initialization:
                 This motion case is not implemented or is degenerate. Try again."));
        } else {
            // Degenerate case: infinite solutions
            return Err(std::io::Error::new(std::io::ErrorKind::Other, "Degenerate case in homography decomposition"));
        }

        let x1_pm = sqrt(&((d1*d1 - d2*d2) / (d1*d1 - d3*d3)));
        let x2 = 0.0;
        let x3_pm = sqrt(&((d2*d2 - d3*d3) / (d1*d1 - d3*d3)));

        let e1 = na::Vector4::new(1.0, -1.0, 1.0, -1.0);
        let e3 = na::Vector4::new(1.0, 1.0, -1.0, -1.0);

        let mut np = na::Vector3::zeros();
        // let mut decomp = HomographyDecomposition {
        //     t: na::Vector3::zeros(),
        //     R: na::Matrix3::identity(),
        //     d: s * -d_prime_pm,
        //     n: na::Vector3::zeros(),
        //     T: se3::SE3::identity(),
        //     score: 0,
        // };

        for signs in 0..4 {
            let mut decomp = HomographyDecomposition {
                t: na::Vector3::zeros(),
                R: na::Matrix3::identity(),
                d: s * -d_prime_pm,
                n: na::Vector3::zeros(),
                T: se3::SE3::identity(),
                score: 0,
            };
            decomp.R = -1.0 * na::Matrix3::identity();
            let d_sin_phi = (d1 + d3) * x1_pm * x3_pm * e1[signs] * e3[signs] / d2;
            let d_cos_phi = (d3 * x1_pm * x1_pm - d1 * x3_pm * x3_pm) / d2; 
            decomp.R[(0,0)] = d_cos_phi;
            decomp.R[(0,2)] = d_sin_phi;
            decomp.R[(2,0)] = d_sin_phi;
            decomp.R[(2,2)] = -d_cos_phi;

            decomp.t[0] = x1_pm * e1[signs];
            decomp.t[1] = 0.0;
            decomp.t[2] = x3_pm * e3[signs];

            np[0] = x1_pm * e1[signs];
            np[1] = x2;
            np[2] = x3_pm * e3[signs];
            decomp.n = V_t.transpose() * np;

            self.decompositions.push(decomp);
        }

        for i in 0..self.decompositions.len() {
            let t = U * self.decompositions[i].t;
            let R = s * U * self.decompositions[i].R * V_t;
            let quaternion = na::UnitQuaternion::from_matrix(&R);
            let T = se3::SE3::new(t, quaternion);
            self.decompositions[i].T = T;
        }

        
        Ok(&self.decompositions)
    }

    pub fn find_best_decomposition(&mut self) -> Result<&HomographyDecomposition, std::io::Error> {
        // TODO implement this function
        if (self.decompositions.len() == 0) {
            return Err(std::io::Error::new(std::io::ErrorKind::Other, "Not enough decompositions available"));
        }
        for i in 0..self.decompositions.len() {
            self.decompositions[i].score = 0;
            // TODO compute score based on inliers
        }

        Ok(&self.decompositions[0])
    }

    fn project2d(&self, v: &na::Vector3<f64>) -> na::Vector2<f64> {
        let _x = v[0] / v[2];
        let _y = v[1] / v[2];
        na::Vector2::new(_x, _y)
    }

    fn unproject2d(&self, v: &na::Vector2<f64>) -> na::Vector3<f64> {
        na::Vector3::new(v[0], v[1], 1.0)
    }

}