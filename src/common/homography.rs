// use apex_solver::manifold::se3;
// use nalgebra as na;
// use na::{DVector, DMatrix, Vector2, Vector3, Matrix3};
// use rand::seq::SliceRandom;
// use rand::SeedableRng;
// use rand::rngs::StdRng;

// pub struct HomographyDecomposition {
//     t: na::Vector3<f64>,

//     R: na::Matrix3<f64>,

//     d: f64,

//     n: na::Vector3<f64>,

//     T: se3::SE3,
//     score: u32,
// }

// pub struct Homography {
//     tresh: f64,
//     error_multiplier2: f64,
//     fts_c1: Vec<na::Vector2<f64>>,
//     fts_c2: Vec<na::Vector2<f64>>,
//     inliers: Vec<bool>,
//     T_c2_from_c1: se3::SE3,
//     H_c2_from_c1: na::Matrix3<f64>,
//     decompositions: Vec<HomographyDecomposition>,
// }

// impl Homography {
//     pub fn new(
//         tresh: f64,
//         error_multiplier2: f64,
//         fts_c1: Vec<na::Vector2<f64>>,
//         fts_c2: Vec<na::Vector2<f64>>,
//     ) -> Self {
//         Self {
//             tresh,
//             error_multiplier2,
//             fts_c1,
//             fts_c2,
//             inliers: Vec::new(),
//             T_c2_from_c1: se3::SE3::identity(),
//             H_c2_from_c1: na::Matrix3::<f64>::identity(),
//             decompositions: Vec::new(),
//         }
//     }

//     /// Calculate homography from plane parameters 
//     /// # Arguments
//     /// * `n_c1` - normal vector of the plane in camera 1 frame
//     /// * `xyz_c1` - a point on the plane in camera 1 frame
//     pub fn calc_from_plane_params(&mut self, n_c1: na::Vector3<f64>, xyz_c1: na::Vector3<f64>) {
//         let d = n_c1.dot(&xyz_c1);

//         self.H_c2_from_c1 = self.T_c2_from_c1.rotation_so3().rotation_matrix()
//             + self.T_c2_from_c1.translation() * n_c1.transpose() / d;
//     }

//     pub fn calc_from_matches(&mut self, points1: &Vec<na::Vector2<f64>>, points2: &Vec<na::Vector2<f64>>) {
//         if let Some((H, inliers)) = find_homography_ransac(points1, points2, 3.0, 2000, 0.999) {
//             self.H_c2_from_c1 = H;
//             self.inliers = inliers;
//         }
//     }

//     pub fn compute_matches_inliers(&mut self) -> usize {
//         let mut n_inliers = 0;

//         for i in 0..self.fts_c1.len() {
//             let pts = &self.fts_c1[i];
//             let unprojected = self.unproject2d(pts);
//             let transformed = self.H_c2_from_c1 * unprojected;
//             let projected = self.project2d(&transformed);
            
//             let err = self.fts_c2[i] - projected;
//             let err_px = self.error_multiplier2 * err.norm();

//             self.inliers[i] = err_px < self.tresh;
//             n_inliers += self.inliers[i] as usize;
//             }

//         n_inliers
//     }

//     pub fn compute_se3_from_matches_inliers(&mut self) -> Result<bool, std::io::Error> {
//         self.calc_from_matches(&self.fts_c1, &self.fts_c2);
//         let res = self.decompose()?;
//         self.compute_matches_inliers();
//         self.find_best_decomposition();
//         self.T_c2_from_c1 = self.decompositions[0].T;

//         return Ok(true)
//     }

//     pub fn decompose(&self) -> Result<&Vec<HomographyDecomposition>, std::io::Error> {
//         self.decompositions = Vec::new();

//         let svd = na::SVD::new(self.H_c2_from_c1.clone(), true, true);

//         let singular_values = svd.singular_values;

//         let d1 = singular_values[0].abs();
//         let d2 = singular_values[1].abs();
//         let d3 = singular_values[2].abs();

        
//         Ok(&self.decompositions)
//     }

//     pub fn find_best_decomposition(&self) -> &HomographyDecomposition {
//         // TODO implement this function
//         &self.decompositions[0]
//     }

//     fn project2d(&self, v: &na::Vector3<f64>) -> na::Vector2<f64> {
//         let _x = v[0] / v[2];
//         let _y = v[1] / v[2];
//         na::Vector2::new(_x, _y)
//     }

//     fn unproject2d(&self, v: &na::Vector2<f64>) -> na::Vector3<f64> {
//         na::Vector3::new(v[0], v[1], 1.0)
//     }

// }

// /// Homography estimation method
// #[derive(Debug, Clone, Copy, PartialEq, Eq)]
// pub enum HomographyMethod {
//     /// All points method (direct DLT)
//     AllPoints,
//     /// RANSAC robust estimation
//     RANSAC,
//     /// Least-Median robust estimation
//     LMEDS,
//     /// RHO robust estimation
//     RHO,
// }

// /// Find homography matrix from point correspondences
// ///
// /// # Arguments
// /// * `points1` - Source points (normalized camera coordinates)
// /// * `points2` - Destination points (normalized camera coordinates)
// /// * `method` - Estimation method
// /// * `ransac_reproj_threshold` - RANSAC reprojection threshold (default: 3.0)
// /// * `max_iters` - Maximum RANSAC iterations (default: 2000)
// /// * `confidence` - RANSAC confidence (default: 0.999)
// ///
// /// # Returns
// /// * `Option<(Matrix3<f64>, Vec<bool>)>` - Homography matrix and inlier mask
// pub fn find_homography(
//     points1: &[Vector2<f64>],
//     points2: &[Vector2<f64>],
//     method: HomographyMethod,
//     ransac_reproj_threshold: f64,
//     max_iters: usize,
//     confidence: f64,
// ) -> Option<(Matrix3<f64>, Vec<bool>)> {
//     let npoints = points1.len();
    
//     // Validate input
//     if npoints != points2.len() {
//         eprintln!("Point sets must have same length");
//         return None;
//     }
    
//     if npoints < 4 {
//         eprintln!("Need at least 4 point correspondences to calculate homography");
//         return None;
//     }
    
//     let ransac_threshold = if ransac_reproj_threshold <= 0.0 {
//         3.0
//     } else {
//         ransac_reproj_threshold
//     };
    
//     match method {
//         HomographyMethod::AllPoints => {
//             // Direct DLT solution
//             if let Some(H) = compute_homography_dlt(points1, points2) {
//                 let mask = vec![true; npoints];
//                 Some((H, mask))
//             } else {
//                 None
//             }
//         }
//         HomographyMethod::RANSAC => {
//             find_homography_ransac(points1, points2, ransac_threshold, max_iters, confidence)
//         }
//         HomographyMethod::LMEDS => {
//             find_homography_lmeds(points1, points2, max_iters, confidence)
//         }
//         HomographyMethod::RHO => {
//             // RHO is more complex, fallback to RANSAC for now
//             eprintln!("RHO method not yet implemented, using RANSAC");
//             find_homography_ransac(points1, points2, ransac_threshold, max_iters, confidence)
//         }
//     }
// }

// /// Convenience function for RANSAC homography estimation
// pub fn find_homography_ransac(
//     points1: &[Vector2<f64>],
//     points2: &[Vector2<f64>],
//     ransac_reproj_threshold: f64,
//     max_iters: usize,
//     confidence: f64,
// ) -> Option<(Matrix3<f64>, Vec<bool>)> {
//     let npoints = points1.len();
    
//     if npoints < 4 {
//         return None;
//     }
    
//     // If we have exactly 4 points, just solve directly
//     if npoints == 4 {
//         if let Some(H) = compute_homography_dlt(points1, points2) {
//             return Some((H, vec![true; 4]));
//         }
//         return None;
//     }
    
//     let mut rng = StdRng::seed_from_u64(42);
//     let mut best_H: Option<Matrix3<f64>> = None;
//     let mut best_inliers = Vec::new();
//     let mut best_inlier_count = 0;
    
//     let threshold_sqr = ransac_reproj_threshold * ransac_reproj_threshold;
    
//     // RANSAC loop
//     let mut iters = 0;
//     let mut adaptive_max_iters = max_iters;
    
//     while iters < adaptive_max_iters {
//         // 1. Select 4 random points
//         let indices: Vec<usize> = (0..npoints).collect();
//         let sample_indices: Vec<usize> = indices
//             .choose_multiple(&mut rng, 4)
//             .copied()
//             .collect();
        
//         let sample_src: Vec<Vector2<f64>> = sample_indices.iter().map(|&i| points1[i]).collect();
//         let sample_dst: Vec<Vector2<f64>> = sample_indices.iter().map(|&i| points2[i]).collect();
        
//         // 2. Compute homography from 4-point sample
//         if let Some(H) = compute_homography_dlt(&sample_src, &sample_dst) {
//             // 3. Count inliers
//             let mut inliers = vec![false; npoints];
//             let mut inlier_count = 0;
            
//             for i in 0..npoints {
//                 let error_sqr = compute_reprojection_error_sqr(&H, &points1[i], &points2[i]);
//                 if error_sqr <= threshold_sqr {
//                     inliers[i] = true;
//                     inlier_count += 1;
//                 }
//             }
            
//             // 4. Update best model
//             if inlier_count > best_inlier_count {
//                 best_H = Some(H);
//                 best_inliers = inliers;
//                 best_inlier_count = inlier_count;
                
//                 // Update adaptive iteration count
//                 if inlier_count > 0 {
//                     let inlier_ratio = inlier_count as f64 / npoints as f64;
//                     let num_samples = 4.0;
//                     let prob_all_inliers = inlier_ratio.powf(num_samples);
                    
//                     if prob_all_inliers > 1e-10 {
//                         let num_iters_f = (1.0 - confidence).ln() / (1.0 - prob_all_inliers).ln();
//                         adaptive_max_iters = num_iters_f.ceil() as usize;
//                         adaptive_max_iters = adaptive_max_iters.min(max_iters);
//                     }
//                 }
//             }
//         }
        
//         iters += 1;
//     }
    
//     // Refine with all inliers
//     if let Some(H) = best_H {
//         if best_inlier_count >= 4 {
//             let inlier_src: Vec<Vector2<f64>> = best_inliers
//                 .iter()
//                 .enumerate()
//                 .filter(|(_, &is_inlier)| is_inlier)
//                 .map(|(i, _)| points1[i])
//                 .collect();
            
//             let inlier_dst: Vec<Vector2<f64>> = best_inliers
//                 .iter()
//                 .enumerate()
//                 .filter(|(_, &is_inlier)| is_inlier)
//                 .map(|(i, _)| points2[i])
//                 .collect();
            
//             // Recompute homography with all inliers
//             if let Some(H_refined) = compute_homography_dlt(&inlier_src, &inlier_dst) {
//                 // Optionally run non-linear refinement (Levenberg-Marquardt)
//                 let H_final = refine_homography_lm(&H_refined, &inlier_src, &inlier_dst, 10);
                
//                 // Recompute inliers with refined homography
//                 let mut final_inliers = vec![false; npoints];
//                 for i in 0..npoints {
//                     let error_sqr = compute_reprojection_error_sqr(&H_final, &points1[i], &points2[i]);
//                     final_inliers[i] = error_sqr <= threshold_sqr;
//                 }
                
//                 return Some((H_final, final_inliers));
//             }
//         }
        
//         Some((H, best_inliers))
//     } else {
//         None
//     }
// }

// /// Find homography using Least Median of Squares (LMedS)
// pub fn find_homography_lmeds(
//     points1: &[Vector2<f64>],
//     points2: &[Vector2<f64>],
//     max_iters: usize,
//     _confidence: f64,
// ) -> Option<(Matrix3<f64>, Vec<bool>)> {
//     let npoints = points1.len();
    
//     if npoints < 4 {
//         return None;
//     }
    
//     let mut rng = StdRng::seed_from_u64(42);
//     let mut best_H: Option<Matrix3<f64>> = None;
//     let mut best_median_error = f64::INFINITY;
    
//     for _ in 0..max_iters {
//         // Select 4 random points
//         let indices: Vec<usize> = (0..npoints).collect();
//         let sample_indices: Vec<usize> = indices
//             .choose_multiple(&mut rng, 4)
//             .copied()
//             .collect();
        
//         let sample_src: Vec<Vector2<f64>> = sample_indices.iter().map(|&i| points1[i]).collect();
//         let sample_dst: Vec<Vector2<f64>> = sample_indices.iter().map(|&i| points2[i]).collect();
        
//         if let Some(H) = compute_homography_dlt(&sample_src, &sample_dst) {
//             // Compute all errors
//             let mut errors: Vec<f64> = (0..npoints)
//                 .map(|i| compute_reprojection_error_sqr(&H, &points1[i], &points2[i]))
//                 .collect();
            
//             // Find median error
//             errors.sort_by(|a, b| a.partial_cmp(b).unwrap());
//             let median_error = errors[npoints / 2];
            
//             if median_error < best_median_error {
//                 best_median_error = median_error;
//                 best_H = Some(H);
//             }
//         }
//     }
    
//     if let Some(H) = best_H {
//         // Compute adaptive threshold based on median
//         let sigma = (1.4826 * (1.0 + 5.0 / (npoints as f64 - 4.0))) * best_median_error.sqrt();
//         let threshold_sqr = (2.5 * sigma).powi(2);
        
//         let inliers: Vec<bool> = (0..npoints)
//             .map(|i| compute_reprojection_error_sqr(&H, &points1[i], &points2[i]) <= threshold_sqr)
//             .collect();
        
//         Some((H, inliers))
//     } else {
//         None
//     }
// }

// /// Compute homography using Direct Linear Transform (DLT)
// /// Requires at least 4 point correspondences
// pub fn compute_homography_dlt(
//     src: &[Vector2<f64>],
//     dst: &[Vector2<f64>],
// ) -> Option<Matrix3<f64>> {
//     let n = src.len();
    
//     if n < 4 || n != dst.len() {
//         return None;
//     }
    
//     // Normalize points for numerical stability
//     let (src_norm, T_src) = normalize_points(src);
//     let (dst_norm, T_dst) = normalize_points(dst);
    
//     // Build matrix A for DLT: A * h = 0
//     // Each point correspondence gives 2 equations
//     let mut A = DMatrix::<f64>::zeros(2 * n, 9);
    
//     for i in 0..n {
//         let x1 = src_norm[i].x;
//         let y1 = src_norm[i].y;
//         let x2 = dst_norm[i].x;
//         let y2 = dst_norm[i].y;
        
//         // First equation: -x1, -y1, -1, 0, 0, 0, x2*x1, x2*y1, x2
//         A[(2 * i, 0)] = -x1;
//         A[(2 * i, 1)] = -y1;
//         A[(2 * i, 2)] = -1.0;
//         A[(2 * i, 3)] = 0.0;
//         A[(2 * i, 4)] = 0.0;
//         A[(2 * i, 5)] = 0.0;
//         A[(2 * i, 6)] = x2 * x1;
//         A[(2 * i, 7)] = x2 * y1;
//         A[(2 * i, 8)] = x2;
        
//         // Second equation: 0, 0, 0, -x1, -y1, -1, y2*x1, y2*y1, y2
//         A[(2 * i + 1, 0)] = 0.0;
//         A[(2 * i + 1, 1)] = 0.0;
//         A[(2 * i + 1, 2)] = 0.0;
//         A[(2 * i + 1, 3)] = -x1;
//         A[(2 * i + 1, 4)] = -y1;
//         A[(2 * i + 1, 5)] = -1.0;
//         A[(2 * i + 1, 6)] = y2 * x1;
//         A[(2 * i + 1, 7)] = y2 * y1;
//         A[(2 * i + 1, 8)] = y2;
//     }
    
//     // Solve using SVD: A = U * S * V^T
//     // Solution is the last column of V (corresponds to smallest singular value)
//     let svd = A.svd(true, true);
    
//     if let Some(v_t) = svd.v_t {
//         // Last row of V^T is the solution
//         let h = v_t.row(8);
        
//         // Reshape into 3x3 matrix
//         let H_norm = Matrix3::new(
//             h[0], h[1], h[2],
//             h[3], h[4], h[5],
//             h[6], h[7], h[8],
//         );
        
//         // Denormalize: H = T_dst^-1 * H_norm * T_src
//         let T_dst_inv = T_dst.try_inverse()?;
//         let H = T_dst_inv * H_norm * T_src;
        
//         // Normalize so that H[2,2] = 1
//         let scale = H[(2, 2)];
//         if scale.abs() < 1e-8 {
//             return None;
//         }
        
//         Some(H / scale)
//     } else {
//         None
//     }
// }

// /// Normalize points for numerical stability in DLT
// /// Returns normalized points and transformation matrix T
// fn normalize_points(points: &[Vector2<f64>]) -> (Vec<Vector2<f64>>, Matrix3<f64>) {
//     let n = points.len() as f64;
    
//     // Compute centroid
//     let mut cx = 0.0;
//     let mut cy = 0.0;
//     for p in points {
//         cx += p.x;
//         cy += p.y;
//     }
//     cx /= n;
//     cy /= n;
    
//     // Compute average distance from centroid
//     let mut avg_dist = 0.0;
//     for p in points {
//         let dx = p.x - cx;
//         let dy = p.y - cy;
//         avg_dist += (dx * dx + dy * dy).sqrt();
//     }
//     avg_dist /= n;
    
//     // Scale factor: normalized points should have average distance sqrt(2) from origin
//     let scale = if avg_dist > 1e-8 {
//         std::f64::consts::SQRT_2 / avg_dist
//     } else {
//         1.0
//     };
    
//     // Transformation matrix
//     let T = Matrix3::new(
//         scale, 0.0,   -scale * cx,
//         0.0,   scale, -scale * cy,
//         0.0,   0.0,   1.0,
//     );
    
//     // Apply transformation
//     let normalized: Vec<Vector2<f64>> = points
//         .iter()
//         .map(|p| {
//             let x = scale * (p.x - cx);
//             let y = scale * (p.y - cy);
//             Vector2::new(x, y)
//         })
//         .collect();
    
//     (normalized, T)
// }

// /// Compute squared reprojection error for a point correspondence
// fn compute_reprojection_error_sqr(
//     H: &Matrix3<f64>,
//     src: &Vector2<f64>,
//     dst: &Vector2<f64>,
// ) -> f64 {
//     // Transform source point: p' = H * p (in homogeneous coordinates)
//     let x = H[(0, 0)] * src.x + H[(0, 1)] * src.y + H[(0, 2)];
//     let y = H[(1, 0)] * src.x + H[(1, 1)] * src.y + H[(1, 2)];
//     let w = H[(2, 0)] * src.x + H[(2, 1)] * src.y + H[(2, 2)];
    
//     if w.abs() < 1e-8 {
//         return f64::INFINITY;
//     }
    
//     let x_proj = x / w;
//     let y_proj = y / w;
    
//     // Squared Euclidean distance
//     let dx = x_proj - dst.x;
//     let dy = y_proj - dst.y;
//     dx * dx + dy * dy
// }

// /// Refine homography using Levenberg-Marquardt optimization
// /// This minimizes the reprojection error over all inlier points
// fn refine_homography_lm(
//     H_init: &Matrix3<f64>,
//     src: &[Vector2<f64>],
//     dst: &[Vector2<f64>],
//     max_iters: usize,
// ) -> Matrix3<f64> {
//     let n = src.len();
    
//     if n < 4 {
//         return *H_init;
//     }
    
//     // Parameterize H as 8-vector (9 DOF with scale constraint)
//     // h = [h00, h01, h02, h10, h11, h12, h20, h21] with h22 = 1
//     let mut h = DVector::<f64>::from_vec(vec![
//         H_init[(0, 0)], H_init[(0, 1)], H_init[(0, 2)],
//         H_init[(1, 0)], H_init[(1, 1)], H_init[(1, 2)],
//         H_init[(2, 0)], H_init[(2, 1)],
//     ]);
    
//     let lambda_init = 0.01;
//     let mut lambda = lambda_init;
//     let lambda_factor = 10.0;
    
//     let mut prev_error = compute_total_error(&h, src, dst);
    
//     for _iter in 0..max_iters {
//         // Build Jacobian and residual
//         let mut JtJ = DMatrix::<f64>::zeros(8, 8);
//         let mut Jtr = DVector::<f64>::zeros(8);
        
//         for i in 0..n {
//             let (r, J) = compute_residual_and_jacobian(&h, &src[i], &dst[i]);
            
//             // J^T * J and J^T * r
//             JtJ += &J.transpose() * &J;
//             Jtr += J.transpose() * r;
//         }
        
//         // Add damping: (J^T * J + lambda * diag(J^T * J)) * delta = -J^T * r
//         let mut A = JtJ.clone();
//         for i in 0..8 {
//             A[(i, i)] += lambda * JtJ[(i, i)].max(1e-6);
//         }
        
//         // Solve for update
//         if let Some(delta) = A.try_inverse() {
//             let delta_h = -delta * Jtr;
//             let h_new = &h + delta_h;
            
//             let new_error = compute_total_error(&h_new, src, dst);
            
//             if new_error < prev_error {
//                 // Accept update
//                 h = h_new;
//                 prev_error = new_error;
//                 lambda /= lambda_factor;
                
//                 if lambda < 1e-10 {
//                     lambda = 1e-10;
//                 }
//             } else {
//                 // Reject update, increase damping
//                 lambda *= lambda_factor;
                
//                 if lambda > 1e10 {
//                     break;
//                 }
//             }
//         } else {
//             break;
//         }
//     }
    
//     // Convert back to 3x3 matrix
//     Matrix3::new(
//         h[0], h[1], h[2],
//         h[3], h[4], h[5],
//         h[6], h[7], 1.0,
//     )
// }

// /// Compute total squared reprojection error
// fn compute_total_error(h: &DVector<f64>, src: &[Vector2<f64>], dst: &[Vector2<f64>]) -> f64 {
//     let H = Matrix3::new(
//         h[0], h[1], h[2],
//         h[3], h[4], h[5],
//         h[6], h[7], 1.0,
//     );
    
//     src.iter()
//         .zip(dst.iter())
//         .map(|(s, d)| compute_reprojection_error_sqr(&H, s, d))
//         .sum()
// }

// /// Compute residual and Jacobian for a single point correspondence
// fn compute_residual_and_jacobian(
//     h: &DVector<f64>,
//     src: &Vector2<f64>,
//     dst: &Vector2<f64>,
// ) -> (DVector<f64>, DMatrix<f64>) {
//     let x = src.x;
//     let y = src.y;
//     let x_obs = dst.x;
//     let y_obs = dst.y;
    
//     // H * [x, y, 1]^T
//     let wx = h[0] * x + h[1] * y + h[2];
//     let wy = h[3] * x + h[4] * y + h[5];
//     let w = h[6] * x + h[7] * y + 1.0;
    
//     let w_inv = 1.0 / w;
//     let w_inv2 = w_inv * w_inv;
    
//     // Projected point
//     let x_proj = wx * w_inv;
//     let y_proj = wy * w_inv;
    
//     // Residual: [x_proj - x_obs, y_proj - y_obs]
//     let residual = DVector::from_vec(vec![
//         x_proj - x_obs,
//         y_proj - y_obs,
//     ]);
    
//     // Jacobian: 2x8 matrix
//     // d(x_proj)/dh and d(y_proj)/dh
//     let mut J = DMatrix::<f64>::zeros(2, 8);
    
//     // d(x_proj)/dh[0..2] (terms from wx)
//     J[(0, 0)] = x * w_inv;
//     J[(0, 1)] = y * w_inv;
//     J[(0, 2)] = w_inv;
    
//     // d(y_proj)/dh[3..5] (terms from wy)
//     J[(1, 3)] = x * w_inv;
//     J[(1, 4)] = y * w_inv;
//     J[(1, 5)] = w_inv;
    
//     // d(x_proj)/dh[6..7] (terms from w affecting x_proj)
//     J[(0, 6)] = -wx * x * w_inv2;
//     J[(0, 7)] = -wx * y * w_inv2;
    
//     // d(y_proj)/dh[6..7] (terms from w affecting y_proj)
//     J[(1, 6)] = -wy * x * w_inv2;
//     J[(1, 7)] = -wy * y * w_inv2;
    
//     (residual, J)
// }
