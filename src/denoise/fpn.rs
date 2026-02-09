use nalgebra as na;
use image::{imageops, GrayImage};
use signal_transforms::dct::Dct;

use crate::feature_tracker::Pattern52;

pub struct FPN<const N: u32> {
    pub correction: GrayImage,
    pub basis: Vec<na::SVector<f32, 52>>,
}

impl<const N: u32> FPN<N> {
    pub fn new() -> Self {
        Self {
            correction: GrayImage::new(N, N),
            basis: Vec::new(),
        }
    }

    pub fn set_basis(&mut self, pattern: Pattern52) {
        // self.basis = basis;
        // self.correction = imageops::resize(greyscale_image, N, N, imageops::FilterType::Gaussian);
        let mut intensities = Vec::new();
        let width = self.correction.width();
        let height = self.correction.height();
        let raw_pixels = self.correction.as_raw();

        for (i, pattern_pos) in pattern.pattern_matrix.row_iter().enumerate() {

            let x = pattern_pos[0];
            let y = pattern_pos[1];

            if x >= 2.0 && y >= 2.0 && x < (width - 2) as f32 && y < (height - 2) as f32 {
                // Fast bilinear interpolation
                let ix = x.floor() as u32;
                let iy = y.floor() as u32;
                let dx = x - ix as f32;
                let dy = y - iy as f32;
                
                let ddx = 1.0 - dx;
                let ddy = 1.0 - dy;
                
                // Direct pixel access - much faster than get_pixel
                let idx00 = (iy * width + ix) as usize;
                let idx10 = (iy * width + ix + 1) as usize;
                let idx01 = ((iy + 1) * width + ix) as usize;
                let idx11 = ((iy + 1) * width + ix + 1) as usize;
                
                let px00 = raw_pixels[idx00] as f32;
                let px10 = raw_pixels[idx10] as f32;
                let px01 = raw_pixels[idx01] as f32;
                let px11 = raw_pixels[idx11] as f32;

                let intensity = ddx * ddy * px00 + ddx * dy * px01 + dx * ddy * px10 + dx * dy * px11;
                intensities.push(intensity);
            } else {
                intensities.push(0.0);
            }
        }

        let intensities = na::DMatrix::from_vec(1, intensities.len(), intensities);
        let dct = Dct::new(intensities.len() as usize);
        print!("Intensities = {:?}", intensities);
        let basis = dct.dct_1d(&intensities);

        for i in 0..basis.len() {
            let mut basis_vector = na::SVector::<f32, 52>::zeros();
            for j in 0..basis_vector.len() {
                basis_vector[j] = basis[(j, 0)];
            }
            self.basis.push(basis_vector);
        }

    }
}


#[test]
fn test_fpn () {
    let mut fpn = FPN::<16>::new();
    let image_pyramid0 = vec![GrayImage::new(200, 200)];
    let transform0 = na::Affine2::from_matrix_unchecked(na::Matrix3::new(
        1.0, 0.0, 10.0,
        0.0, 1.0, 10.0,
        0.0, 0.0, 1.0,
    ));
    let scale_down = 1.0;

    let pattern = Pattern52::new(
            &image_pyramid0[0],
            transform0.matrix().m13 / scale_down as f32,
            transform0.matrix().m23 / scale_down as f32,
        );
    
    fpn.set_basis(pattern);

    println!("DCT result = {:?}", fpn.basis);
}