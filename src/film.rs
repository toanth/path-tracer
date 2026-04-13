use crate::spectrum::{Spectrum, WaveLenCnt};
use image::{Rgb, Rgb32FImage};

#[derive(Debug, Clone)]
pub struct Film {
    pub pixels: Vec<(Spectrum, WaveLenCnt)>,
    pub width: usize,
    pub height: usize,
}

impl Film {
    pub fn new(width: usize, height: usize) -> Film {
        Film {
            pixels: vec![(Spectrum::black(), 0.); width * height],
            width,
            height,
        }
    }

    pub fn new_with_ratio(width: usize, ratio: f64) -> Self {
        let width = width.max(1);
        let height = (width as f64 / ratio).round().max(1.0) as usize;
        Self::new(width, height)
    }

    pub fn pixel_normalized(&self, x: usize, y: usize) -> Spectrum {
        let (p, w) = self.pixels[x + y * self.width];
        p / w
    }

    pub fn to_rgba_float_image(&self) -> Rgb32FImage {
        let mut img = Rgb32FImage::new(self.width as u32, self.height as u32);
        for y in 0..self.height {
            for x in 0..self.width {
                let rgb = self.pixel_normalized(x, y).to_rgb();
                img.put_pixel(x as u32, y as u32, Rgb([rgb.x, rgb.y, rgb.z]));
            }
        }
        img
    }
}
