use crate::common::float64::Float;
use crate::spectrum::{Spectrum, WaveLenCnt};
use image::{Rgb, Rgb32FImage, RgbImage, Rgba, RgbaImage};
use itertools::Itertools;

pub const TILE_LEN: usize = 16;

pub type Tile = Vec<(Spectrum, WaveLenCnt)>;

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

    pub fn new_with_ratio(width: usize, ratio: Float) -> Self {
        let width = width.max(1);
        let height = (width as Float / ratio).round().max(1.0) as usize;
        Self::new(width, height)
    }

    pub fn insert_tile(&mut self, x: isize, y: isize, tile: Tile, size: isize) {
        assert_eq!(size * size, tile.len() as isize);
        assert!(x >= -size && x < self.width as isize + size);
        assert!(y >= -size && y < self.height as isize + size);
        for dy in 0..size {
            let y = y + dy;
            for dx in 0..size {
                let x = x + dx;
                if x < 0 || x >= self.width as isize || y < 0 || y >= self.height as isize {
                    continue;
                }
                let idx = y * self.width as isize + x;
                let tile_idx = dy * size + dx;
                let (spectrum, weight) = &mut self.pixels[idx as usize];
                let (sample, add_weight) = tile[tile_idx as usize];
                *spectrum += sample;
                *weight += add_weight;
            }
        }
    }

    pub fn pixel_normalized(&self, x: usize, y: usize) -> Spectrum {
        let (p, w) = self.pixels[x + y * self.width];
        p / w
    }

    // Useful if the "colors" are actually debug info like number of bounces
    pub fn normalize_min_max(&self) -> Self {
        let counts = self
            .pixels
            .iter()
            .map(|(p, w)| (*p / *w).0.mean())
            .collect_vec();
        let min = *counts.iter().min_by(|a, b| a.total_cmp(b)).unwrap() as WaveLenCnt;
        let max = *counts.iter().max_by(|a, b| a.total_cmp(b)).unwrap() as WaveLenCnt;

        eprintln!("Normalizing; min = {min}, max = {max}");
        let mut res = Self::new(self.width, self.height);
        res.pixels.iter_mut().zip(counts).for_each(|((p, w), l)| {
            *p = Spectrum::repeat((l as WaveLenCnt - min) / (max - min));
            *w = 1.;
        });
        res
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

    pub fn to_rgba_image(&self) -> RgbaImage {
        let mut img = RgbaImage::new(self.width as u32, self.height as u32);
        for y in 0..self.height {
            for x in 0..self.width {
                let [r, g, b] = self.pixel_normalized(x, y).to_rgb().to_u8s();
                let rgba = Rgba([r, g, b, 255]);
                img.put_pixel(x as u32, y as u32, rgba);
            }
        }
        img
    }

    pub fn to_rgb_image(&self) -> RgbImage {
        let mut img = RgbImage::new(self.width as u32, self.height as u32);
        for y in 0..self.height {
            for x in 0..self.width {
                let [r, g, b] = self.pixel_normalized(x, y).to_rgb().to_u8s();
                let rgb = Rgb([r, g, b]);
                img.put_pixel(x as u32, y as u32, rgb);
            }
        }
        img
    }
}
