use crate::common::Res;
use crate::spectrum::{RGBCol, RGBColImpl, Spectrum, WaveLenCnt};
use anyhow::anyhow;
use image::ImageReader;
use std::path::PathBuf;

#[derive(Debug)]
pub struct Image {
    image: image::RgbImage,
}

impl Image {
    pub fn load(filename: PathBuf) -> Res<Self> {
        eprintln!("Loading {filename:?}...");
        let reader = ImageReader::open(&filename)
            .map_err(|e| anyhow!("Couldn't load image '{}': {e}", filename.display()))?;
        let mut res = reader.decode();
        if res.is_err() {
            eprintln!(
                "Warning: Could not decode image '{}', trying to guess the encoding...",
                filename.display()
            );
            res = ImageReader::open(&filename)?
                .with_guessed_format()?
                .decode();
        }
        let image = res?.into_rgb8();
        eprintln!("Successfully loaded {filename:?}");
        Ok(Self { image })
    }

    pub fn get_pixel(&self, x: usize, y: usize) -> Spectrum {
        let pixel = self.image.get_pixel(x as u32, y as u32);
        let scale = 1. / 255.;
        Spectrum::from_rgb(
            pixel[0] as WaveLenCnt * scale,
            pixel[1] as WaveLenCnt * scale,
            pixel[2] as WaveLenCnt * scale,
        )
    }

    pub fn get_pixel_rgb(&self, x: usize, y: usize) -> RGBCol {
        let pixel = self.image.get_pixel(x as u32, y as u32);
        let scale = 1. / 255.;
        RGBCol(RGBColImpl::new(
            pixel[0] as WaveLenCnt * scale,
            pixel[1] as WaveLenCnt * scale,
            pixel[2] as WaveLenCnt * scale,
        ))
    }

    pub fn width(&self) -> usize {
        self.image.width() as usize
    }

    pub fn height(&self) -> usize {
        self.image.height() as usize
    }
}
