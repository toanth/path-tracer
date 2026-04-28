use crate::common::Res;
use crate::spectrum::{Spectrum, WaveLenCnt};
use anyhow::{anyhow, bail};
use image::ImageReader;
use path_slash::PathBufExt;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::str::FromStr;

#[derive(Debug)]
pub struct Image {
    image: image::RgbImage,
}

fn image_reader(filename: &Path) -> Res<ImageReader<BufReader<File>>> {
    ImageReader::open(filename)
        .map_err(|e| anyhow!("Couldn't load image '{}': {e}", filename.display()))
}

pub fn load_image(
    reader: ImageReader<BufReader<File>>,
    filename: &Path,
) -> Res<image::DynamicImage> {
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
    let res = res?;
    eprintln!("Successfully loaded {filename:?}");
    Ok(res)
}

fn try_load_impl(filename: &Path, mut root: &Path) -> Res<image::DynamicImage> {
    eprintln!("Trying to load {filename:?}");
    let mut tries = 0;
    let reader = loop {
        let path = root.join(filename);
        match image_reader(&path) {
            Ok(res) => break res,
            Err(_) => {
                root = root.parent().unwrap_or(root);
            }
        }
        tries += 1;
        if tries <= 5 {
            continue;
        }
        let cwd = std::env::current_dir()?;
        if let Ok(res) = image_reader(&cwd.join(filename)) {
            break res;
        }
        bail!("Couldn't find {filename:?} from {root:?}, current working directory: {cwd:?}")
    };
    load_image(reader, &root.join(filename))
}

pub fn try_load_image_relative(filename: &str, root: &Path) -> Res<image::DynamicImage> {
    let path = PathBuf::from_str(filename).unwrap_or_else(|_| PathBuf::from_backslash(filename));
    try_load_impl(&path, root).or_else(|_| try_load_impl(&PathBuf::from_backslash(filename), root))
}

impl Image {
    // Try really hard to find the specified filename before giving up.
    pub fn try_load_relative(filename: &str, mut root: &Path) -> Res<Self> {
        let image = try_load_image_relative(filename, &mut root)?.into_rgb8();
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

    pub fn width(&self) -> usize {
        self.image.width() as usize
    }

    pub fn height(&self) -> usize {
        self.image.height() as usize
    }
}
