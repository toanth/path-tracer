use crate::common::{Float, Res};
use crate::geo::{Pos, Uv};
use crate::image::Image;
use crate::noise::Perlin;
use crate::rand::RandEngine;
use crate::spectrum::{RGBColImpl, Spectrum, WaveLenCnt};
use std::cmp::Ordering::Equal;
use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::{Hash, Hasher};
use std::mem;
use std::num::Wrapping;
use std::path::PathBuf;
use std::ptr::addr_eq;
use std::sync::Arc;

// TODO: Different traits depending on what the texture returns (Spectrum or Float)
pub trait Texture: Debug + Send + Sync {
    fn value(&self, uv: Uv, point: &Pos) -> Spectrum;
}

#[derive(Debug, Clone)]
enum TextureDescription {
    SolidColor(Spectrum),
    Checker(Arc<dyn Texture>, Arc<dyn Texture>, Float),
    Image(PathBuf),
    TextureMul(Arc<dyn Texture>, Spectrum),
}

impl Hash for TextureDescription {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            TextureDescription::SolidColor(c) => c.hash(state),
            TextureDescription::Checker(odd, even, scale) => {
                Arc::as_ptr(odd).hash(state);
                Arc::as_ptr(even).hash(state);
                scale.to_ne_bytes().hash(state);
            }
            TextureDescription::Image(path) => {
                path.hash(state);
            }
            TextureDescription::TextureMul(nested, spectrum) => {
                Arc::as_ptr(nested).hash(state);
                spectrum.hash(state);
            }
        }
    }
}

impl PartialEq for TextureDescription {
    fn eq(&self, other: &Self) -> bool {
        if mem::discriminant(self) != mem::discriminant(other) {
            return false;
        }
        match self {
            TextureDescription::SolidColor(c) => {
                let TextureDescription::SolidColor(c2) = other else {
                    unreachable!()
                };
                c.0.partial_cmp(&c2.0) == Some(Equal)
            }
            TextureDescription::Checker(odd, even, scale) => {
                let TextureDescription::Checker(odd2, even2, scale2) = other else {
                    unreachable!()
                };
                scale == scale2
                    && addr_eq(Arc::as_ptr(odd2), Arc::as_ptr(odd))
                    && addr_eq(Arc::as_ptr(even), Arc::as_ptr(even2))
            }
            TextureDescription::Image(path) => {
                let TextureDescription::Image(path2) = other else {
                    unreachable!()
                };
                path == path2
            }
            TextureDescription::TextureMul(nested, mul) => {
                let TextureDescription::TextureMul(nested2, mul2) = other else {
                    unreachable!()
                };
                addr_eq(Arc::as_ptr(nested), Arc::as_ptr(nested2)) && mul == mul2
            }
        }
    }
}

impl Eq for TextureDescription {}

impl TextureDescription {
    fn create<'a>(&self) -> Res<Arc<dyn Texture>> {
        Ok(match self.clone() {
            TextureDescription::SolidColor(c) => Arc::new(SolidColor { albedo: c }),
            TextureDescription::Checker(odd, even, scale) => Arc::new(CheckerTexture {
                odd,
                even,
                inv_scale: 1. / scale,
            }),
            TextureDescription::Image(path) => Arc::new(ImageTexture {
                image: Image::load(path)?,
            }),
            TextureDescription::TextureMul(nested, mul) => Arc::new(MulTexture { nested, mul }),
        })
    }
}

#[derive(Debug, Default)]
pub struct TextureStore {
    textures: HashMap<TextureDescription, Arc<dyn Texture>>,
}

impl TextureStore {
    fn get(&mut self, description: TextureDescription) -> Res<Arc<dyn Texture>> {
        if let Some(texture) = self.textures.get(&description) {
            return Ok(texture.clone());
        }
        let texture = description.create()?;
        self.textures.insert(description, texture.clone());
        Ok(texture)
    }

    pub fn get_image(&self, name: PathBuf) -> Option<Arc<dyn Texture>> {
        self.textures.get(&TextureDescription::Image(name)).cloned()
    }
}

#[derive(Debug)]
pub struct SolidColor {
    albedo: Spectrum,
}

impl SolidColor {
    pub fn new(albedo: Spectrum, store: &mut TextureStore) -> Arc<dyn Texture> {
        store.get(TextureDescription::SolidColor(albedo)).unwrap()
    }
}

impl Texture for SolidColor {
    fn value(&self, _uv: Uv, _point: &Pos) -> Spectrum {
        self.albedo
    }
}

#[derive(Debug)]
pub struct CheckerTexture {
    odd: Arc<dyn Texture>,
    even: Arc<dyn Texture>,
    inv_scale: Float,
}

impl CheckerTexture {
    pub fn new(
        odd: Arc<dyn Texture>,
        even: Arc<dyn Texture>,
        scale: Float,
        store: &mut TextureStore,
    ) -> Res<Arc<dyn Texture>> {
        let descr = TextureDescription::Checker(odd, even, scale);
        store.get(descr)
    }

    pub fn new_for_colors(
        odd: Spectrum,
        even: Spectrum,
        scale: Float,
        store: &mut TextureStore,
    ) -> Arc<dyn Texture> {
        let odd = store.get(TextureDescription::SolidColor(odd)).unwrap();
        let even = store.get(TextureDescription::SolidColor(even)).unwrap();
        Self::new(odd, even, scale, store).unwrap()
    }
}

impl Texture for CheckerTexture {
    fn value(&self, uv: Uv, point: &Pos) -> Spectrum {
        let x = Wrapping((point.x * self.inv_scale).floor() as isize);
        let y = Wrapping((point.y * self.inv_scale).floor() as isize);
        let z = Wrapping((point.z * self.inv_scale).floor() as isize);
        let is_even = (x + y + z).0 % 2 == 0;
        if is_even {
            self.even.value(uv, point)
        } else {
            self.odd.value(uv, point)
        }
    }
}

#[derive(Debug)]
pub struct ImageTexture {
    image: Image,
}

impl ImageTexture {
    pub fn new(path: PathBuf, store: &mut TextureStore) -> Res<Arc<dyn Texture>> {
        store.get(TextureDescription::Image(path))
    }
}

impl Texture for ImageTexture {
    fn value(&self, mut uv: Uv, _point: &Pos) -> Spectrum {
        uv.x = uv.x.clamp(0.0, 1.0);
        uv.y = 1. - uv.y.clamp(0.0, 1.0);
        let i = uv.x * (self.image.width() - 1) as Float;
        let j = uv.y * (self.image.height() - 1) as Float;
        // bilinear interpolation should be good enough for now
        let alpha = i - i.floor();
        let beta = j - j.floor();
        let c00 = self.image.get_pixel(i.floor() as usize, j.floor() as usize);
        let c10 = self.image.get_pixel(i.ceil() as usize, j.floor() as usize);
        let c01 = self.image.get_pixel(i.floor() as usize, j.ceil() as usize);
        let c11 = self.image.get_pixel(i.ceil() as usize, j.ceil() as usize);
        let c0 = c10 * alpha + c00 * (1. - alpha);
        let c1 = c11 * alpha + c01 * (1. - alpha);
        let res = c1 * beta + c0 * (1. - beta);
        res
    }
}

#[derive(Debug)]
pub struct MulTexture {
    nested: Arc<dyn Texture>,
    mul: Spectrum,
}

impl MulTexture {
    pub fn new(
        nested: Arc<dyn Texture>,
        mul: Spectrum,
        store: &mut TextureStore,
    ) -> Arc<dyn Texture> {
        store
            .get(TextureDescription::TextureMul(nested, mul))
            .unwrap()
    }
}

impl Texture for MulTexture {
    fn value(&self, uv: Uv, point: &Pos) -> Spectrum {
        self.nested.value(uv, point) * self.mul
    }
}

#[derive(Debug)]
pub struct NoiseTexture {
    noise: Perlin,
    scale: Float,
}

impl NoiseTexture {
    pub fn new(scale: Float, rng: &mut RandEngine) -> Self {
        Self {
            noise: Perlin::new(rng),
            scale,
        }
    }
}

impl Texture for NoiseTexture {
    fn value(&self, _uv: Uv, point: &Pos) -> Spectrum {
        // WColor::white() * (0.5 * (1. + self.noise.turbulence(point * self.scale, 7)))
        Spectrum::white()
            * (0.5 * (1. + (self.scale * point.z + 10. * self.noise.turbulence(*point, 7)).sin()))
    }
}

#[derive(Debug)]
pub struct SkyboxTexture;

impl Texture for SkyboxTexture {
    fn value(&self, _uv: Uv, point: &Pos) -> Spectrum {
        let c = RGBColImpl::new(1., 1., 1.).lerp(
            &RGBColImpl::new(0.5, 0.7, 1.),
            (point.y as WaveLenCnt + 1.) / 2.,
        );
        Spectrum::from_rgb(c[0], c[1], c[2])
    }
}
