use crate::common::{Float, Res};
use crate::geo::{Pos, Uv};
use crate::image::{Image, try_load_image_relative};
use crate::noise::Perlin;
use crate::rand::RandEngine;
use crate::spectrum::{RGBColImpl, Spectrum, WaveLenCnt};
use std::cmp::Ordering::Equal;
use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::{Hash, Hasher};
use std::mem;
use std::num::Wrapping;
use std::path::{Path, PathBuf};
use std::ptr::addr_eq;
use std::sync::Arc;

pub trait GenericTexture<T>: Debug + Send + Sync {
    fn value(&self, uv: Uv, point: &Pos) -> T;
}

pub type Texture = Arc<dyn GenericTexture<Spectrum>>;

pub type FloatTexture = Arc<dyn GenericTexture<Float>>;

#[derive(Debug, Clone)]
enum TextureDescription {
    SolidColor(Spectrum),
    Checker(Texture, Texture, Float),
    Image(String, PathBuf),
    TextureMul(Texture, Spectrum),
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
            TextureDescription::Image(path, root) => {
                path.hash(state);
                root.hash(state);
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
            TextureDescription::Image(path, root) => {
                let TextureDescription::Image(path2, root2) = other else {
                    unreachable!()
                };
                path == path2 && root == root2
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
    fn create<'a>(&self) -> Res<Texture> {
        Ok(match self.clone() {
            TextureDescription::SolidColor(c) => Arc::new(SolidColor { albedo: c }),
            TextureDescription::Checker(odd, even, scale) => Arc::new(CheckerTexture {
                odd,
                even,
                inv_scale: 1. / scale,
            }),
            TextureDescription::Image(path, root) => Arc::new(ImageTexture {
                image: Image::try_load_relative(&path, &root)?,
            }),
            TextureDescription::TextureMul(nested, mul) => Arc::new(MulTexture { nested, mul }),
        })
    }
}

#[derive(Debug, Default)]
pub struct TextureStore {
    textures: HashMap<TextureDescription, Texture>,
    textures_1d: HashMap<(String, PathBuf), Arc<Texture1D>>,
}

impl TextureStore {
    fn get(&mut self, description: TextureDescription) -> Res<Texture> {
        if let Some(texture) = self.textures.get(&description) {
            return Ok(texture.clone());
        }
        let texture = description.create()?;
        self.textures.insert(description, texture.clone());
        Ok(texture)
    }

    fn get_1d_texture(&mut self, path: String, root: PathBuf) -> Res<FloatTexture> {
        let path_and_root = (path.clone(), root.clone());
        if let Some(texture) = self.textures_1d.get(&path_and_root) {
            return Ok(texture.clone());
        }
        let image = try_load_image_relative(&path, &root)?.into_luma8();
        let texture = Arc::new(Texture1D { image });
        self.textures_1d.insert(path_and_root, texture.clone());
        Ok(texture)
    }
}

#[derive(Debug)]
pub struct SolidColor {
    albedo: Spectrum,
}

impl SolidColor {
    pub fn new(albedo: Spectrum, store: &mut TextureStore) -> Texture {
        store.get(TextureDescription::SolidColor(albedo)).unwrap()
    }
}

impl GenericTexture<Spectrum> for SolidColor {
    fn value(&self, _uv: Uv, _point: &Pos) -> Spectrum {
        self.albedo
    }
}

#[derive(Debug)]
pub struct CheckerTexture {
    odd: Texture,
    even: Texture,
    inv_scale: Float,
}

impl CheckerTexture {
    pub fn new(
        odd: Texture,
        even: Texture,
        scale: Float,
        store: &mut TextureStore,
    ) -> Res<Texture> {
        let descr = TextureDescription::Checker(odd, even, scale);
        store.get(descr)
    }

    pub fn new_for_colors(
        odd: Spectrum,
        even: Spectrum,
        scale: Float,
        store: &mut TextureStore,
    ) -> Texture {
        let odd = store.get(TextureDescription::SolidColor(odd)).unwrap();
        let even = store.get(TextureDescription::SolidColor(even)).unwrap();
        Self::new(odd, even, scale, store).unwrap()
    }
}

impl GenericTexture<Spectrum> for CheckerTexture {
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
    pub fn new(path: String, root: &Path, store: &mut TextureStore) -> Res<Texture> {
        store.get(TextureDescription::Image(path, root.to_owned()))
    }

    pub fn new_from_cwd(path: &str, store: &mut TextureStore) -> Res<Texture> {
        Self::new(
            path.to_owned(),
            &std::env::current_dir().unwrap_or(PathBuf::from(".")),
            store,
        )
    }
}

impl GenericTexture<Spectrum> for ImageTexture {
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
    nested: Texture,
    mul: Spectrum,
}

impl MulTexture {
    pub fn new(nested: Texture, mul: Spectrum, store: &mut TextureStore) -> Texture {
        store
            .get(TextureDescription::TextureMul(nested, mul))
            .unwrap()
    }
}

impl GenericTexture<Spectrum> for MulTexture {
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

impl GenericTexture<Float> for NoiseTexture {
    fn value(&self, _uv: Uv, point: &Pos) -> Float {
        // WColor::white() * (0.5 * (1. + self.noise.turbulence(point * self.scale, 7)))
        0.5 * (1. + (self.scale * point.z + 10. * self.noise.turbulence(*point, 7)).sin())
    }
}

#[derive(Debug)]
pub struct SkyboxTexture;

impl GenericTexture<Spectrum> for SkyboxTexture {
    fn value(&self, _uv: Uv, point: &Pos) -> Spectrum {
        let c = RGBColImpl::new(1., 1., 1.).lerp(
            &RGBColImpl::new(0.5, 0.7, 1.),
            (point.y as WaveLenCnt + 1.) / 2.,
        );
        Spectrum::from_rgb(c[0], c[1], c[2])
    }
}

#[derive(Debug, Clone)]
pub struct Texture1D {
    image: image::GrayImage,
}

impl Texture1D {
    pub fn new(path: String, root: &Path, store: &mut TextureStore) -> Res<FloatTexture> {
        let root = root.to_owned();
        let arc = store.get_1d_texture(path, root)?;
        Ok(arc.into())
    }

    fn get_pixel(&self, x: u32, y: u32) -> Float {
        self.image
            .get_pixel(x % self.image.width(), y % self.image.height())
            .0[0] as Float
    }

    pub fn value_1d(&self, mut uv: Uv) -> Float {
        uv.x = uv.x.clamp(0.0, 1.0);
        uv.y = 1. - uv.y.clamp(0.0, 1.0);
        let i = uv.x * (self.image.width() - 1) as Float;
        let j = uv.y * (self.image.height() - 1) as Float;
        // bilinear interpolation should be good enough for now
        let alpha = i - i.floor();
        let beta = j - j.floor();
        let c00 = self.get_pixel(i.floor() as u32, j.floor() as u32);
        let c10 = self.get_pixel(i.ceil() as u32, j.floor() as u32);
        let c01 = self.get_pixel(i.floor() as u32, j.ceil() as u32);
        let c11 = self.get_pixel(i.ceil() as u32, j.ceil() as u32);
        let c0 = c10 * alpha + c00 * (1. - alpha);
        let c1 = c11 * alpha + c01 * (1. - alpha);
        let res = c1 * beta + c0 * (1. - beta);
        res / 256.
    }
}

impl GenericTexture<Float> for Texture1D {
    fn value(&self, uv: Uv, _point: &Pos) -> Float {
        self.value_1d(uv)
    }
}

#[derive(Debug, Clone)]
pub struct SolidFloat(pub Float);

impl SolidFloat {
    pub fn new(float: Float) -> FloatTexture {
        Arc::new(Self(float))
    }
}

impl GenericTexture<Float> for SolidFloat {
    fn value(&self, _uv: Uv, _point: &Pos) -> Float {
        self.0
    }
}

#[derive(Debug, Clone)]
pub struct MulFloatTexture {
    mul: Float,
    image: FloatTexture,
}

impl MulFloatTexture {
    pub fn new(nested: FloatTexture, mul: Float) -> FloatTexture {
        let res = Self { mul, image: nested };
        Arc::new(res)
    }
}

impl GenericTexture<Float> for MulFloatTexture {
    fn value(&self, uv: Uv, point: &Pos) -> Float {
        self.image.value(uv, point) * self.mul
    }
}

impl<T: GenericTexture<Float>> GenericTexture<Spectrum> for T {
    fn value(&self, uv: Uv, point: &Pos) -> Spectrum {
        let v = <Self as GenericTexture<Float>>::value(self, uv, point);
        Spectrum::white() * v
    }
}
