use crate::common::{Float, PI, Vec2, Vec3};
use crate::geo::WorldDir;
use nalgebra::Unit;
use rand::RngExt;

pub type RandEngine = rand_pcg::Pcg64;

// in [0..1]x[0..1]
#[derive(Debug, Clone, Copy)]
pub struct SquareSample(pub Vec2);

pub fn sample_square(rng: &mut RandEngine) -> SquareSample {
    let x = rng.random::<Float>();
    let y = rng.random::<Float>();
    SquareSample(Vec2::new(x, y))
}

pub fn sample_disc(rng: &mut RandEngine) -> Vec2 {
    loop {
        let vec = Vec2::new(rng.random(), rng.random());
        let len = vec.norm_squared();
        if len <= 1.0 && len >= 1e-40 {
            return vec.normalize();
        }
    }
}

// currently implemented with rejection sampling
pub fn rand_dir(rng: &mut RandEngine) -> WorldDir {
    loop {
        let mut f = || rng.random_range(-1. ..1.);
        let vec = Vec3::new(f(), f(), f());
        let len = vec.norm_squared();
        if len <= 1.0 && len >= 1e-40 {
            return WorldDir(Unit::new_normalize(vec));
        }
    }
}

pub fn sample_hemisphere(rng: &mut RandEngine, normal: WorldDir) -> WorldDir {
    let mut dir = rand_dir(rng);
    if dir.0.dot(&normal.0) < 0. {
        dir = -dir;
    }
    dir
}

pub fn random_cosine_direction(rng: &mut RandEngine) -> WorldDir {
    let r1 = rng.random::<Float>();
    let r2 = rng.random::<Float>();

    let phi = 2. * PI * r1;
    let x = phi.cos() * r2.sqrt();
    let y = phi.sin() * r2.sqrt();
    let z = (1. - r2).sqrt();

    WorldDir::unchecked(Vec3::new(x, y, z))
}

pub fn random_to_sphere(rng: &mut RandEngine, radius: Float, dist_sq: Float) -> WorldDir {
    let r1: Float = rng.random();
    let r2: Float = rng.random();
    let z: Float = 1. + r2 * ((1. - radius * radius / dist_sq).sqrt() - 1.);
    let phi: Float = 2. * PI * r1;
    let x = phi.cos() * (1. - z * z).sqrt();
    let y = phi.sin() * (1. - z * z).sqrt();
    WorldDir::from_vec(Vec3::new(x, y, z))
}

pub fn random_phong_direction(rng: &mut RandEngine, s: Float) -> WorldDir {
    let r1: Float = rng.random();
    let r2: Float = rng.random();
    let theta = (1. - r1).powf(1. / (1. + s));
    let phi = 2. * PI * r2;
    WorldDir::from_vec(Vec3::new(
        phi.cos() * theta.sin(),
        phi.sin() * theta.sin(),
        theta.cos(),
    ))
}

pub fn random_triangle(rng: &mut RandEngine) -> Vec3 {
    let su0 = rng.random::<Float>().sqrt();
    let u = 1. - su0;
    let v = rng.random::<Float>() * su0;
    let w = 1. - u - v;
    Vec3::new(u, v, w)
}
