use crate::common::{Float, Vec3};
use crate::geo::Pos;
use crate::rand::{RandEngine, rand_dir};
use nalgebra::Unit;
use rand::prelude::SliceRandom;
use std::iter;

const POINT_COUNT: usize = 256;

#[derive(Debug)]
pub struct Perlin {
    rand_vec: Vec<Unit<Vec3>>,
    perm: Vec<[usize; 3]>,
}

impl Perlin {
    pub fn new(rng: &mut RandEngine) -> Self {
        let rand_vec = iter::from_fn(|| Some(rand_dir(rng).0))
            .take(POINT_COUNT)
            .collect();
        let mut perm_x = (0..POINT_COUNT).collect::<Vec<_>>();
        let mut perm_y = (0..POINT_COUNT).collect::<Vec<_>>();
        let mut perm_z = (0..POINT_COUNT).collect::<Vec<_>>();
        perm_x.shuffle(rng);
        perm_y.shuffle(rng);
        perm_z.shuffle(rng);
        let perm = perm_x
            .into_iter()
            .zip(perm_y.into_iter())
            .zip(perm_z.into_iter())
            .map(|((a, b), c)| [a, b, c])
            .collect();
        Self { rand_vec, perm }
    }

    pub fn turbulence(&self, mut p: Pos, depth: usize) -> Float {
        let mut accum = 0.;
        let mut weight = 1.;

        for _ in 0..depth {
            accum += weight * self.noise(p);
            weight *= 0.5;
            p *= 2.;
        }
        accum.abs()
    }

    pub fn noise(&self, p: Pos) -> Float {
        let u = p.x - p.x.floor();
        let v = p.y - p.y.floor();
        let w = p.z - p.z.floor();
        let i = p.x.floor() as isize as usize % POINT_COUNT;
        let j = p.y.floor() as isize as usize % POINT_COUNT;
        let k = p.z.floor() as isize as usize % POINT_COUNT;
        let mut c: [[[Unit<Vec3>; 2]; 2]; 2] =
            [[[Unit::new_unchecked(Vec3::new(1., 0., 0.)); 2]; 2]; 2];
        for di in 0..2 {
            for dj in 0..2 {
                for dk in 0..2 {
                    c[di][dj][dk] = self.rand_vec[self.perm[(i + di) % POINT_COUNT][0]
                        ^ self.perm[(j + dj) % POINT_COUNT][1]
                        ^ self.perm[(k + dk) % POINT_COUNT][2]];
                }
            }
        }
        Self::interpolate_perlin(c, u, v, w)
    }

    fn interpolate_perlin(c: [[[Unit<Vec3>; 2]; 2]; 2], u: Float, v: Float, w: Float) -> Float {
        let uu = u * u * (3. - 2. * u);
        let vv = v * v * (3. - 2. * v);
        let ww = w * w * (3. - 2. * w);
        let mut accum = 0.;
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let (ii, jj, kk) = (i as Float, j as Float, k as Float);
                    let weight_vec = Vec3::new(u - ii, v - jj, w - kk);
                    accum += (ii * uu + (1. - ii) * (1. - uu))
                        * (jj * vv + (1. - jj) * (1. - vv))
                        * (kk * ww + (1. - kk) * (1. - ww))
                        * c[i][j][k].dot(&weight_vec);
                }
            }
        }
        accum
    }
}
