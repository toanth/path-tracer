use crate::common::{Float, Vec2};
use crate::spectrum::{Spectrum, WaveLenCnt};
use std::fmt::Debug;

#[derive(Debug, Clone, PartialEq)]
pub enum Filter {
    Box(BoxFilter),
    Gauss(GaussFilter),
}

impl FilterTrait for Filter {
    fn radius(&self) -> Float {
        match self {
            Filter::Box(filter) => filter.radius(),
            Filter::Gauss(filter) => filter.radius(),
        }
    }

    fn eval(&self, p: Vec2) -> Float {
        match self {
            Filter::Box(filter) => filter.eval(p),
            Filter::Gauss(filter) => filter.eval(p),
        }
    }
}

impl Filter {
    pub fn name(&self) -> &'static str {
        match self {
            Filter::Box(_) => "Box",
            Filter::Gauss(_) => "Gauss",
        }
    }
}

pub trait FilterTrait: Debug + Send + Sync {
    fn radius(&self) -> Float;
    fn radius_usize(&self) -> usize {
        self.radius().ceil() as usize
    }
    fn insert(
        &self,
        mut sample: Spectrum,
        x: Float,
        y: Float,
        tile: &mut [(Spectrum, WaveLenCnt)],
        tile_len: usize,
        firefly_threshold: Float,
    ) {
        debug_assert!(x >= 0. && x <= tile_len as Float);
        debug_assert!(y >= 0. && y <= tile_len as Float);
        let mut w = 1.0;
        let max = sample.0.max();
        if max >= firefly_threshold as WaveLenCnt {
            sample.0 /= max / firefly_threshold as WaveLenCnt;
            w = firefly_threshold / max as Float;
        }

        for px_y in
            (y - self.radius()).floor() as usize..tile_len.min((y + self.radius()).ceil() as usize)
        {
            for px_x in (x - self.radius()).floor() as usize
                ..tile_len.min((x + self.radius()).ceil() as usize)
            {
                let (col, weight) = &mut tile[px_y * tile_len + px_x];
                let diff = Vec2::new(px_y as Float + 0.5 - y, px_x as Float + 0.5 - x);
                let w = w * self.eval(diff);
                *col += sample * w;
                *weight += w as WaveLenCnt;
            }
        }
    }

    fn eval(&self, p: Vec2) -> Float;
}

#[allow(unused)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct BoxFilter {
    pub radius: Float,
}

impl FilterTrait for BoxFilter {
    fn radius(&self) -> Float {
        self.radius
    }

    fn eval(&self, p: Vec2) -> Float {
        if p.x.abs() < self.radius && p.y.abs() < self.radius {
            1.
        } else {
            0.
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct GaussFilter {
    pub radius: Float,
    alpha: Float,
    exp: Float,
}

impl GaussFilter {
    pub fn new(radius: Float, alpha: Float) -> Self {
        let exp = (-alpha * radius * radius).exp();
        Self { radius, alpha, exp }
    }

    fn eval_1d(&self, d: Float) -> Float {
        ((-self.alpha * d * d).exp() - self.exp).max(0.)
    }
}

impl Default for GaussFilter {
    fn default() -> Self {
        Self::new(1.0, 1.0)
    }
}

impl FilterTrait for GaussFilter {
    fn radius(&self) -> Float {
        self.radius
    }

    fn eval(&self, p: Vec2) -> Float {
        self.eval_1d(p.x) * self.eval_1d(p.y)
    }
}
