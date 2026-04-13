use crate::common::Float;
use crate::spectrum::{Spectrum, WaveLenCnt};
use std::fmt::Debug;

pub trait Filter: Debug + Send + Sync {
    fn eval(&self, col: Spectrum, dx: Float, dy: Float) -> (Spectrum, WaveLenCnt);
    fn radius(&self) -> Float;
}

#[derive(Debug)]
pub struct BoxFilter {
    pub radius: Float,
}

impl Filter for BoxFilter {
    fn eval(&self, sample: Spectrum, dx: Float, dy: Float) -> (Spectrum, WaveLenCnt) {
        if dx.abs() <= self.radius && dy.abs() <= self.radius {
            (sample, 1.)
        } else {
            (Spectrum::black(), 0.)
        }
    }

    fn radius(&self) -> Float {
        self.radius
    }
}
