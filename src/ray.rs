use crate::common::Float;
use crate::geo::{Pos, WorldDir, WorldVec};
use std::cell::Cell;

#[derive(Debug, Clone)]
pub struct Ray {
    pub o: Pos,
    pub d: WorldDir,
    // pub t_max: Cell<Float>,
    pub time: Float,
    // pub medium: &'a Medium,
}

impl Ray {
    pub fn new(o: Pos, d: WorldDir, time: Float) -> Self {
        Self {
            o,
            d,
            time,
            // t_max: Cell::new(Float::INFINITY),
        }
    }
    pub fn at(&self, t: Float) -> Pos {
        self.o + t * self.d.vec()
    }
}

#[derive(Debug, Copy, Clone)]
pub struct UnnormalizedRay {
    pub origin: Pos,
    pub dir: WorldVec,
}

impl UnnormalizedRay {
    pub fn at(&self, t: Float) -> Pos {
        self.origin + t * self.dir.0
    }
}
