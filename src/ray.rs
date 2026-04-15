use crate::common::{Float, Vec3};
use crate::geo::{Pos, WorldDir, WorldVec};

#[derive(Debug, Clone)]
pub struct Ray {
    pub o: Pos,
    pub d: WorldDir,
    pub inv_d: Vec3,
    // pub t_max: Cell<Float>,
    pub time: Float,
    // pub medium: &'a Medium,
}

impl Ray {
    pub fn new(o: Pos, d: WorldDir, time: Float) -> Self {
        let inv_d = d.vec().map(|x| 1. / x);
        Self {
            o,
            d,
            inv_d,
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
