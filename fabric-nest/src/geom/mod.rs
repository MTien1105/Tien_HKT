use std::ops::{Add, Mul, Sub};

pub mod decompose;
pub mod distance;
pub mod offset;
pub mod poles;

#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> f64 {
        self.x * rhs.y - self.y * rhs.x
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.x * self.x + self.y * self.y
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn dist_sq(self, rhs: Self) -> f64 {
        (self - rhs).norm_sq()
    }

    #[inline]
    pub fn dist(self, rhs: Self) -> f64 {
        self.dist_sq(rhs).sqrt()
    }
}

impl Add for Vec2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
        }
    }
}

impl Sub for Vec2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
        }
    }
}

impl Mul<f64> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Aabb {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min_x: f64::INFINITY,
        min_y: f64::INFINITY,
        max_x: f64::NEG_INFINITY,
        max_y: f64::NEG_INFINITY,
    };

    pub fn from_points(pts: &[Vec2]) -> Self {
        let mut b = Self::EMPTY;
        for p in pts {
            b.min_x = b.min_x.min(p.x);
            b.min_y = b.min_y.min(p.y);
            b.max_x = b.max_x.max(p.x);
            b.max_y = b.max_y.max(p.y);
        }
        b
    }

    #[inline]
    pub fn from_circle(center: Vec2, radius: f64) -> Self {
        Self {
            min_x: center.x - radius,
            min_y: center.y - radius,
            max_x: center.x + radius,
            max_y: center.y + radius,
        }
    }

    #[inline]
    pub fn expanded(self, margin: f64) -> Self {
        Self {
            min_x: self.min_x - margin,
            min_y: self.min_y - margin,
            max_x: self.max_x + margin,
            max_y: self.max_y + margin,
        }
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
        }
    }

    #[inline]
    pub fn intersects(self, other: Self) -> bool {
        self.min_x <= other.max_x
            && self.max_x >= other.min_x
            && self.min_y <= other.max_y
            && self.max_y >= other.min_y
    }

    #[inline]
    pub fn inside_rect(self, length: f64, width: f64, eps: f64) -> bool {
        self.min_x >= -eps
            && self.min_y >= -eps
            && self.max_x <= length + eps
            && self.max_y <= width + eps
    }

    #[inline]
    pub fn width(self) -> f64 {
        (self.max_x - self.min_x).max(0.0)
    }

    #[inline]
    pub fn height(self) -> f64 {
        (self.max_y - self.min_y).max(0.0)
    }
}

/// Pure 2D rigid transformation: Q = T + Rot(theta) * P (never reflects).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RigidTransform {
    pub cos: f64,
    pub sin: f64,
    pub tx: f64,
    pub ty: f64,
    pub theta: f64,
}

impl RigidTransform {
    #[inline]
    pub fn new(theta: f64, tx: f64, ty: f64) -> Self {
        let (sin, cos) = theta.sin_cos();
        Self {
            cos,
            sin,
            tx,
            ty,
            theta,
        }
    }

    #[inline]
    pub fn identity() -> Self {
        Self {
            cos: 1.0,
            sin: 0.0,
            tx: 0.0,
            ty: 0.0,
            theta: 0.0,
        }
    }

    /// Rotate around `pivot` by `theta` and place `pivot` at `target`.
    #[inline]
    pub fn around_pivot(theta: f64, pivot: Vec2, target: Vec2) -> Self {
        let (sin, cos) = theta.sin_cos();
        let rx = cos * pivot.x - sin * pivot.y;
        let ry = sin * pivot.x + cos * pivot.y;
        Self {
            cos,
            sin,
            tx: target.x - rx,
            ty: target.y - ry,
            theta,
        }
    }

    #[inline]
    pub fn apply(self, p: Vec2) -> Vec2 {
        Vec2 {
            x: self.tx + (self.cos * p.x - self.sin * p.y),
            y: self.ty + (self.sin * p.x + self.cos * p.y),
        }
    }

    pub fn apply_into(self, pts: &[Vec2], out: &mut Vec<Vec2>) {
        out.clear();
        out.reserve(pts.len());
        for &p in pts {
            out.push(self.apply(p));
        }
    }

    /// Projects a world-space AABB back into this transform's local coordinate frame
    /// (`P = Rot(-theta) * (Q - T)`) with a small rounding pad so touching triangles never under-prune.
    #[inline]
    pub fn inverse_aabb(self, world_box: Aabb) -> Aabb {
        let dx0 = world_box.min_x - self.tx;
        let dx1 = world_box.max_x - self.tx;
        let dy0 = world_box.min_y - self.ty;
        let dy1 = world_box.max_y - self.ty;

        let (cx0, cx1) = if self.cos >= 0.0 {
            (self.cos * dx0, self.cos * dx1)
        } else {
            (self.cos * dx1, self.cos * dx0)
        };
        let (sx0, sx1) = if self.sin >= 0.0 {
            (self.sin * dy0, self.sin * dy1)
        } else {
            (self.sin * dy1, self.sin * dy0)
        };

        let nsin = -self.sin;
        let (nsx0, nsx1) = if nsin >= 0.0 {
            (nsin * dx0, nsin * dx1)
        } else {
            (nsin * dx1, nsin * dx0)
        };
        let (cy0, cy1) = if self.cos >= 0.0 {
            (self.cos * dy0, self.cos * dy1)
        } else {
            (self.cos * dy1, self.cos * dy0)
        };

        Aabb {
            min_x: cx0 + sx0 - 1e-7,
            min_y: nsx0 + cy0 - 1e-7,
            max_x: cx1 + sx1 + 1e-7,
            max_y: nsx1 + cy1 + 1e-7,
        }
    }
}

#[inline]
pub fn round_10(v: f64) -> f64 {
    let r = (v * 1e10).round() * 1e-10;
    if r == 0.0 { 0.0 } else { r }
}

#[inline]
pub fn round_vec2_10(p: Vec2) -> Vec2 {
    Vec2::new(round_10(p.x), round_10(p.y))
}

pub fn polygon_signed_area(pts: &[Vec2]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        s += a.cross(b);
    }
    0.5 * s
}

#[inline]
pub fn polygon_area(pts: &[Vec2]) -> f64 {
    polygon_signed_area(pts).abs()
}

pub fn polygon_centroid(pts: &[Vec2]) -> Vec2 {
    let n = pts.len();
    if n == 0 {
        return Vec2::ZERO;
    }
    let mut double_area = 0.0;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let c = a.cross(b);
        double_area += c;
        cx += (a.x + b.x) * c;
        cy += (a.y + b.y) * c;
    }
    if double_area.abs() < 1e-12 {
        return vertex_mean(pts);
    }
    let inv = 1.0 / (3.0 * double_area);
    Vec2::new(cx * inv, cy * inv)
}

pub fn vertex_mean(pts: &[Vec2]) -> Vec2 {
    if pts.is_empty() {
        return Vec2::ZERO;
    }
    let mut sx = 0.0;
    let mut sy = 0.0;
    for p in pts {
        sx += p.x;
        sy += p.y;
    }
    let inv = 1.0 / (pts.len() as f64);
    Vec2::new(sx * inv, sy * inv)
}

/// Removes strictly intermediate collinear vertices on an internal copy.
/// Never use on output vertices (checker matches full original vertex list).
pub fn clean_collinear(pts: &[Vec2], rel_eps: f64) -> Vec<Vec2> {
    let mut cur: Vec<Vec2> = pts.to_vec();
    loop {
        let n = cur.len();
        if n <= 3 {
            break;
        }
        let mut next = Vec::with_capacity(n);
        let mut changed = false;
        for i in 0..n {
            let prev = cur[(i + n - 1) % n];
            let p = cur[i];
            let succ = cur[(i + 1) % n];
            let a = p - prev;
            let b = succ - p;
            let la = a.norm();
            let lb = b.norm();
            if la < 1e-12 {
                changed = true;
                continue;
            }
            if lb >= 1e-12 {
                let cross = a.cross(b).abs();
                let dot = a.dot(b);
                if cross <= rel_eps * la * lb && dot > 0.0 {
                    changed = true;
                    continue;
                }
            }
            next.push(p);
        }
        if !changed || next.len() < 3 {
            if next.len() >= 3 {
                cur = next;
            }
            break;
        }
        cur = next;
    }
    cur
}
