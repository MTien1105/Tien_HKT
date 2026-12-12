use std::collections::{BTreeMap, HashMap};

use crate::geom::distance::{
    circle_circle_dist, circle_inside_sheet, polygon_circle_dist, polygon_inside_sheet,
    polygon_polygon_dist,
};
use crate::geom::{vertex_mean, Aabb, Vec2};
use crate::model::{PlacedShape, Problem, Shape, Solution};

#[derive(Clone, Debug)]
pub struct VerifyReport {
    pub valid: bool,
    pub n: usize,
    pub waste_area: f64,
    pub utilization: f64,
    pub errors: Vec<String>,
}

enum FittedGeometry {
    Polygon { vertices: Vec<Vec2>, aabb: Aabb },
    Circle { center: Vec2, radius: f64, aabb: Aabb },
}

impl FittedGeometry {
    fn aabb(&self) -> Aabb {
        match self {
            FittedGeometry::Polygon { aabb, .. } => *aabb,
            FittedGeometry::Circle { aabb, .. } => *aabb,
        }
    }

    fn dist_to(&self, other: &Self) -> f64 {
        match (self, other) {
            (
                FittedGeometry::Polygon { vertices: a, .. },
                FittedGeometry::Polygon { vertices: b, .. },
            ) => polygon_polygon_dist(a, b),
            (
                FittedGeometry::Polygon { vertices, .. },
                FittedGeometry::Circle { center, radius, .. },
            )
            | (
                FittedGeometry::Circle { center, radius, .. },
                FittedGeometry::Polygon { vertices, .. },
            ) => polygon_circle_dist(vertices, *center, *radius),
            (
                FittedGeometry::Circle {
                    center: c1,
                    radius: r1,
                    ..
                },
                FittedGeometry::Circle {
                    center: c2,
                    radius: r2,
                    ..
                },
            ) => circle_circle_dist(*c1, *r1, *c2, *r2),
        }
    }
}

/// Complex-number Procrustes fit matching official checker specification:
/// uses vertex mean (NOT Shoelace centroid) on the full original vertex array.
pub fn fit_rigid_polygon(
    orig: &[Vec2],
    submitted: &[Vec2],
    eps: f64,
) -> Result<Vec<Vec2>, String> {
    if orig.len() != submitted.len() {
        return Err(format!(
            "vertex count mismatch: expected {}, got {}",
            orig.len(),
            submitted.len()
        ));
    }
    let mean_p = vertex_mean(orig);
    let mean_q = vertex_mean(submitted);

    let mut z_re = 0.0;
    let mut z_im = 0.0;
    for (&p, &q) in orig.iter().zip(submitted.iter()) {
        let dp = p - mean_p;
        let dq = q - mean_q;
        z_re += dp.x * dq.x + dp.y * dq.y;
        z_im += dp.x * dq.y - dp.y * dq.x;
    }

    let mag = z_re.hypot(z_im);
    if mag <= 1e-12 {
        return Err("degenerate polygon submission (zero rotational correlation)".to_string());
    }
    let cos = z_re / mag;
    let sin = z_im / mag;

    let mut fitted = Vec::with_capacity(orig.len());
    let mut max_err = 0.0_f64;
    for (&p, &q) in orig.iter().zip(submitted.iter()) {
        let dp = p - mean_p;
        let fq = Vec2::new(
            mean_q.x + (cos * dp.x - sin * dp.y),
            mean_q.y + (sin * dp.x + cos * dp.y),
        );
        let err = fq.dist(q);
        if err > max_err {
            max_err = err;
        }
        fitted.push(fq);
    }

    if max_err > eps {
        return Err(format!(
            "rigid transform deviation {:.9} mm exceeds epsilon {:.9} mm (possible flip/scale/reorder)",
            max_err, eps
        ));
    }
    Ok(fitted)
}

/// Strict 0-violation Exact Vector Verifier mirroring the competition checker.
pub fn verify_solution(problem: &Problem, solution: &Solution) -> VerifyReport {
    let sheet_area = problem.sheet_area();
    let set_area = problem.set_area();
    let eps = problem.constraints.epsilon;
    let gap = problem.constraints.gap;

    if solution.placements.is_empty() {
        return VerifyReport {
            valid: true,
            n: 0,
            waste_area: sheet_area,
            utilization: 0.0,
            errors: Vec::new(),
        };
    }

    let mut errors = Vec::new();
    let spec_map: HashMap<&str, usize> = problem
        .pieces
        .iter()
        .enumerate()
        .map(|(idx, p)| (p.id.as_str(), idx))
        .collect();

    let num_types = problem.pieces.len();
    let mut set_counts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut fitted: Vec<FittedGeometry> = Vec::with_capacity(solution.placements.len());
    let mut labels: Vec<(usize, String)> = Vec::with_capacity(solution.placements.len());

    for (idx, pl) in solution.placements.iter().enumerate() {
        let Some(&type_idx) = spec_map.get(pl.piece_id.as_str()) else {
            errors.push(format!(
                "placement #{idx} (set {}): unknown piece_id '{}'",
                pl.set_id, pl.piece_id
            ));
            continue;
        };
        set_counts
            .entry(pl.set_id)
            .or_insert_with(|| vec![0; num_types])[type_idx] += 1;

        let spec = &problem.pieces[type_idx];
        match (&spec.shape, &pl.shape) {
            (Shape::Polygon { vertices: orig }, PlacedShape::Polygon { vertices: sub }) => {
                match fit_rigid_polygon(orig, sub, eps) {
                    Ok(fit_vs) => {
                        if !polygon_inside_sheet(&fit_vs, problem.length, problem.width, eps) {
                            errors.push(format!(
                                "placement #{idx} (set {}, piece '{}'): outside fabric [0, {}]x[0, {}]",
                                pl.set_id, pl.piece_id, problem.length, problem.width
                            ));
                        }
                        for (dz_i, dz) in problem.constraints.defect_zones.iter().enumerate() {
                            if polygon_polygon_dist(&fit_vs, dz) < gap - eps {
                                errors.push(format!(
                                    "placement #{idx} (set {}, piece '{}'): violates defect zone #{dz_i}",
                                    pl.set_id, pl.piece_id
                                ));
                            }
                        }
                        let aabb = Aabb::from_points(&fit_vs);
                        fitted.push(FittedGeometry::Polygon {
                            vertices: fit_vs,
                            aabb,
                        });
                        labels.push((pl.set_id, pl.piece_id.clone()));
                    }
                    Err(msg) => {
                        errors.push(format!(
                            "placement #{idx} (set {}, piece '{}'): {msg}",
                            pl.set_id, pl.piece_id
                        ));
                    }
                }
            }
            (Shape::Circle { radius }, PlacedShape::Circle { center }) => {
                if !circle_inside_sheet(*center, *radius, problem.length, problem.width, eps) {
                    errors.push(format!(
                        "placement #{idx} (set {}, circle '{}'): outside fabric [0, {}]x[0, {}]",
                        pl.set_id, pl.piece_id, problem.length, problem.width
                    ));
                }
                for (dz_i, dz) in problem.constraints.defect_zones.iter().enumerate() {
                    if polygon_circle_dist(dz, *center, *radius) < gap - eps {
                        errors.push(format!(
                            "placement #{idx} (set {}, circle '{}'): violates defect zone #{dz_i}",
                            pl.set_id, pl.piece_id
                        ));
                    }
                }
                let aabb = Aabb::from_circle(*center, *radius);
                fitted.push(FittedGeometry::Circle {
                    center: *center,
                    radius: *radius,
                    aabb,
                });
                labels.push((pl.set_id, pl.piece_id.clone()));
            }
            _ => {
                errors.push(format!(
                    "placement #{idx} (set {}, piece '{}'): shape kind mismatch (polygon vs circle)",
                    pl.set_id, pl.piece_id
                ));
            }
        }
    }

    // Verify complete sets
    for (&set_id, counts) in &set_counts {
        for (ti, spec) in problem.pieces.iter().enumerate() {
            if counts[ti] != spec.quantity {
                errors.push(format!(
                    "set {set_id}: piece '{}' count is {}, expected {}",
                    spec.id, counts[ti], spec.quantity
                ));
            }
        }
    }

    // Spatial-grid accelerated pairwise minimum gap check (verifies 1,500 pieces in < 15 ms)
    let min_allowed = gap - eps;
    let cell_size = 100.0_f64;
    let cols = ((problem.length / cell_size).ceil() as isize).max(1) + 2;
    let rows = ((problem.width / cell_size).ceil() as isize).max(1) + 2;
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); (cols * rows) as usize];

    let cell_coord = |v: f64, max_idx: isize| -> isize {
        ((v / cell_size).floor() as isize + 1).clamp(0, max_idx - 1)
    };

    for (i, g) in fitted.iter().enumerate() {
        let b = g.aabb().expanded(gap);
        let x0 = cell_coord(b.min_x, cols);
        let x1 = cell_coord(b.max_x, cols);
        let y0 = cell_coord(b.min_y, rows);
        let y1 = cell_coord(b.max_y, rows);
        for cy in y0..=y1 {
            for cx in x0..=x1 {
                cells[(cy * cols + cx) as usize].push(i);
            }
        }
    }

    let mut seen_stamp = vec![usize::MAX; fitted.len()];
    'pair_loop: for i in 0..fitted.len() {
        let bi = fitted[i].aabb().expanded(min_allowed);
        let x0 = cell_coord(bi.min_x, cols);
        let x1 = cell_coord(bi.max_x, cols);
        let y0 = cell_coord(bi.min_y, rows);
        let y1 = cell_coord(bi.max_y, rows);

        for cy in y0..=y1 {
            for cx in x0..=x1 {
                for &j in &cells[(cy * cols + cx) as usize] {
                    if j <= i || seen_stamp[j] == i {
                        continue;
                    }
                    seen_stamp[j] = i;
                    if !bi.intersects(fitted[j].aabb()) {
                        continue;
                    }
                    let d = fitted[i].dist_to(&fitted[j]);
                    if d < min_allowed {
                        errors.push(format!(
                            "gap violation between #{i} (set {}, '{}') and #{j} (set {}, '{}'): dist = {:.7} mm < {:.7} mm",
                            labels[i].0, labels[i].1, labels[j].0, labels[j].1, d, min_allowed
                        ));
                        if errors.len() >= 25 {
                            break 'pair_loop;
                        }
                    }
                }
            }
        }
    }

    let valid = errors.is_empty();
    let n = if valid { set_counts.len() } else { 0 };
    let waste_area = if valid {
        (sheet_area - (n as f64) * set_area).max(0.0)
    } else {
        sheet_area
    };
    let utilization = if valid && sheet_area > 0.0 {
        ((n as f64) * set_area) / sheet_area
    } else {
        0.0
    };

    VerifyReport {
        valid,
        n,
        waste_area,
        utilization,
        errors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{read_problem_str, read_solution_str};

    const SPEC_PROBLEM: &str = r#"{"L": 6000, "W": 1500, "pieces": [
      {"id": "R1", "quantity": 2, "vertices": [[0,0],[60,0],[60,80],[0,80]]},
      {"id": "C1", "quantity": 1, "radius": 50}]}"#;

    const SPEC_SOL_N2: &str = r#"{"placements": [
      {"set_id": 1, "piece_id": "R1", "vertices": [[0,0],[60,0],[60,80],[0,80]]},
      {"set_id": 1, "piece_id": "R1", "vertices": [[180,0],[180,60],[100,60],[100,0]]},
      {"set_id": 1, "piece_id": "C1", "center": [260, 50]},
      {"set_id": 2, "piece_id": "R1", "vertices": [[400,0],[460,0],[460,80],[400,80]]},
      {"set_id": 2, "piece_id": "R1", "vertices": [[580,0],[580,60],[500,60],[500,0]]},
      {"set_id": 2, "piece_id": "C1", "center": [660, 50]}
    ]}"#;

    #[test]
    fn accepts_spec_n0_and_n2_with_exact_wa() {
        let prob = read_problem_str(SPEC_PROBLEM).unwrap();
        let rep0 = verify_solution(&prob, &Solution::empty());
        assert!(rep0.valid);
        assert_eq!(rep0.n, 0);
        assert!((rep0.waste_area - 9_000_000.0).abs() < 1e-9);

        let sol2 = read_solution_str(SPEC_SOL_N2).unwrap();
        let rep2 = verify_solution(&prob, &sol2);
        assert!(rep2.valid, "errors: {:?}", rep2.errors);
        assert_eq!(rep2.n, 2);
        let expected_set_area = 2.0 * (60.0 * 80.0) + std::f64::consts::PI * 50.0 * 50.0;
        let expected_wa = 9_000_000.0 - 2.0 * expected_set_area;
        assert!((rep2.waste_area - expected_wa).abs() < 1e-6);
    }

    #[test]
    fn catches_all_injected_faults() {
        // Use a chiral (non-mirror-symmetric) L-polygon + circle so mirror flip is distinguishable from rotation
        let prob = read_problem_str(
            r#"{"L": 6000, "W": 1500, "pieces": [
              {"id": "L1", "quantity": 1, "vertices": [[0,0],[60,0],[60,20],[20,20],[20,80],[0,80]]},
              {"id": "C1", "quantity": 1, "radius": 50}]}"#,
        )
        .unwrap();

        // 1. Mirror flip across x-axis shifted inside fabric
        let flipped = read_solution_str(
            r#"{"placements": [
              {"set_id": 1, "piece_id": "L1", "vertices": [[100,0],[40,0],[40,20],[80,20],[80,80],[100,80]]},
              {"set_id": 1, "piece_id": "C1", "center": [300, 50]}]}"#,
        )
        .unwrap();
        assert!(!verify_solution(&prob, &flipped).valid);

        // 2. Scale 1.0001x
        let scaled = read_solution_str(
            r#"{"placements": [
              {"set_id": 1, "piece_id": "L1", "vertices": [[0,0],[60.006,0],[60.006,20.002],[20.002,20.002],[20.002,80.008],[0,80.008]]},
              {"set_id": 1, "piece_id": "C1", "center": [300, 50]}]}"#,
        )
        .unwrap();
        assert!(!verify_solution(&prob, &scaled).valid);

        // 3. Missing 1 vertex
        let missing_v = read_solution_str(
            r#"{"placements": [
              {"set_id": 1, "piece_id": "L1", "vertices": [[0,0],[60,0],[60,20],[20,20],[20,80]]},
              {"set_id": 1, "piece_id": "C1", "center": [300, 50]}]}"#,
        )
        .unwrap();
        assert!(!verify_solution(&prob, &missing_v).valid);

        // 4. Reordered vertices
        let reordered = read_solution_str(
            r#"{"placements": [
              {"set_id": 1, "piece_id": "L1", "vertices": [[0,0],[60,20],[60,0],[20,20],[20,80],[0,80]]},
              {"set_id": 1, "piece_id": "C1", "center": [300, 50]}]}"#,
        )
        .unwrap();
        assert!(!verify_solution(&prob, &reordered).valid);

        // 5. Gap 0.9999 mm between circle and polygon edge x=60 (circle radius 50 at x=110.9999, y=10)
        let bad_gap = read_solution_str(
            r#"{"placements": [
              {"set_id": 1, "piece_id": "L1", "vertices": [[0,0],[60,0],[60,20],[20,20],[20,80],[0,80]]},
              {"set_id": 1, "piece_id": "C1", "center": [110.9999, 10]}]}"#,
        )
        .unwrap();
        assert!(!verify_solution(&prob, &bad_gap).valid);

        // 6. Outside fabric by 0.001 mm
        let out_bounds = read_solution_str(
            r#"{"placements": [
              {"set_id": 1, "piece_id": "L1", "vertices": [[-0.001,0],[59.999,0],[59.999,20],[19.999,20],[19.999,80],[-0.001,80]]},
              {"set_id": 1, "piece_id": "C1", "center": [300, 50]}]}"#,
        )
        .unwrap();
        assert!(!verify_solution(&prob, &out_bounds).valid);

        // 7. Incomplete set (missing C1)
        let incomplete = read_solution_str(
            r#"{"placements": [
              {"set_id": 1, "piece_id": "L1", "vertices": [[0,0],[60,0],[60,20],[20,20],[20,80],[0,80]]}]}"#,
        )
        .unwrap();
        assert!(!verify_solution(&prob, &incomplete).valid);
    }
}
