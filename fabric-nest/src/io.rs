use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use serde::Deserialize;

use crate::geom::Vec2;
use crate::model::{
    Constraints, PlacedShape, Placement, PieceSpec, Problem, Shape, Solution,
};

#[derive(Deserialize)]
struct RawProblem {
    #[serde(rename = "L")]
    l: f64,
    #[serde(rename = "W")]
    w: f64,
    pieces: Vec<RawPiece>,
}

#[derive(Deserialize)]
struct RawPiece {
    id: String,
    quantity: usize,
    vertices: Option<Vec<[f64; 2]>>,
    radius: Option<f64>,
}

#[derive(Deserialize)]
struct RawSolution {
    placements: Vec<RawPlacement>,
}

#[derive(Deserialize)]
struct RawPlacement {
    set_id: usize,
    piece_id: String,
    vertices: Option<Vec<[f64; 2]>>,
    center: Option<[f64; 2]>,
}

pub fn read_problem(path: &Path) -> Result<Problem, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    read_problem_str(&text)
}

pub fn read_problem_str(json_str: &str) -> Result<Problem, String> {
    let raw: RawProblem =
        serde_json::from_str(json_str).map_err(|e| format!("invalid problem JSON: {e}"))?;

    if !raw.l.is_finite() || raw.l <= 0.0 || raw.l.fract() != 0.0 {
        return Err(format!("L must be a positive integer, got {}", raw.l));
    }
    if !raw.w.is_finite() || raw.w <= 0.0 || raw.w.fract() != 0.0 {
        return Err(format!("W must be a positive integer, got {}", raw.w));
    }
    if raw.pieces.is_empty() {
        return Err("pieces list must not be empty".to_string());
    }

    let mut seen_ids = HashSet::with_capacity(raw.pieces.len());
    let mut pieces = Vec::with_capacity(raw.pieces.len());

    for rp in raw.pieces {
        if rp.id.is_empty() {
            return Err("piece id must not be empty".to_string());
        }
        if !seen_ids.insert(rp.id.clone()) {
            return Err(format!("duplicate piece id: {}", rp.id));
        }
        if rp.quantity == 0 {
            return Err(format!("piece {} has quantity 0", rp.id));
        }
        let shape = match (rp.vertices, rp.radius) {
            (Some(vs), None) => {
                if vs.len() < 3 {
                    return Err(format!("polygon {} has < 3 vertices", rp.id));
                }
                let vertices: Vec<Vec2> = vs
                    .into_iter()
                    .map(|[x, y]| Vec2::new(x, y))
                    .collect();
                if vertices.iter().any(|v| !v.x.is_finite() || !v.y.is_finite()) {
                    return Err(format!("polygon {} has non-finite coordinates", rp.id));
                }
                Shape::Polygon { vertices }
            }
            (None, Some(r)) => {
                if !r.is_finite() || r < 1.0 || r.fract() != 0.0 {
                    return Err(format!(
                        "circle {} radius must be an integer >= 1, got {r}",
                        rp.id
                    ));
                }
                Shape::Circle { radius: r }
            }
            (Some(_), Some(_)) => {
                return Err(format!(
                    "piece {} specifies both vertices and radius",
                    rp.id
                ));
            }
            (None, None) => {
                return Err(format!(
                    "piece {} must specify either vertices or radius",
                    rp.id
                ));
            }
        };
        pieces.push(PieceSpec {
            id: rp.id,
            quantity: rp.quantity,
            shape,
        });
    }

    Ok(Problem {
        length: raw.l,
        width: raw.w,
        pieces,
        constraints: Constraints::default(),
    })
}

pub fn read_solution(path: &Path) -> Result<Solution, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    read_solution_str(&text)
}

pub fn read_solution_str(json_str: &str) -> Result<Solution, String> {
    let raw: RawSolution =
        serde_json::from_str(json_str).map_err(|e| format!("invalid solution JSON: {e}"))?;

    let mut placements = Vec::with_capacity(raw.placements.len());
    for rp in raw.placements {
        let shape = match (rp.vertices, rp.center) {
            (Some(vs), None) => {
                let vertices: Vec<Vec2> = vs
                    .into_iter()
                    .map(|[x, y]| Vec2::new(x, y))
                    .collect();
                if vertices.iter().any(|v| !v.x.is_finite() || !v.y.is_finite()) {
                    return Err(format!(
                        "placement {} (set {}) has non-finite vertex",
                        rp.piece_id, rp.set_id
                    ));
                }
                PlacedShape::Polygon { vertices }
            }
            (None, Some([cx, cy])) => {
                if !cx.is_finite() || !cy.is_finite() {
                    return Err(format!(
                        "placement {} (set {}) has non-finite center",
                        rp.piece_id, rp.set_id
                    ));
                }
                PlacedShape::Circle {
                    center: Vec2::new(cx, cy),
                }
            }
            _ => {
                return Err(format!(
                    "placement {} (set {}) must have exactly one of vertices or center",
                    rp.piece_id, rp.set_id
                ));
            }
        };
        placements.push(Placement {
            set_id: rp.set_id,
            piece_id: rp.piece_id,
            shape,
        });
    }
    Ok(Solution { placements })
}

#[inline]
fn write_coord<W: Write>(w: &mut W, val: f64) -> std::io::Result<()> {
    let clean = if val == 0.0 { 0.0 } else { val };
    write!(w, "{clean:.10}")
}

fn write_json_escaped_str<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    let encoded = serde_json::to_string(s)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    w.write_all(encoded.as_bytes())
}

/// Writes solution JSON with fixed 10-decimal-place coordinates (never scientific notation)
/// via buffered I/O so even 25 MB layouts serialize in < 0.3s.
pub fn write_solution_to_writer<W: Write>(mut w: W, sol: &Solution) -> std::io::Result<()> {
    if sol.placements.is_empty() {
        return w.write_all(b"{\"placements\": []}\n");
    }
    w.write_all(b"{\"placements\": [\n")?;
    let last_idx = sol.placements.len() - 1;
    for (idx, p) in sol.placements.iter().enumerate() {
        write!(w, "  {{\"set_id\": {}, \"piece_id\": ", p.set_id)?;
        write_json_escaped_str(&mut w, &p.piece_id)?;
        match &p.shape {
            PlacedShape::Polygon { vertices } => {
                w.write_all(b", \"vertices\": [")?;
                for (vi, v) in vertices.iter().enumerate() {
                    if vi > 0 {
                        w.write_all(b",")?;
                    }
                    w.write_all(b"[")?;
                    write_coord(&mut w, v.x)?;
                    w.write_all(b",")?;
                    write_coord(&mut w, v.y)?;
                    w.write_all(b"]")?;
                }
                w.write_all(b"]}")?;
            }
            PlacedShape::Circle { center } => {
                w.write_all(b", \"center\": [")?;
                write_coord(&mut w, center.x)?;
                w.write_all(b", ")?;
                write_coord(&mut w, center.y)?;
                w.write_all(b"]}")?;
            }
        }
        if idx < last_idx {
            w.write_all(b",\n")?;
        } else {
            w.write_all(b"\n")?;
        }
    }
    w.write_all(b"]}\n")
}

pub fn write_solution(path: &Path, sol: &Solution) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
        }
    }
    let file = File::create(path)
        .map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let buf = BufWriter::with_capacity(256 * 1024, file);
    write_solution_to_writer(buf, sol)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

pub fn solution_to_string(sol: &Solution) -> String {
    let mut buf = Vec::with_capacity(1024);
    write_solution_to_writer(&mut buf, sol).expect("writing to Vec cannot fail");
    String::from_utf8(buf).expect("JSON output is valid UTF-8")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::RigidTransform;
    use std::path::PathBuf;
    use std::time::Instant;

    const SPEC_INPUT: &str = r#"{"L": 6000, "W": 1500, "pieces": [
      {"id": "R1", "quantity": 2, "vertices": [[0,0],[60,0],[60,80],[0,80]]},
      {"id": "C1", "quantity": 1, "radius": 50}]}"#;

    #[test]
    fn roundtrips_spec_r1_c1_examples_and_empty_n0() {
        let prob = read_problem_str(SPEC_INPUT).unwrap();
        assert_eq!(prob.length, 6000.0);
        assert_eq!(prob.width, 1500.0);
        assert_eq!(prob.pieces_per_set(), 3);

        let empty_json = solution_to_string(&Solution::empty());
        assert_eq!(empty_json.trim(), r#"{"placements": []}"#);
        assert_eq!(read_solution_str(&empty_json).unwrap().placements.len(), 0);

        // Build n = 1 example from problem statement:
        // R1 #1 identity; R1 #2 rotated 90 deg around centroid (30,40) placed at (140,30); C1 at (260,50)
        let r1 = &prob.pieces[0];
        let c1 = &prob.pieces[1];
        let p1 = Placement::from_transform_rounded(1, r1, RigidTransform::identity());
        let p2 = Placement::from_transform_rounded(
            1,
            r1,
            RigidTransform::around_pivot(
                std::f64::consts::FRAC_PI_2,
                Vec2::new(30.0, 40.0),
                Vec2::new(140.0, 30.0),
            ),
        );
        let p3 = Placement::from_transform_rounded(
            1,
            c1,
            RigidTransform::new(0.0, 260.0, 50.0),
        );

        let sol = Solution {
            placements: vec![p1, p2, p3],
        };
        let text = solution_to_string(&sol);
        assert!(!text.contains("e-") && !text.contains("e+") && !text.contains("E-") && !text.contains("E+"));

        let parsed = read_solution_str(&text).unwrap();
        assert_eq!(parsed.placements.len(), 3);
        if let PlacedShape::Polygon { vertices } = &parsed.placements[1].shape {
            let expected = [
                Vec2::new(180.0, 0.0),
                Vec2::new(180.0, 60.0),
                Vec2::new(100.0, 60.0),
                Vec2::new(100.0, 0.0),
            ];
            for (got, exp) in vertices.iter().zip(expected.iter()) {
                assert!(got.dist(*exp) < 1e-9, "got {got:?}, expected {exp:?}");
            }
        } else {
            panic!("expected polygon");
        }
    }

    #[test]
    fn formats_tiny_decimals_without_scientific_notation() {
        let sol = Solution {
            placements: vec![Placement {
                set_id: 1,
                piece_id: "C1".into(),
                shape: PlacedShape::Circle {
                    center: Vec2::new(1e-7, -0.0),
                },
            }],
        };
        let s = solution_to_string(&sol);
        assert!(s.contains("0.0000001000"), "unexpected output: {s}");
        assert!(s.contains("0.0000000000"), "unexpected output: {s}");
    }

    #[test]
    fn parses_all_1000_train_files_under_2_seconds() {
        let train_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("train");
        if !train_dir.exists() {
            return;
        }
        let start = Instant::now();
        let mut entries: Vec<_> = fs::read_dir(&train_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        entries.sort_by_key(|e| e.file_name());
        assert_eq!(entries.len(), 1000);

        for entry in &entries {
            let prob = read_problem(&entry.path()).unwrap();
            assert_eq!(prob.length, 6000.0);
            assert_eq!(prob.width, 1500.0);
            assert!(prob.pieces_per_set() >= 6);
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed.as_secs_f64() < 2.0,
            "parsing 1000 train files took {:.3}s (> 2.0s)",
            elapsed.as_secs_f64()
        );
    }

    #[test]
    fn parses_all_stress_tests() {
        let stress_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("stress_tests");
        if !stress_dir.exists() {
            return;
        }
        let entries: Vec<_> = fs::read_dir(&stress_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        assert!(entries.len() >= 50, "expected >= 50 stress tests, got {}", entries.len());
        for entry in entries {
            read_problem(&entry.path()).unwrap();
        }
    }
}
