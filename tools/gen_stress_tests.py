#!/usr/bin/env python3
"""Generate 52 synthetic hidden-spec stress tests in e:/Hackathon/stress_tests/."""

import json
import math
from pathlib import Path

L = 6000
W = 1500


def r6(v: float) -> float:
    val = round(float(v), 6)
    return 0.0 if val == 0.0 else val


def pts_r6(pts):
    return [[r6(x), r6(y)] for x, y in pts]


def signed_area(pts) -> float:
    n = len(pts)
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def ensure_ccw_positive(pts):
    pts = pts_r6(pts)
    # Shift so min_x, min_y >= 0
    min_x = min(p[0] for p in pts)
    min_y = min(p[1] for p in pts)
    pts = [[r6(x - min_x), r6(y - min_y)] for x, y in pts]
    if signed_area(pts) < 0:
        pts = list(reversed(pts))
    return pts


def rotate_pts(pts, deg: float):
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return ensure_ccw_positive([(c * x - s * y, s * x + c * y) for x, y in pts])


def rect(w: float, h: float):
    return ensure_ccw_positive([(0, 0), (w, 0), (w, h), (0, h)])


def l_shape(w: float, h: float, t: float):
    return ensure_ccw_positive([(0, 0), (w, 0), (w, t), (t, t), (t, h), (0, h)])


def u_shape(w: float, h: float, t: float):
    return ensure_ccw_positive(
        [(0, 0), (w, 0), (w, h), (w - t, h), (w - t, t), (t, t), (t, h), (0, h)]
    )


def t_shape(w: float, h: float, stem: float, bar: float):
    x0 = 0.5 * (w - stem)
    x1 = x0 + stem
    return ensure_ccw_positive(
        [(x0, 0), (x1, 0), (x1, h - bar), (w, h - bar), (w, h), (0, h), (0, h - bar), (x0, h - bar)]
    )


def star_poly(k_points: int, r_outer: float, r_inner: float, phase_deg: float = 0.0):
    n = 2 * k_points
    pts = []
    for i in range(n):
        ang = math.radians(phase_deg) + 2.0 * math.pi * i / n
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((r * math.cos(ang), r * math.sin(ang)))
    return ensure_ccw_positive(pts)


def wavy_gear(num_vertices: int, r_base: float, amp: float, waves: int):
    pts = []
    for i in range(num_vertices):
        ang = 2.0 * math.pi * i / num_vertices
        r = r_base + amp * math.sin(waves * ang)
        pts.append((r * math.cos(ang), r * math.sin(ang)))
    return ensure_ccw_positive(pts)


def comb_poly(w: float, h: float, teeth: int, slit_w: float):
    # Multi-tooth comb with narrow slits (tests Minkowski concave safety when slit_w < 1.0)
    pts = [(0.0, 0.0), (w, 0.0), (w, h)]
    step = w / teeth
    tooth_w = step - slit_w
    for t in range(teeth - 1, -1, -1):
        x_right = t * step + tooth_w + slit_w * 0.5
        x_left = t * step + slit_w * 0.5
        if t < teeth - 1:
            pts.append((x_right + slit_w, h))
            pts.append((x_right + slit_w, h * 0.35))
            pts.append((x_right, h * 0.35))
        pts.append((x_right, h))
        pts.append((x_left, h))
    pts.append((0.0, h))
    # Simpler clean non-self-intersecting comb from left to right along top:
    pts = [(0.0, 0.0), (w, 0.0)]
    cur_x = w
    for t in range(teeth):
        t_right = w - t * step
        t_left = t_right - tooth_w
        pts.append((t_right, h))
        pts.append((t_left, h))
        if t < teeth - 1:
            s_left = t_left - slit_w
            pts.append((t_left, h * 0.3))
            pts.append((s_left, h * 0.3))
    pts.append((0.0, h))
    return ensure_ccw_positive(pts)


def seg_intersect(a1, a2, b1, b2) -> bool:
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def on_seg(p, a, b):
        return (
            min(a[0], b[0]) - 1e-9 <= p[0] <= max(a[0], b[0]) + 1e-9
            and min(a[1], b[1]) - 1e-9 <= p[1] <= max(a[1], b[1]) + 1e-9
            and abs(cross(a, b, p)) <= 1e-8
        )

    o1 = cross(a1, a2, b1)
    o2 = cross(a1, a2, b2)
    o3 = cross(b1, b2, a1)
    o4 = cross(b1, b2, a2)
    if ((o1 > 1e-9 and o2 < -1e-9) or (o1 < -1e-9 and o2 > 1e-9)) and (
        (o3 > 1e-9 and o4 < -1e-9) or (o3 < -1e-9 and o4 > 1e-9)
    ):
        return True
    if on_seg(b1, a1, a2) or on_seg(b2, a1, a2) or on_seg(a1, b1, b2) or on_seg(a2, b1, b2):
        return True
    return False


def validate_problem(prob: dict, name: str):
    assert prob["L"] == L and prob["W"] == W, name
    pcs = prob["pieces"]
    assert 1 <= len(pcs) <= 30, f"{name}: types={len(pcs)}"
    tot_q = sum(p["quantity"] for p in pcs)
    assert 1 <= tot_q <= 40, f"{name}: total_q={tot_q}"
    ids = set()
    for p in pcs:
        assert p["id"] not in ids, f"{name}: dup {p['id']}"
        ids.add(p["id"])
        assert p["quantity"] >= 1
        if "radius" in p:
            assert "vertices" not in p
            assert isinstance(p["radius"], int) and p["radius"] >= 1, f"{name}: bad radius"
        else:
            vs = p["vertices"]
            m = len(vs)
            assert 3 <= m <= 256, f"{name}: vertices={m}"
            assert signed_area(vs) > 1e-3, f"{name}: non-CCW area={signed_area(vs)}"
            for i in range(m):
                a1, a2 = vs[i], vs[(i + 1) % m]
                assert math.hypot(a2[0] - a1[0], a2[1] - a1[1]) > 1e-6, f"{name}: zero edge"
                for j in range(i + 2, m):
                    if i == 0 and j == m - 1:
                        continue
                    b1, b2 = vs[j], vs[(j + 1) % m]
                    assert not seg_intersect(a1, a2, b1, b2), f"{name}: self-intersection ({i},{j})"


def build_all_cases():
    cases = []

    # Group 1 (00..07): Circles pure & mixed
    cases.append(("00_spec_example_r1_c1", [
        {"id": "R1", "quantity": 2, "vertices": rect(60, 80)},
        {"id": "C1", "quantity": 1, "radius": 50},
    ]))
    cases.append(("01_pure_circles_uniform", [
        {"id": "C120", "quantity": 6, "radius": 120},
    ]))
    cases.append(("02_pure_circles_apollonian", [
        {"id": "C200", "quantity": 2, "radius": 200},
        {"id": "C90", "quantity": 4, "radius": 90},
        {"id": "C35", "quantity": 8, "radius": 35},
        {"id": "C12", "quantity": 10, "radius": 12},
    ]))
    cases.append(("03_tiny_radius_1_circles", [
        {"id": "R_MAIN", "quantity": 4, "vertices": rect(300, 220)},
        {"id": "C_TINY", "quantity": 20, "radius": 1},
    ]))
    cases.append(("04_giant_tight_circle_r749", [
        {"id": "C749", "quantity": 1, "radius": 749},
        {"id": "C100", "quantity": 4, "radius": 100},
    ]))
    cases.append(("05_circles_in_u_cavities", [
        {"id": "U_BIG", "quantity": 2, "vertices": u_shape(340, 300, 55)},
        {"id": "C_IN", "quantity": 2, "radius": 95},
        {"id": "C_SM", "quantity": 4, "radius": 30},
    ]))
    cases.append(("06_multi_circle_garment_buttons", [
        {"id": "PANEL", "quantity": 2, "vertices": l_shape(420, 260, 110)},
        {"id": "BTN_L", "quantity": 6, "radius": 25},
        {"id": "BTN_S", "quantity": 12, "radius": 8},
    ]))
    cases.append(("07_hex_pack_circles_15", [
        {"id": "C85", "quantity": 15, "radius": 85},
    ]))

    # Group 2 (08..17): Deeply concave polygons (L, U, C, T, stars, combs)
    cases.append(("08_interlocking_l_shapes", [
        {"id": "L_A", "quantity": 4, "vertices": l_shape(320, 320, 90)},
        {"id": "L_B", "quantity": 4, "vertices": l_shape(210, 180, 60)},
    ]))
    cases.append(("09_deep_u_with_inserts", [
        {"id": "U1", "quantity": 2, "vertices": u_shape(400, 360, 60)},
        {"id": "FILL_R", "quantity": 2, "vertices": rect(260, 270)},
        {"id": "TAB", "quantity": 4, "vertices": rect(70, 35)},
    ]))
    cases.append(("10_interlocking_t_tetromino", [
        {"id": "T1", "quantity": 6, "vertices": t_shape(280, 240, 90, 80)},
    ]))
    cases.append(("11_five_point_stars", [
        {"id": "STAR5", "quantity": 4, "vertices": star_poly(5, 220, 85)},
        {"id": "WEDGE", "quantity": 6, "vertices": ensure_ccw_positive([(0, 0), (110, 25), (25, 110)])},
    ]))
    cases.append(("12_eight_point_deep_stars", [
        {"id": "STAR8", "quantity": 3, "vertices": star_poly(8, 260, 95, 11.0)},
        {"id": "C_FILL", "quantity": 6, "radius": 38},
    ]))
    cases.append(("13_comb_wide_slots", [
        {"id": "COMB", "quantity": 2, "vertices": comb_poly(450, 240, 4, 45.0)},
        {"id": "TOOTH_BAR", "quantity": 6, "vertices": rect(38, 145)},
    ]))
    cases.append(("14_c_frame_nested_rings", [
        {"id": "C_OUTER", "quantity": 2, "vertices": u_shape(460, 420, 55)},
        {"id": "C_MID", "quantity": 2, "vertices": u_shape(330, 300, 50)},
        {"id": "CORE", "quantity": 2, "vertices": rect(200, 180)},
    ]))
    cases.append(("15_hook_and_pocket", [
        {"id": "HOOK", "quantity": 4, "vertices": ensure_ccw_positive([
            (0, 0), (300, 0), (300, 220), (120, 220), (120, 150), (230, 150), (230, 70), (70, 70), (70, 260), (0, 260)
        ])},
        {"id": "BLOCK", "quantity": 4, "vertices": rect(130, 65)},
    ]))
    cases.append(("16_chevron_concave_arrows", [
        {"id": "CHEV", "quantity": 8, "vertices": ensure_ccw_positive([
            (0, 0), (220, 90), (440, 0), (440, 110), (220, 200), (0, 110)
        ])},
    ]))
    cases.append(("17_cross_plus_concave_corners", [
        {"id": "PLUS", "quantity": 4, "vertices": ensure_ccw_positive([
            (90, 0), (190, 0), (190, 90), (280, 90), (280, 190), (190, 190),
            (190, 280), (90, 280), (90, 190), (0, 190), (0, 90), (90, 90)
        ])},
        {"id": "CORNER_SQ", "quantity": 8, "vertices": rect(82, 82)},
    ]))

    # Group 3 (18..24): Mandatory odd-angle continuous rotation cases
    for idx, deg in enumerate([17.0, 29.5, 37.0, 53.130102, 61.8, 73.25, 11.4]):
        num = 18 + idx
        cases.append((f"{num:02d}_odd_angle_{int(deg)}deg", [
            {"id": "TILT_BAR", "quantity": 4, "vertices": rotate_pts(rect(520, 140), deg)},
            {"id": "TILT_L", "quantity": 3, "vertices": rotate_pts(l_shape(310, 240, 80), deg + 23.0)},
            {"id": "TILT_TRI", "quantity": 3, "vertices": rotate_pts([(0, 0), (240, 0), (0, 170)], deg - 19.0)},
        ]))

    # Group 4 (25..31): Max-spec stress (30 types, 40 pieces, 256 vertices)
    cases.append(("25_max_256_vertices_gears", [
        {"id": "GEAR256_A", "quantity": 2, "vertices": wavy_gear(256, 210, 28, 12)},
        {"id": "GEAR256_B", "quantity": 2, "vertices": wavy_gear(256, 150, 22, 9)},
        {"id": "C_PIN", "quantity": 4, "radius": 32},
    ]))
    cases.append(("26_max_30_types_40_pieces", [
        {
            "id": f"P{t:02d}",
            "quantity": 2 if t < 10 else 1,
            "vertices": rotate_pts(rect(110 + (t % 7) * 22, 65 + (t % 5) * 18), (t * 13.0) % 90.0),
        }
        for t in range(30)
    ]))
    cases.append(("27_all_256_vertices_heavy_set", [
        {"id": f"WAVY_{k}", "quantity": 2, "vertices": wavy_gear(256, 120 + k * 20, 15 + k * 2, 6 + k)}
        for k in range(6)
    ]))
    cases.append(("28_30_mixed_types_polygons_and_circles", [
        {"id": f"C_{t:02d}", "quantity": 1, "radius": 20 + t * 3} if t % 3 == 0 else
        {"id": f"L_{t:02d}", "quantity": 1, "vertices": l_shape(120 + t * 4, 100 + t * 3, 35)}
        for t in range(30)
    ]))
    cases.append(("29_40_pieces_concave_stars_128v", [
        {"id": "STAR64", "quantity": 10, "vertices": wavy_gear(128, 95, 25, 8)},
        {"id": "PAD", "quantity": 30, "vertices": rect(45, 30)},
    ]))
    cases.append(("30_256v_long_curved_trouser_seam", [
        {"id": "SEAM256", "quantity": 4, "vertices": ensure_ccw_positive(
            [(500.0 * i / 127.0, 15.0 * math.sin(3.0 * i / 127.0)) for i in range(128)]
            + [(500.0 * (127 - i) / 127.0, 130.0 + 18.0 * math.cos(2.5 * i / 127.0)) for i in range(128)]
        )},
        {"id": "POCKET", "quantity": 4, "vertices": rect(140, 95)},
    ]))
    cases.append(("31_max_40_triangles_varied", [
        {"id": f"TRI_{k}", "quantity": 4, "vertices": rotate_pts([(0, 0), (180 + k * 15, 0), (40, 120 + k * 10)], k * 19.0)}
        for k in range(10)
    ]))

    # Group 5 (32..39): Extreme n (n = 0, n = 1, n = 60+)
    cases.append(("32_n0_circle_too_wide_r751", [
        {"id": "C_OVER", "quantity": 1, "radius": 751},
    ]))
    cases.append(("33_n0_rod_exceeds_diagonal", [
        {"id": "ROD_6250", "quantity": 1, "vertices": rect(6250, 40)},
    ]))
    cases.append(("34_n0_square_1502_too_tall", [
        {"id": "SQ_1502", "quantity": 1, "vertices": rect(1502, 1502)},
    ]))
    cases.append(("35_n1_exact_tight_sheet", [
        {"id": "BIG_A", "quantity": 1, "vertices": rect(3500, 1496)},
        {"id": "BIG_B", "quantity": 1, "vertices": rect(2490, 1496)},
    ]))
    cases.append(("36_n1_diagonal_long_beam", [
        # Fits only diagonally inside 6000 x 1500 (diagonal ~ 6184.66 mm)!
        {"id": "DIAG_BEAM", "quantity": 1, "vertices": rect(6040, 80)},
    ]))
    cases.append(("37_high_n_70_plus_small_sets", [
        {"id": "SM_L", "quantity": 4, "vertices": l_shape(140, 120, 45)},
        {"id": "SM_R", "quantity": 8, "vertices": rect(65, 45)},
        {"id": "SM_C", "quantity": 8, "radius": 18},
    ]))
    cases.append(("38_high_n_1500_total_pieces", [
        {"id": "MICRO_A", "quantity": 20, "vertices": rect(60, 42)},
        {"id": "MICRO_B", "quantity": 20, "vertices": ensure_ccw_positive([(0, 0), (55, 0), (28, 46)])},
    ]))
    cases.append(("39_n1_two_set_impossible_by_area", [
        {"id": "HALF_PLUS", "quantity": 2, "vertices": rect(2300, 1100)},
    ]))

    # Group 6 (40..45): Geometric traps (collinear chains, micro edges 0.05mm, narrow slits < 1mm, chiral pairs)
    collinear_rect = (
        [(i * 20.0, 0.0) for i in range(15)]
        + [(300.0, j * 20.0) for j in range(10)]
        + [(300.0 - i * 20.0, 200.0) for i in range(15)]
        + [(0.0, 200.0 - j * 20.0) for j in range(10)]
    )
    cases.append(("40_heavy_collinear_vertices", [
        {"id": "COLLIN_R", "quantity": 6, "vertices": ensure_ccw_positive(collinear_rect)},
    ]))
    # Micro-edge 0.05 mm chamfered rectangle
    cases.append(("41_micro_edges_0p05mm", [
        {"id": "CHAMFER", "quantity": 6, "vertices": ensure_ccw_positive([
            (0.05, 0.0), (239.95, 0.0), (240.0, 0.05), (240.0, 159.95),
            (239.95, 160.0), (0.05, 160.0), (0.0, 159.95), (0.0, 0.05)
        ])},
    ]))
    # Narrow 0.35 mm slits (< 1 mm) to stress-test Minkowski concave bound safety
    cases.append(("42_narrow_slits_0p35mm_comb", [
        {"id": "SLIT_COMB", "quantity": 4, "vertices": comb_poly(360, 220, 6, 0.35)},
    ]))
    # Chiral left/right garment pair (mirror reflections as separate piece IDs; solver must NOT flip!)
    left_boot = [(0, 0), (260, 0), (260, 95), (110, 95), (110, 310), (0, 310)]
    right_boot = [(-x, y) for x, y in left_boot]
    cases.append(("43_chiral_mirror_left_right_boots", [
        {"id": "BOOT_LEFT", "quantity": 3, "vertices": ensure_ccw_positive(left_boot)},
        {"id": "BOOT_RIGHT", "quantity": 3, "vertices": ensure_ccw_positive(right_boot)},
    ]))
    # Thin spike needles
    cases.append(("44_sharp_acute_needles", [
        {"id": "NEEDLE", "quantity": 10, "vertices": ensure_ccw_positive([(0, 0), (480, 14), (0, 28)])},
        {"id": "DISC", "quantity": 5, "radius": 65},
    ]))
    # Near-1mm gap calibration blocks (1499 mm height -> exact 0.5mm margin top/bottom, or 2 pieces 749.5 + 1 + 749.5 = 1500!)
    cases.append(("45_exact_1mm_vertical_stack_749p5", [
        {"id": "EXACT_HALF", "quantity": 2, "vertices": rect(599.0, 749.5)},
    ]))

    # Group 7 (46..51): Realistic hybrid garment + circles + concave stress
    for k in range(6):
        num = 46 + k
        cases.append((f"{num:02d}_hybrid_garment_finals_sim_{k}", [
            {"id": "LEG_A", "quantity": 2, "vertices": rotate_pts(wavy_gear(64, 175 + k * 8, 22, 5), k * 17.0)},
            {"id": "YOKE_U", "quantity": 2, "vertices": rotate_pts(u_shape(260, 210, 48), k * 23.0)},
            {"id": "GUSSET_L", "quantity": 4, "vertices": l_shape(130, 115, 38)},
            {"id": "PATCH_C", "quantity": 4, "radius": 34 + k * 3},
            {"id": "LOOP", "quantity": 6, "vertices": rect(75, 22)},
        ]))

    return cases


def main():
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "stress_tests"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = build_all_cases()
    assert len(cases) >= 50, f"expected >= 50 stress tests, got {len(cases)}"

    for name, pieces in cases:
        prob = {"L": L, "W": W, "pieces": pieces}
        validate_problem(prob, name)
        out_path = out_dir / f"stress_{name}.json"
        out_path.write_text(json.dumps(prob, separators=(",", ":")), encoding="utf-8")

    print(f"Generated and validated {len(cases)} stress tests in {out_dir}")


if __name__ == "__main__":
    main()
