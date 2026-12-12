#!/usr/bin/env python3
"""
Scalable Live Evaluation Dashboard Server for 1,000+ fabric-nest datasets.
Pure Python 3 stdlib (zero external dependencies, 100% offline).

Why a local server instead of a single static HTML?
- Embedding 1,000 full polygon layouts into one HTML file would exceed ~500 MB and crash browsers.
- This server indexes all 1,000 problems & solved outputs in memory (< 2s) and lazy-loads
  only the selected layout via `/api/layout?file=...` in ~15 ms.
- Supports LIVE progress monitoring while `fabric-nest.exe --dir train out_1000` is running!
"""

import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def polygon_area(verts):
    n = len(verts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def compute_problem_meta(prob: dict):
    L = float(prob["L"])
    W = float(prob["W"])
    set_area = 0.0
    pieces_per_set = 0
    piece_info = {}
    for p in prob["pieces"]:
        pid = p["id"]
        qty = int(p["quantity"])
        pieces_per_set += qty
        if "radius" in p and p["radius"] is not None:
            r = float(p["radius"])
            area = math.pi * r * r
            piece_info[pid] = {"type": "circle", "radius": r, "area": area, "qty": qty}
        else:
            verts = p["vertices"]
            area = polygon_area(verts)
            piece_info[pid] = {"type": "polygon", "n_verts": len(verts), "area": area, "qty": qty}
        set_area += area * qty
    return {
        "L": L,
        "W": W,
        "sheet_area": L * W,
        "set_area": set_area,
        "pieces_per_set": pieces_per_set,
        "piece_types": len(prob["pieces"]),
        "piece_info": piece_info,
    }


def analyze_solution_full(prob_meta: dict, sol: dict, bins: int = 24):
    L = prob_meta["L"]
    W = prob_meta["W"]
    placements = sol.get("placements", [])
    set_ids = sorted({int(pl["set_id"]) for pl in placements})
    n_sets = len(set_ids)
    used_area = n_sets * prob_meta["set_area"]
    wa = max(0.0, prob_meta["sheet_area"] - used_area)
    util = (used_area / prob_meta["sheet_area"]) * 100.0 if prob_meta["sheet_area"] > 0 else 0.0

    max_x = 0.0
    bin_w = L / bins
    bin_area = bin_w * W
    bin_used = [0.0] * bins

    compact_placements = []
    for pl in placements:
        sid = int(pl["set_id"])
        pid = pl["piece_id"]
        pinfo = prob_meta["piece_info"].get(pid, {"area": 0.0, "type": "polygon"})
        area = pinfo["area"]
        if "vertices" in pl and pl["vertices"] is not None:
            verts = pl["vertices"]
            xs = [v[0] for v in verts]
            ys = [v[1] for v in verts]
            min_x, mx = min(xs), max(xs)
            min_y, my = min(ys), max(ys)
            if mx > max_x:
                max_x = mx
            b0 = max(0, min(bins - 1, int(min_x / bin_w)))
            b1 = max(0, min(bins - 1, int(mx / bin_w)))
            span_b = max(1, b1 - b0 + 1)
            for b in range(b0, b1 + 1):
                bin_used[b] += area / span_b
            pts = [[round(v[0], 2), round(v[1], 2)] for v in verts]
            compact_placements.append({
                "s": sid, "p": pid, "t": "p", "v": pts, "a": round(area, 1),
                "bb": [round(min_x, 1), round(min_y, 1), round(mx, 1), round(my, 1)],
            })
        elif "center" in pl and pl["center"] is not None:
            cx, cy = pl["center"]
            r = pinfo.get("radius", 1.0)
            min_x, mx = cx - r, cx + r
            if mx > max_x:
                max_x = mx
            b0 = max(0, min(bins - 1, int(min_x / bin_w)))
            b1 = max(0, min(bins - 1, int(mx / bin_w)))
            span_b = max(1, b1 - b0 + 1)
            for b in range(b0, b1 + 1):
                bin_used[b] += area / span_b
            compact_placements.append({
                "s": sid, "p": pid, "t": "c", "c": [round(cx, 2), round(cy, 2)],
                "r": round(r, 2), "a": round(area, 1),
                "bb": [round(cx - r, 1), round(cy - r, 1), round(cx + r, 1), round(cy + r, 1)],
            })

    density = [round(min(100.0, (u / bin_area) * 100.0), 1) for u in bin_used]
    return {
        "n": n_sets,
        "wa": round(wa, 2),
        "util": round(util, 2),
        "used_max_x": round(max_x, 1),
        "tail_slack": round(max(0.0, L - max_x), 1),
        "count": len(placements),
        "density": density,
        "placements": compact_placements,
    }


def summarize_solution_fast(prob_meta: dict, sol_path: Path):
    """Lightweight summary (no polygon export) so 1,000 files index in < 1.5s."""
    sol = json.loads(sol_path.read_text(encoding="utf-8"))
    placements = sol.get("placements", [])
    set_ids = {int(pl["set_id"]) for pl in placements}
    n_sets = len(set_ids)
    used_area = n_sets * prob_meta["set_area"]
    wa = max(0.0, prob_meta["sheet_area"] - used_area)
    util = (used_area / prob_meta["sheet_area"]) * 100.0 if prob_meta["sheet_area"] > 0 else 0.0
    max_x = 0.0
    for pl in placements:
        if "vertices" in pl and pl["vertices"]:
            mx = max(v[0] for v in pl["vertices"])
            if mx > max_x:
                max_x = mx
        elif "center" in pl and pl["center"]:
            r = prob_meta["piece_info"].get(pl["piece_id"], {}).get("radius", 1.0)
            mx = pl["center"][0] + r
            if mx > max_x:
                max_x = mx
    return {
        "n": n_sets,
        "wa": round(wa, 2),
        "util": round(util, 2),
        "used_max_x": round(max_x, 1),
        "count": len(placements),
    }


class DatasetIndex:
    def __init__(self, input_dir: Path, out_dirs: list[Path], baseline_dir: Path | None):
        self.input_dir = input_dir
        self.out_dirs = out_dirs
        self.baseline_dir = baseline_dir
        self.lock = threading.Lock()
        self.prob_meta_cache: dict[str, dict] = {}
        self.sol_cache: dict[str, tuple[float, dict]] = {}  # key -> (mtime, summary)
        self.base_cache: dict[str, tuple[float, dict]] = {}
        self.file_names: list[str] = sorted(p.name for p in input_dir.glob("*.json"))
        self._preload_problems()

    def _preload_problems(self):
        t0 = time.time()
        for name in self.file_names:
            prob = json.loads((self.input_dir / name).read_text(encoding="utf-8"))
            self.prob_meta_cache[name] = compute_problem_meta(prob)
        print(f"[Dashboard] Indexed {len(self.file_names)} input datasets in {time.time() - t0:.2f}s")

    def _find_output_file(self, name: str) -> tuple[Path | None, str]:
        for d in self.out_dirs:
            p = d / name
            if p.exists():
                return p, d.name
        return None, ""

    def get_summary(self):
        with self.lock:
            rows = []
            solved = 0
            total_n = 0
            total_wa = 0.0
            sum_util = 0.0
            base_n_sum = 0
            base_util_sum = 0.0
            base_matched = 0
            hist = [0] * 7  # <50, 50-60, 60-65, 65-70, 70-75, 75-80, >=80

            for name in self.file_names:
                meta = self.prob_meta_cache[name]
                ub = int(meta["sheet_area"] // meta["set_area"]) if meta["set_area"] > 0 else 0
                out_path, src_dir = self._find_output_file(name)
                cur = None
                if out_path is not None:
                    mtime = out_path.stat().st_mtime
                    ckey = f"{src_dir}/{name}"
                    cached = self.sol_cache.get(ckey)
                    if cached and cached[0] == mtime:
                        cur = cached[1]
                    else:
                        try:
                            cur = summarize_solution_fast(meta, out_path)
                            self.sol_cache[ckey] = (mtime, cur)
                        except Exception:
                            cur = None

                base = None
                if self.baseline_dir is not None:
                    bp = self.baseline_dir / name
                    if bp.exists():
                        bmtime = bp.stat().st_mtime
                        bc = self.base_cache.get(name)
                        if bc and bc[0] == bmtime:
                            base = bc[1]
                        else:
                            try:
                                base = summarize_solution_fast(meta, bp)
                                self.base_cache[name] = (bmtime, base)
                            except Exception:
                                base = None

                if cur is not None:
                    solved += 1
                    total_n += cur["n"]
                    total_wa += cur["wa"]
                    u = cur["util"]
                    sum_util += u
                    if u < 50: hist[0] += 1
                    elif u < 60: hist[1] += 1
                    elif u < 65: hist[2] += 1
                    elif u < 70: hist[3] += 1
                    elif u < 75: hist[4] += 1
                    elif u < 80: hist[5] += 1
                    else: hist[6] += 1
                    if base is not None:
                        base_matched += 1
                        base_n_sum += base["n"]
                        base_util_sum += base["util"]

                rows.append({
                    "name": name,
                    "src": src_dir,
                    "pieces": meta["pieces_per_set"],
                    "ub": ub,
                    "n": cur["n"] if cur else None,
                    "util": cur["util"] if cur else None,
                    "wa": cur["wa"] if cur else None,
                    "max_x": cur["used_max_x"] if cur else None,
                    "base_n": base["n"] if base else None,
                    "base_util": base["util"] if base else None,
                })

            return {
                "total_files": len(self.file_names),
                "solved_files": solved,
                "out_dirs": [str(d) for d in self.out_dirs],
                "total_n": total_n,
                "avg_util": round(sum_util / solved, 2) if solved else 0.0,
                "total_wa_m": round(total_wa / 1e6, 2),
                "base_matched": base_matched,
                "base_total_n": base_n_sum,
                "base_avg_util": round(base_util_sum / base_matched, 2) if base_matched else 0.0,
                "hist": hist,
                "rows": rows,
            }

    def get_layout(self, name: str):
        if name not in self.prob_meta_cache:
            return None
        meta = self.prob_meta_cache[name]
        out_path, src_dir = self._find_output_file(name)
        new_data = None
        if out_path is not None and out_path.exists():
            sol = json.loads(out_path.read_text(encoding="utf-8"))
            new_data = analyze_solution_full(meta, sol)
        base_data = None
        if self.baseline_dir is not None:
            bp = self.baseline_dir / name
            if bp.exists():
                sol_b = json.loads(bp.read_text(encoding="utf-8"))
                base_data = analyze_solution_full(meta, sol_b)
        return {
            "name": name,
            "src": src_dir,
            "meta": {
                "L": meta["L"], "W": meta["W"],
                "set_area": round(meta["set_area"], 2),
                "pieces_per_set": meta["pieces_per_set"],
                "piece_types": meta["piece_types"],
            },
            "new": new_data,
            "base": base_data,
        }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>fabric-nest — 1,000-Dataset Live Output Dashboard</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --panel2: #0b1220; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --green: #22c55e; --red: #ef4444; --amber: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    padding: 12px 20px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  header h1 { font-size: 17px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 11px; background: rgba(56,189,248,0.15); color: var(--accent); padding: 3px 9px; border-radius: 999px; border: 1px solid rgba(56,189,248,0.35); }
  .sub { font-size: 12px; color: var(--muted); }

  .top-grid { display: grid; grid-template-columns: 2fr 1.2fr; gap: 12px; padding: 12px 20px; }
  @media (max-width: 1050px) { .top-grid { grid-template-columns: 1fr; } }
  .kpi-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px; }
  .kpi .lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .kpi .val { font-size: 21px; font-weight: 700; margin-top: 3px; font-variant-numeric: tabular-nums; }
  .kpi .sub2 { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
  .prog-track { height: 7px; background: var(--panel2); border-radius: 999px; overflow: hidden; margin-top: 6px; }
  .prog-fill { height: 100%; background: linear-gradient(90deg, #38bdf8, #22c55e); transition: width 0.3s; }

  .hist-card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 11px 14px; }
  .hist-title { font-size: 12px; color: var(--muted); margin-bottom: 8px; display: flex; justify-content: space-between; }
  .hist-bars { display: grid; grid-template-columns: repeat(7, 1fr); gap: 6px; height: 64px; align-items: end; }
  .h-col { height: 100%; display: flex; flex-direction: column; justify-content: flex-end; align-items: center; gap: 2px; }
  .h-bar { width: 100%; border-radius: 4px 4px 0 0; min-height: 2px; }
  .h-cnt { font-size: 10px; color: var(--text); font-weight: 600; }
  .h-lbls { display: grid; grid-template-columns: repeat(7, 1fr); gap: 6px; text-align: center; font-size: 10px; color: var(--muted); margin-top: 4px; }

  .main { display: grid; grid-template-columns: 430px 1fr; gap: 12px; padding: 0 20px 20px 20px; align-items: start; }
  @media (max-width: 1150px) { .main { grid-template-columns: 1fr; } }

  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  .card-head { padding: 10px 12px; border-bottom: 1px solid var(--border); background: rgba(15,23,42,0.45); display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; }
  .card-head h2 { font-size: 13.5px; }

  .filter-bar { display: flex; gap: 6px; padding: 8px 12px; border-bottom: 1px solid var(--border); background: var(--panel2); flex-wrap: wrap; }
  input.inp, select.inp {
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    padding: 5px 8px; border-radius: 6px; font-size: 12px; outline: none;
  }
  input.inp:focus { border-color: var(--accent); }
  .btn {
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 6px; cursor: pointer; font-size: 12px;
  }
  .btn:hover { border-color: var(--accent); color: var(--accent); }
  .btn.active { background: rgba(56,189,248,0.2); border-color: var(--accent); color: var(--accent); }

  .table-wrap { max-height: 560px; overflow-y: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  th { position: sticky; top: 0; background: #162032; color: var(--muted); text-align: left; padding: 7px 8px; cursor: pointer; border-bottom: 1px solid var(--border); user-select: none; }
  td { padding: 6.5px 8px; border-bottom: 1px solid rgba(51,65,85,0.45); }
  tr.row { cursor: pointer; }
  tr.row:hover { background: rgba(56,189,248,0.08); }
  tr.row.active { background: rgba(56,189,248,0.2); }
  .pos { color: var(--green); } .neg { color: var(--red); } .neu { color: var(--muted); }
  .pill { font-size: 10px; padding: 1px 6px; border-radius: 4px; background: rgba(148,163,184,0.15); color: var(--muted); }
  .pill.ok { background: rgba(34,197,94,0.15); color: var(--green); }

  .pager { display: flex; justify-content: space-between; align-items: center; padding: 8px 12px; border-top: 1px solid var(--border); font-size: 12px; color: var(--muted); }

  .toolbar { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; padding: 9px 12px; border-bottom: 1px solid var(--border); background: var(--panel2); font-size: 12px; }
  label.chk { display: inline-flex; align-items: center; gap: 4px; color: var(--muted); cursor: pointer; }
  .viewer-box { position: relative; background: #f8fafc; height: 430px; overflow: hidden; cursor: grab; user-select: none; }
  .viewer-box:active { cursor: grabbing; }
  #fabricSvg { width: 100%; height: 100%; display: block; }
  .empty-state { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; color: #475569; gap: 8px; font-size: 14px; }

  .stats-bar { display: grid; grid-template-columns: repeat(auto-fit, minmax(125px, 1fr)); gap: 8px; padding: 10px 12px; border-top: 1px solid var(--border); background: var(--panel2); }
  .ms .ml { font-size: 11px; color: var(--muted); }
  .ms .mv { font-size: 14.5px; font-weight: 700; font-variant-numeric: tabular-nums; }

  .density-sec { padding: 10px 12px; border-top: 1px solid var(--border); }
  .d-bars { display: grid; grid-template-columns: repeat(24, 1fr); gap: 3px; height: 60px; align-items: end; margin-top: 6px; }
  .d-bar { width: 100%; border-radius: 3px 3px 0 0; min-height: 2px; }
  .d-axis { display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); margin-top: 4px; }

  .tooltip { position: fixed; pointer-events: none; z-index: 999; background: rgba(15,23,42,0.95); color: #f8fafc; border: 1px solid var(--accent); border-radius: 8px; padding: 8px 10px; font-size: 12px; display: none; box-shadow: 0 8px 24px rgba(0,0,0,0.45); }
</style>
</head>
<body>

<header>
  <div>
    <h1>fabric-nest <span class="badge">1,000-Dataset Live Output Monitor</span></h1>
    <div class="sub" id="subTitle">Đang kết nối dữ liệu 1.000 bộ rập...</div>
  </div>
  <div style="display:flex; gap:8px; align-items:center;">
    <label class="chk"><input type="checkbox" id="chkAutoRefresh"> Auto-refresh (5s)</label>
    <button class="btn" id="btnRefresh">↻ Làm mới</button>
    <button class="btn" id="btnExportCsv">⬇ Xuất CSV 1000 bộ</button>
  </div>
</header>

<section class="top-grid">
  <div class="kpi-row" id="kpiRow"></div>
  <div class="hist-card">
    <div class="hist-title"><span>Phân bố hiệu suất vải (Util %) trên các bộ đã giải</span><span id="histNote"></span></div>
    <div class="hist-bars" id="histBars"></div>
    <div class="h-lbls"><span>&lt;50</span><span>50-60</span><span>60-65</span><span>65-70</span><span>70-75</span><span>75-80</span><span>&ge;80%</span></div>
  </div>
</section>

<main class="main">
  <div class="card">
    <div class="card-head">
      <h2>Danh sách 1.000 bộ (<span id="shownCount">0</span>)</h2>
    </div>
    <div class="filter-bar">
      <input type="text" class="inp" id="searchInp" placeholder="Tìm set_000..." style="flex:1; min-width:110px;">
      <select class="inp" id="statusFilter">
        <option value="all">Tất cả (1000)</option>
        <option value="solved">Đã giải</option>
        <option value="unsolved">Chưa giải</option>
        <option value="high">Util ≥ 70%</option>
        <option value="low">Util &lt; 65%</option>
      </select>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th data-sort="name">File</th>
            <th data-sort="n">n / ub</th>
            <th data-sort="util">Util %</th>
            <th data-sort="delta">Δn</th>
            <th>Nguồn</th>
          </tr>
        </thead>
        <tbody id="tbody"></tbody>
      </table>
    </div>
    <div class="pager">
      <button class="btn" id="pgPrev">← Trang trước</button>
      <span id="pgInfo">Trang 1/1</span>
      <button class="btn" id="pgNext">Trang sau →</button>
    </div>
  </div>

  <div class="card">
    <div class="card-head">
      <h2 id="viewerTitle">Chọn 1 bộ rập để xem sơ đồ cắt vải</h2>
      <div id="verBtns" style="display:flex; gap:6px;"></div>
    </div>
    <div class="toolbar">
      <button class="btn active" id="modeSet">Màu theo Set</button>
      <button class="btn" id="modePiece">Màu theo Mảnh</button>
      <select class="inp" id="hlSet"><option value="">Tất cả Set</option></select>
      <label class="chk"><input type="checkbox" id="chkGrid" checked> Lưới 500mm</label>
      <label class="chk"><input type="checkbox" id="chkMaxX" checked> Ranh Max-X</label>
      <span style="flex:1"></span>
      <button class="btn" id="btnZIn">+ Zoom</button>
      <button class="btn" id="btnZOut">- Zoom</button>
      <button class="btn" id="btnFit">Fit</button>
    </div>
    <div class="viewer-box" id="viewerBox">
      <svg id="fabricSvg" xmlns="http://www.w3.org/2000/svg"></svg>
      <div class="empty-state" id="emptyState" style="display:none;"></div>
    </div>
    <div class="stats-bar" id="detailStats"></div>
    <div class="density-sec">
      <div style="display:flex; justify-content:space-between; font-size:11.5px; color:var(--muted);">
        <span>Mật độ phủ vải theo trục X (24 khoang × 250 mm)</span>
        <span id="tailNote"></span>
      </div>
      <div class="d-bars" id="dBars"></div>
      <div class="d-axis"><span>0</span><span>1500</span><span>3000</span><span>4500</span><span>6000 mm</span></div>
    </div>
  </div>
</main>

<div class="tooltip" id="tooltip"></div>

<script>
const PALETTE = [
  "#2563eb","#dc2626","#16a34a","#d97706","#9333ea","#0891b2",
  "#e11d48","#4f46e5","#0d9488","#ca8a04","#7c3aed","#ea580c",
  "#0284c7","#be123c","#15803d","#b45309","#6d28d9","#0e7490"
];

let summary = null;
let currentLayout = null;
let st = {
  selectedFile: null,
  filter: "all",
  search: "",
  sortKey: "name",
  sortDir: 1,
  page: 1,
  pageSize: 50,
  colorMode: "set",
  viewVer: "new",
  hlSet: "",
  showGrid: true,
  showMaxX: true,
  vb: { x: -120, y: -120, w: 6240, h: 1740 },
  dragging: false,
  dragStart: { x: 0, y: 0, vbx: 0, vby: 0 }
};

async function fetchSummary() {
  const res = await fetch("/api/summary");
  summary = await res.json();
  renderTop();
  renderTable();
  if (!st.selectedFile) {
    const firstSolved = summary.rows.find(r => r.n !== null) || summary.rows[0];
    if (firstSolved) selectFile(firstSolved.name);
  }
}

function renderTop() {
  const pct = summary.total_files ? (summary.solved_files * 100 / summary.total_files) : 0;
  document.getElementById("subTitle").textContent =
    `Thư mục output: ${summary.out_dirs.join(", ")} | Đã giải ${summary.solved_files}/${summary.total_files} bộ (${pct.toFixed(1)}%)`;

  document.getElementById("kpiRow").innerHTML = `
    <div class="kpi">
      <div class="lbl">Tiến độ (Solved / 1000)</div>
      <div class="val">${summary.solved_files} / ${summary.total_files}</div>
      <div class="prog-track"><div class="prog-fill" style="width:${pct}%"></div></div>
    </div>
    <div class="kpi">
      <div class="lbl">Hiệu suất vải TB</div>
      <div class="val">${summary.avg_util.toFixed(2)}%</div>
      <div class="sub2">${summary.base_matched ? `Baseline (${summary.base_matched} bộ): ${summary.base_avg_util.toFixed(2)}%` : "Trên các bộ đã giải"}</div>
    </div>
    <div class="kpi">
      <div class="lbl">Tổng số bộ (Total n)</div>
      <div class="val">${summary.total_n.toLocaleString()}</div>
      <div class="sub2">${summary.base_matched ? `Baseline: ${summary.base_total_n.toLocaleString()} bộ` : "Cộng dồn tất cả file"}</div>
    </div>
    <div class="kpi">
      <div class="lbl">Tổng vải thừa (WA)</div>
      <div class="val">${summary.total_wa_m.toFixed(2)}M</div>
      <div class="sub2">mm² (càng nhỏ càng tốt)</div>
    </div>
  `;

  const maxH = Math.max(1, ...summary.hist);
  const cols = ["#ef4444","#f97316","#f59e0b","#38bdf8","#22c55e","#10b981","#a855f7"];
  document.getElementById("histNote").textContent = `${summary.solved_files} bộ`;
  document.getElementById("histBars").innerHTML = summary.hist.map((c, i) => `
    <div class="h-col">
      <span class="h-cnt">${c || ""}</span>
      <div class="h-bar" style="height:${Math.max(3, (c / maxH) * 85)}%; background:${cols[i]};"></div>
    </div>
  `).join("");
}

function getFilteredRows() {
  if (!summary) return [];
  const q = st.search.trim().toLowerCase();
  let list = summary.rows.filter(r => {
    if (q && !r.name.toLowerCase().includes(q)) return false;
    if (st.filter === "solved") return r.n !== null;
    if (st.filter === "unsolved") return r.n === null;
    if (st.filter === "high") return r.util !== null && r.util >= 70.0;
    if (st.filter === "low") return r.util !== null && r.util < 65.0;
    return true;
  });
  list.sort((a, b) => {
    if (st.sortKey === "name") return a.name.localeCompare(b.name) * st.sortDir;
    const va = st.sortKey === "delta" ? (a.n !== null && a.base_n !== null ? a.n - a.base_n : -999) : (a[st.sortKey] ?? -1);
    const vb = st.sortKey === "delta" ? (b.n !== null && b.base_n !== null ? b.n - b.base_n : -999) : (b[st.sortKey] ?? -1);
    return (va - vb) * st.sortDir;
  });
  return list;
}

function renderTable() {
  const list = getFilteredRows();
  document.getElementById("shownCount").textContent = list.length;
  const totalPages = Math.max(1, Math.ceil(list.length / st.pageSize));
  if (st.page > totalPages) st.page = totalPages;
  const start = (st.page - 1) * st.pageSize;
  const slice = list.slice(start, start + st.pageSize);
  document.getElementById("pgInfo").textContent = `Trang ${st.page} / ${totalPages}`;

  const tb = document.getElementById("tbody");
  tb.innerHTML = slice.map(r => {
    const active = r.name === st.selectedFile ? "active" : "";
    const dn = (r.n !== null && r.base_n !== null) ? (r.n - r.base_n) : null;
    const dnHtml = dn === null ? `<span class="neu">—</span>` : (dn > 0 ? `<span class="pos">+${dn}</span>` : dn < 0 ? `<span class="neg">${dn}</span>` : `<span class="neu">0</span>`);
    const uHtml = r.util !== null ? `<b class="${r.util >= 70 ? 'pos' : r.util < 60 ? 'neg' : ''}">${r.util.toFixed(1)}%</b>` : `<span class="neu">—</span>`;
    return `<tr class="row ${active}" data-f="${r.name}">
      <td><b>${r.name}</b></td>
      <td>${r.n !== null ? r.n : "—"} <span class="neu">/ ${r.ub}</span></td>
      <td>${uHtml}</td>
      <td>${dnHtml}</td>
      <td>${r.src ? `<span class="pill ok">${r.src}</span>` : `<span class="pill">chưa chạy</span>`}</td>
    </tr>`;
  }).join("");

  tb.querySelectorAll("tr.row").forEach(tr => {
    tr.onclick = () => selectFile(tr.dataset.f);
  });
}

async function selectFile(name) {
  st.selectedFile = name;
  st.hlSet = "";
  renderTable();
  const res = await fetch("/api/layout?file=" + encodeURIComponent(name));
  currentLayout = await res.json();
  if (st.viewVer === "base" && !currentLayout.base) st.viewVer = "new";
  renderViewer();
}

function applyVB() {
  document.getElementById("fabricSvg").setAttribute("viewBox",
    `${st.vb.x.toFixed(1)} ${st.vb.y.toFixed(1)} ${st.vb.w.toFixed(1)} ${st.vb.h.toFixed(1)}`);
}
function resetVB(L, W) {
  st.vb = { x: -120, y: -120, w: L + 240, h: W + 240 };
  applyVB();
}

function renderViewer() {
  if (!currentLayout) return;
  const it = currentLayout;
  const sol = st.viewVer === "base" ? it.base : it.new;
  document.getElementById("viewerTitle").textContent =
    `${it.name} ${it.src ? `(${it.src})` : "(Chưa có output)"}`;

  const vb = document.getElementById("verBtns");
  if (it.new && it.base) {
    vb.innerHTML = `
      <button class="btn ${st.viewVer === "new" ? "active" : ""}" id="bNew">Mới (n=${it.new.n}, ${it.new.util}%)</button>
      <button class="btn ${st.viewVer === "base" ? "active" : ""}" id="bBase">Baseline (n=${it.base.n}, ${it.base.util}%)</button>`;
    document.getElementById("bNew").onclick = () => { st.viewVer = "new"; renderViewer(); };
    document.getElementById("bBase").onclick = () => { st.viewVer = "base"; renderViewer(); };
  } else { vb.innerHTML = ""; }

  const empty = document.getElementById("emptyState");
  const svg = document.getElementById("fabricSvg");
  if (!sol) {
    svg.innerHTML = "";
    empty.style.display = "flex";
    empty.innerHTML = `<div>Bộ <b>${it.name}</b> chưa được giải (${it.meta.pieces_per_set} mảnh/bộ, diện tích 1 bộ = ${it.meta.set_area.toLocaleString()} mm²).</div>
      <div style="font-size:12px; color:#64748b;">Chạy <code>fabric-nest.exe --dir train out_1000 --time-limit 30</code> để giải toàn bộ 1.000 file.</div>`;
    document.getElementById("detailStats").innerHTML = "";
    document.getElementById("dBars").innerHTML = "";
    return;
  }
  empty.style.display = "none";

  const setIds = Array.from(new Set(sol.placements.map(p => p.s))).sort((a,b) => a-b);
  document.getElementById("hlSet").innerHTML = `<option value="">Tất cả Set (${setIds.length})</option>` +
    setIds.map(s => `<option value="${s}" ${String(s) === st.hlSet ? "selected" : ""}>Set #${s}</option>`).join("");

  const L = it.meta.L, W = it.meta.W;
  document.getElementById("detailStats").innerHTML = `
    <div class="ms"><div class="ml">Số bộ (n)</div><div class="mv">${sol.n}</div></div>
    <div class="ms"><div class="ml">Hiệu suất vải</div><div class="mv">${sol.util.toFixed(2)}%</div></div>
    <div class="ms"><div class="ml">Vải thừa (WA)</div><div class="mv">${Math.round(sol.wa).toLocaleString()} mm²</div></div>
    <div class="ms"><div class="ml">Tổng mảnh đặt</div><div class="mv">${sol.count} (${it.meta.pieces_per_set}/bộ)</div></div>
    <div class="ms"><div class="ml">Chiều dài (Max X)</div><div class="mv">${sol.used_max_x} / ${L} mm</div></div>
  `;
  document.getElementById("tailNote").textContent = `Trống đuôi phải: ${sol.tail_slack} mm`;
  document.getElementById("dBars").innerHTML = sol.density.map((p, idx) => {
    const col = p >= 70 ? "#22c55e" : p >= 45 ? "#38bdf8" : p >= 15 ? "#f59e0b" : "#ef4444";
    return `<div class="d-bar" title="Khoang ${idx*250}..${(idx+1)*250} mm: ~${p}%" style="height:${Math.max(4, p)}%; background:${col};"></div>`;
  }).join("");

  drawSvg(it, sol);
  resetVB(L, W);
}

function drawSvg(it, sol) {
  const L = it.meta.L, W = it.meta.W;
  const pTypes = Array.from(new Set(sol.placements.map(p => p.p))).sort();
  const pCol = {}; pTypes.forEach((p, i) => pCol[p] = PALETTE[i % PALETTE.length]);

  let out = [`<rect x="0" y="0" width="${L}" height="${W}" fill="#ffffff" stroke="#0f172a" stroke-width="6"/>`];
  if (st.showGrid) {
    for (let x = 500; x < L; x += 500) {
      out.push(`<line x1="${x}" y1="0" x2="${x}" y2="${W}" stroke="#cbd5e1" stroke-width="2" stroke-dasharray="14,10"/>`);
      out.push(`<text x="${x+10}" y="${W-16}" font-size="34" fill="#64748b" font-family="monospace">${x}</text>`);
    }
    for (let y = 500; y < W; y += 500) {
      out.push(`<line x1="0" y1="${W-y}" x2="${L}" y2="${W-y}" stroke="#cbd5e1" stroke-width="2" stroke-dasharray="14,10"/>`);
    }
  }
  for (let i = 0; i < sol.placements.length; i++) {
    const pl = sol.placements[i];
    const col = st.colorMode === "set" ? PALETTE[(pl.s - 1) % PALETTE.length] : pCol[pl.p];
    const dim = st.hlSet && String(pl.s) !== st.hlSet;
    const fo = dim ? "0.08" : "0.42", so = dim ? "0.2" : "0.95", sw = dim ? "1.5" : "2.3";
    if (pl.t === "p") {
      const pts = pl.v.map(v => `${v[0]},${(W - v[1]).toFixed(2)}`).join(" ");
      out.push(`<polygon class="pel" data-i="${i}" points="${pts}" fill="${col}" fill-opacity="${fo}" stroke="${col}" stroke-opacity="${so}" stroke-width="${sw}"/>`);
    } else {
      out.push(`<circle class="pel" data-i="${i}" cx="${pl.c[0]}" cy="${(W - pl.c[1]).toFixed(2)}" r="${pl.r}" fill="${col}" fill-opacity="${fo}" stroke="${col}" stroke-opacity="${so}" stroke-width="${sw}"/>`);
    }
  }
  if (st.showMaxX && sol.used_max_x > 0) {
    out.push(`<line x1="${sol.used_max_x}" y1="-40" x2="${sol.used_max_x}" y2="${W+40}" stroke="#ef4444" stroke-width="5" stroke-dasharray="18,10"/>`);
  }
  out.push(`<circle cx="0" cy="${W}" r="18" fill="#ef4444"/>`);
  const svg = document.getElementById("fabricSvg");
  svg.innerHTML = out.join("");

  const tt = document.getElementById("tooltip");
  svg.querySelectorAll(".pel").forEach(el => {
    el.onmousemove = e => {
      const pl = sol.placements[Number(el.dataset.i)];
      tt.style.display = "block";
      tt.style.left = (e.clientX + 14) + "px";
      tt.style.top = (e.clientY + 14) + "px";
      tt.innerHTML = `<b style="color:#38bdf8">Set #${pl.s} — ${pl.p}</b><br>Diện tích: ${pl.a.toLocaleString()} mm²<br>X: ${pl.bb[0]}..${pl.bb[2]} | Y: ${pl.bb[1]}..${pl.bb[3]}`;
    };
    el.onmouseleave = () => tt.style.display = "none";
  });
}

// Events
document.getElementById("searchInp").oninput = e => { st.search = e.target.value; st.page = 1; renderTable(); };
document.getElementById("statusFilter").onchange = e => { st.filter = e.target.value; st.page = 1; renderTable(); };
document.getElementById("pgPrev").onclick = () => { if (st.page > 1) { st.page--; renderTable(); } };
document.getElementById("pgNext").onclick = () => { st.page++; renderTable(); };
document.querySelectorAll("th[data-sort]").forEach(th => {
  th.onclick = () => {
    const k = th.dataset.sort;
    if (st.sortKey === k) st.sortDir *= -1;
    else { st.sortKey = k; st.sortDir = k === "name" ? 1 : -1; }
    renderTable();
  };
});
document.getElementById("modeSet").onclick = () => { st.colorMode = "set"; document.getElementById("modeSet").classList.add("active"); document.getElementById("modePiece").classList.remove("active"); renderViewer(); };
document.getElementById("modePiece").onclick = () => { st.colorMode = "piece"; document.getElementById("modePiece").classList.add("active"); document.getElementById("modeSet").classList.remove("active"); renderViewer(); };
document.getElementById("hlSet").onchange = e => { st.hlSet = e.target.value; if (currentLayout) drawSvg(currentLayout, st.viewVer === "base" ? currentLayout.base : currentLayout.new); };
document.getElementById("chkGrid").onchange = e => { st.showGrid = e.target.checked; if (currentLayout) drawSvg(currentLayout, st.viewVer === "base" ? currentLayout.base : currentLayout.new); };
document.getElementById("chkMaxX").onchange = e => { st.showMaxX = e.target.checked; if (currentLayout) drawSvg(currentLayout, st.viewVer === "base" ? currentLayout.base : currentLayout.new); };
document.getElementById("btnRefresh").onclick = fetchSummary;
document.getElementById("btnExportCsv").onclick = () => {
  if (!summary) return;
  const header = "file,source,n,ub,util_pct,wa_mm2,used_max_x,base_n,base_util_pct\n";
  const body = summary.rows.map(r => `${r.name},${r.src},${r.n ?? ""},${r.ub},${r.util ?? ""},${r.wa ?? ""},${r.max_x ?? ""},${r.base_n ?? ""},${r.base_util ?? ""}`).join("\n");
  const blob = new Blob([header + body], { type: "text/csv" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "fabric_nest_1000_summary.csv"; a.click();
};

let autoTimer = null;
document.getElementById("chkAutoRefresh").onchange = e => {
  if (e.target.checked) autoTimer = setInterval(fetchSummary, 5000);
  else if (autoTimer) { clearInterval(autoTimer); autoTimer = null; }
};

function zoomAt(f, rx=0.5, ry=0.5) {
  const nw = Math.max(250, Math.min(12000, st.vb.w * f));
  const nh = nw * (st.vb.h / st.vb.w);
  st.vb.x += (st.vb.w - nw) * rx; st.vb.y += (st.vb.h - nh) * ry;
  st.vb.w = nw; st.vb.h = nh; applyVB();
}
document.getElementById("btnZIn").onclick = () => zoomAt(0.75);
document.getElementById("btnZOut").onclick = () => zoomAt(1.33);
document.getElementById("btnFit").onclick = () => { if (currentLayout) resetVB(currentLayout.meta.L, currentLayout.meta.W); };

const vbox = document.getElementById("viewerBox");
vbox.addEventListener("wheel", e => {
  e.preventDefault();
  const r = vbox.getBoundingClientRect();
  zoomAt(e.deltaY < 0 ? 0.85 : 1.18, (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
}, { passive: false });
vbox.addEventListener("mousedown", e => { st.dragging = true; st.dragStart = { x: e.clientX, y: e.clientY, vbx: st.vb.x, vby: st.vb.y }; });
window.addEventListener("mousemove", e => {
  if (!st.dragging) return;
  const r = vbox.getBoundingClientRect();
  st.vb.x = st.dragStart.vbx - (e.clientX - st.dragStart.x) * (st.vb.w / r.width);
  st.vb.y = st.dragStart.vby - (e.clientY - st.dragStart.y) * (st.vb.h / r.height);
  applyVB();
});
window.addEventListener("mouseup", () => { st.dragging = false; });

fetchSummary();
</script>
</body>
</html>
"""


def make_handler(index: DatasetIndex):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, ctype: str, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/" or parsed.path == "/index.html":
                self._send(200, "text/html; charset=utf-8", INDEX_HTML.encode("utf-8"))
            elif parsed.path == "/api/summary":
                data = json.dumps(index.get_summary(), separators=(",", ":")).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", data)
            elif parsed.path == "/api/layout":
                qs = parse_qs(parsed.query)
                fname = qs.get("file", [""])[0]
                layout = index.get_layout(fname)
                if layout is None:
                    self._send(404, "application/json", b'{"error":"not found"}')
                else:
                    data = json.dumps(layout, separators=(",", ":")).encode("utf-8")
                    self._send(200, "application/json; charset=utf-8", data)
            else:
                self._send(404, "text/plain", b"Not Found")

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Live 1000-dataset evaluation dashboard server")
    ap.add_argument("--input-dir", type=Path, default=Path("train"))
    ap.add_argument("--out-dirs", type=Path, nargs="+", default=[Path("out_1000"), Path("out_v5"), Path("out_v3"), Path("out_shard1")])
    ap.add_argument("--baseline-dir", type=Path, default=Path("out_shard1"))
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    idx = DatasetIndex(args.input_dir, args.out_dirs, args.baseline_dir if args.baseline_dir.exists() else None)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(idx))
    print(f"[Dashboard] Running at http://127.0.0.1:{args.port} (100% offline)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
