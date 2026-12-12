#!/usr/bin/env python3
"""
Interactive HTML Evaluation Dashboard for fabric-nest.
Pure Python 3 stdlib (zero external dependencies).
Generates a self-contained HTML report with:
  - KPI Summary & A/B Baseline Comparison (if --baseline-dir is provided)
  - Sortable / searchable table of all solved sets (n, WA, util%, used_max_x, delta)
  - Interactive SVG Fabric Viewer:
      * Mouse-wheel Zoom & Drag Pan + Fit/Reset controls
      * Color by Set ID or Piece Type
      * Highlight individual Set ID
      * Toggle 500mm Grid, Used-Length Line (max_x), & Piece Labels
      * X-axis Fabric Density / Waste Distribution Bar Chart
      * Side-by-side or instant toggle between New Output and Baseline Output
      * Rich Hover Tooltip (piece_id, set_id, area, bounding box, vertices/radius)
"""

import argparse
import json
import math
from pathlib import Path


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


def analyze_solution(prob_meta: dict, sol: dict, bins: int = 24):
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
            # Distribute piece area across overlapping X-bins proportionally
            b0 = max(0, min(bins - 1, int(min_x / bin_w)))
            b1 = max(0, min(bins - 1, int(mx / bin_w)))
            span_b = max(1, b1 - b0 + 1)
            for b in range(b0, b1 + 1):
                bin_used[b] += area / span_b
            # Round to 2 decimals for compact HTML payload while preserving visual fidelity
            pts = [[round(v[0], 2), round(v[1], 2)] for v in verts]
            compact_placements.append({
                "s": sid,
                "p": pid,
                "t": "p",
                "v": pts,
                "a": round(area, 1),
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
                "s": sid,
                "p": pid,
                "t": "c",
                "c": [round(cx, 2), round(cy, 2)],
                "r": round(r, 2),
                "a": round(area, 1),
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


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>fabric-nest — Output Evaluation Dashboard</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel2: #0b1220;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 22px; background: var(--panel); border-bottom: 1px solid var(--border);
    flex-wrap: wrap; gap: 12px;
  }
  header h1 { font-size: 18px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  header h1 span.badge {
    font-size: 11px; background: rgba(56,189,248,0.15); color: var(--accent);
    padding: 3px 8px; border-radius: 999px; border: 1px solid rgba(56,189,248,0.35);
  }
  .subtitle { font-size: 12px; color: var(--muted); }
  .kpi-row {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px; padding: 14px 22px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px;
  }
  .kpi .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .kpi .val { font-size: 22px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
  .kpi .delta { font-size: 12px; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .pos { color: var(--green); }
  .neg { color: var(--red); }
  .neu { color: var(--muted); }

  .main {
    display: grid; grid-template-columns: 380px 1fr; gap: 14px;
    padding: 0 22px 22px 22px; align-items: start;
  }
  @media (max-width: 1100px) { .main { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden;
  }
  .card-head {
    padding: 10px 14px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    background: rgba(15,23,42,0.45);
  }
  .card-head h2 { font-size: 14px; font-weight: 600; }

  .search-box {
    width: 100%; padding: 7px 10px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--panel2); color: var(--text); font-size: 13px; outline: none;
  }
  .search-box:focus { border-color: var(--accent); }

  .table-wrap { max-height: 620px; overflow-y: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
  th {
    position: sticky; top: 0; background: #162032; color: var(--muted);
    text-align: left; padding: 8px 10px; font-weight: 600; cursor: pointer;
    border-bottom: 1px solid var(--border); user-select: none;
  }
  th:hover { color: var(--text); }
  td { padding: 8px 10px; border-bottom: 1px solid rgba(51,65,85,0.5); }
  tr.row-item { cursor: pointer; transition: background 0.12s; }
  tr.row-item:hover { background: rgba(56,189,248,0.08); }
  tr.row-item.active { background: rgba(56,189,248,0.18); }

  .toolbar {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    padding: 10px 14px; border-bottom: 1px solid var(--border); background: var(--panel2);
    font-size: 12px;
  }
  .btn {
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 6px; cursor: pointer; font-size: 12px;
    transition: all 0.12s;
  }
  .btn:hover { border-color: var(--accent); color: var(--accent); }
  .btn.active { background: rgba(56,189,248,0.2); border-color: var(--accent); color: var(--accent); }
  select.btn { padding: 5px 8px; }
  label.chk { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; color: var(--muted); }
  label.chk input { accent-color: var(--accent); }

  .viewer-box {
    position: relative; background: #f8fafc; height: 430px; overflow: hidden;
    cursor: grab; user-select: none;
  }
  .viewer-box:active { cursor: grabbing; }
  #fabricSvg { width: 100%; height: 100%; display: block; }

  .tooltip {
    position: fixed; pointer-events: none; z-index: 999;
    background: rgba(15,23,42,0.95); color: #f8fafc; border: 1px solid var(--accent);
    border-radius: 8px; padding: 8px 10px; font-size: 12px; display: none;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45); max-width: 260px;
  }
  .tooltip .tt-title { font-weight: 700; color: var(--accent); margin-bottom: 3px; }
  .tooltip .tt-row { display: flex; justify-content: space-between; gap: 12px; color: #cbd5e1; }

  .stats-bar {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    gap: 8px; padding: 12px 14px; border-top: 1px solid var(--border); background: var(--panel2);
  }
  .mini-stat .ml { font-size: 11px; color: var(--muted); }
  .mini-stat .mv { font-size: 15px; font-weight: 700; font-variant-numeric: tabular-nums; }

  .density-section { padding: 12px 14px; border-top: 1px solid var(--border); }
  .density-title { font-size: 12px; color: var(--muted); margin-bottom: 8px; display: flex; justify-content: space-between; }
  .density-bars {
    display: grid; grid-template-columns: repeat(24, 1fr); gap: 3px; height: 68px; align-items: end;
  }
  .d-bar-wrap { height: 100%; display: flex; flex-direction: column; justify-content: flex-end; align-items: center; }
  .d-bar { width: 100%; border-radius: 3px 3px 0 0; min-height: 2px; transition: height 0.2s; }
  .d-axis { display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); margin-top: 4px; }
</style>
</head>
<body>

<header>
  <div>
    <h1>fabric-nest <span class="badge">Output Evaluation Dashboard</span></h1>
    <div class="subtitle" id="metaSubtitle">Đang tải dữ liệu...</div>
  </div>
  <div style="display:flex; gap:8px; align-items:center;">
    <button class="btn" id="btnPrev">← Trước</button>
    <button class="btn" id="btnNext">Sau →</button>
  </div>
</header>

<section class="kpi-row" id="kpiRow"></section>

<main class="main">
  <div class="card">
    <div class="card-head">
      <h2>Danh sách bộ rập (<span id="fileCount">0</span>)</h2>
      <input type="text" class="search-box" id="searchInput" placeholder="Tìm theo tên file (vd: set_000004)...">
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th data-sort="name">File</th>
            <th data-sort="n">n</th>
            <th data-sort="util">Util %</th>
            <th data-sort="delta">Δn</th>
            <th data-sort="max_x">Max X</th>
          </tr>
        </thead>
        <tbody id="fileTableBody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="card-head">
      <h2 id="viewerTitle">Sơ đồ cắt vải</h2>
      <div style="display:flex; gap:6px; align-items:center;" id="versionSwitchWrap"></div>
    </div>

    <div class="toolbar">
      <button class="btn active" id="modeSet">Màu theo Set</button>
      <button class="btn" id="modePiece">Màu theo Loại mảnh</button>
      <select class="btn" id="highlightSet"><option value="">Tất cả Set</option></select>
      <label class="chk"><input type="checkbox" id="chkGrid" checked> Lưới 500mm</label>
      <label class="chk"><input type="checkbox" id="chkMaxX" checked> Ranh Max-X</label>
      <span style="flex:1"></span>
      <button class="btn" id="btnZoomIn">+ Zoom</button>
      <button class="btn" id="btnZoomOut">- Zoom</button>
      <button class="btn" id="btnFit">Fit</button>
    </div>

    <div class="viewer-box" id="viewerBox">
      <svg id="fabricSvg" xmlns="http://www.w3.org/2000/svg"></svg>
    </div>

    <div class="stats-bar" id="detailStats"></div>

    <div class="density-section">
      <div class="density-title">
        <span>Phân bố mật độ phủ vải theo chiều dài X (24 khoang × 250 mm) — nhìn nhanh vùng thưa / khoảng trống đuôi</span>
        <span id="tailNote"></span>
      </div>
      <div class="density-bars" id="densityBars"></div>
      <div class="d-axis">
        <span>0 mm</span><span>1500 mm</span><span>3000 mm</span><span>4500 mm</span><span>6000 mm</span>
      </div>
    </div>
  </div>
</main>

<div class="tooltip" id="tooltip"></div>

<script>
const REPORT_DATA = __REPORT_DATA__;

const PALETTE = [
  "#2563eb","#dc2626","#16a34a","#d97706","#9333ea","#0891b2",
  "#e11d48","#4f46e5","#0d9488","#ca8a04","#7c3aed","#ea580c",
  "#0284c7","#be123c","#15803d","#b45309","#6d28d9","#0e7490"
];

let state = {
  selectedIdx: 0,
  colorMode: "set",
  viewVersion: "new", // "new" or "base"
  highlightSet: "",
  showGrid: true,
  showMaxX: true,
  sortKey: "name",
  sortDir: 1,
  search: "",
  vb: { x: -120, y: -120, w: 6240, h: 1740 },
  dragging: false,
  dragStart: { x: 0, y: 0, vbx: 0, vby: 0 }
};

function fmtNum(v, dec=0) {
  return Number(v).toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec });
}

function renderKPIs() {
  const items = REPORT_DATA.items;
  const hasBase = REPORT_DATA.has_baseline;
  let sumN = 0, sumWA = 0, sumUtil = 0;
  let baseN = 0, baseWA = 0, baseUtil = 0, baseCount = 0;
  let improved = 0, equal = 0, regressed = 0;

  for (const it of items) {
    sumN += it.new.n;
    sumWA += it.new.wa;
    sumUtil += it.new.util;
    if (it.base) {
      baseCount++;
      baseN += it.base.n;
      baseWA += it.base.wa;
      baseUtil += it.base.util;
      if (it.new.n > it.base.n) improved++;
      else if (it.new.n < it.base.n) regressed++;
      else equal++;
    }
  }
  const avgUtil = items.length ? sumUtil / items.length : 0;
  const avgBaseUtil = baseCount ? baseUtil / baseCount : 0;

  document.getElementById("metaSubtitle").textContent =
    `${REPORT_DATA.title} | ${items.length} bộ rập | Generated ${REPORT_DATA.generated_at}`;

  const dN = sumN - baseN;
  const dWA = (sumWA - baseWA) / 1e6;
  const dU = avgUtil - avgBaseUtil;

  const kpis = [
    {
      label: "Tổng số bộ (Total n)",
      val: fmtNum(sumN),
      delta: hasBase ? `${dN >= 0 ? "+" : ""}${dN} bộ vs Baseline (${baseN})` : `${items.length} file đánh giá`,
      cls: hasBase ? (dN > 0 ? "pos" : dN < 0 ? "neg" : "neu") : "neu"
    },
    {
      label: "Hiệu suất vải TB (Avg Util)",
      val: `${avgUtil.toFixed(2)}%`,
      delta: hasBase ? `${dU >= 0 ? "+" : ""}${dU.toFixed(2)}% vs Baseline (${avgBaseUtil.toFixed(2)}%)` : "Diện tích rập / 9,000,000 mm²",
      cls: hasBase ? (dU > 0 ? "pos" : dU < 0 ? "neg" : "neu") : "neu"
    },
    {
      label: "Tổng vải thừa (Total WA)",
      val: `${(sumWA / 1e6).toFixed(2)}M mm²`,
      delta: hasBase ? `${dWA <= 0 ? "" : "+"}${dWA.toFixed(2)}M mm² vs Baseline` : "Càng nhỏ càng tốt",
      cls: hasBase ? (dWA < 0 ? "pos" : dWA > 0 ? "neg" : "neu") : "neu"
    },
    {
      label: hasBase ? "Đối chứng A/B (Tăng / Bằng / Giảm)" : "Kích thước tấm vải",
      val: hasBase ? `${improved} / ${equal} / ${regressed}` : "6000 × 1500 mm",
      delta: hasBase ? `Tăng ${improved} file, giảm ${regressed} file` : "Chuẩn đề thi IT Hackathon 2026",
      cls: hasBase ? (regressed === 0 ? "pos" : "neg") : "neu"
    }
  ];

  document.getElementById("kpiRow").innerHTML = kpis.map(k => `
    <div class="kpi">
      <div class="label">${k.label}</div>
      <div class="val">${k.val}</div>
      <div class="delta ${k.cls}">${k.delta}</div>
    </div>
  `).join("");
}

function getFilteredIndices() {
  const q = state.search.trim().toLowerCase();
  let idxs = REPORT_DATA.items.map((_, i) => i).filter(i => {
    return !q || REPORT_DATA.items[i].name.toLowerCase().includes(q);
  });
  idxs.sort((ia, ib) => {
    const a = REPORT_DATA.items[ia], b = REPORT_DATA.items[ib];
    let va, vb;
    if (state.sortKey === "name") { va = a.name; vb = b.name; return va.localeCompare(vb) * state.sortDir; }
    if (state.sortKey === "n") { va = a.new.n; vb = b.new.n; }
    else if (state.sortKey === "util") { va = a.new.util; vb = b.new.util; }
    else if (state.sortKey === "delta") { va = a.base ? a.new.n - a.base.n : 0; vb = b.base ? b.new.n - b.base.n : 0; }
    else if (state.sortKey === "max_x") { va = a.new.used_max_x; vb = b.new.used_max_x; }
    return (va - vb) * state.sortDir;
  });
  return idxs;
}

function renderTable() {
  const idxs = getFilteredIndices();
  document.getElementById("fileCount").textContent = idxs.length;
  const tbody = document.getElementById("fileTableBody");
  tbody.innerHTML = idxs.map(i => {
    const it = REPORT_DATA.items[i];
    const dn = it.base ? (it.new.n - it.base.n) : null;
    const dnStr = dn === null ? "—" : (dn > 0 ? `<span class="pos">+${dn}</span>` : dn < 0 ? `<span class="neg">${dn}</span>` : `<span class="neu">0</span>`);
    const active = i === state.selectedIdx ? "active" : "";
    return `<tr class="row-item ${active}" data-idx="${i}">
      <td><b>${it.name}</b></td>
      <td>${it.new.n}</td>
      <td>${it.new.util.toFixed(1)}%</td>
      <td>${dnStr}</td>
      <td>${it.new.used_max_x.toFixed(0)}</td>
    </tr>`;
  }).join("");

  tbody.querySelectorAll("tr.row-item").forEach(tr => {
    tr.addEventListener("click", () => {
      state.selectedIdx = Number(tr.dataset.idx);
      state.highlightSet = "";
      renderAllItem();
    });
  });
}

function resetViewBox(L, W) {
  const pad = 120;
  state.vb = { x: -pad, y: -pad, w: L + pad * 2, h: W + pad * 2 };
  applyViewBox();
}

function applyViewBox() {
  const svg = document.getElementById("fabricSvg");
  svg.setAttribute("viewBox", `${state.vb.x.toFixed(1)} ${state.vb.y.toFixed(1)} ${state.vb.w.toFixed(1)} ${state.vb.h.toFixed(1)}`);
}

function renderAllItem() {
  renderTable();
  const it = REPORT_DATA.items[state.selectedIdx];
  if (!it) return;
  if (state.viewVersion === "base" && !it.base) state.viewVersion = "new";
  const sol = state.viewVersion === "base" ? it.base : it.new;

  document.getElementById("viewerTitle").textContent =
    `${it.name} — ${state.viewVersion === "base" ? "Baseline (Cũ)" : "New Output (Mới)"}`;

  // Version switch buttons
  const sw = document.getElementById("versionSwitchWrap");
  if (it.base) {
    sw.innerHTML = `
      <button class="btn ${state.viewVersion === "new" ? "active" : ""}" id="swNew">Mới (n=${it.new.n}, ${it.new.util.toFixed(1)}%)</button>
      <button class="btn ${state.viewVersion === "base" ? "active" : ""}" id="swBase">Cũ (n=${it.base.n}, ${it.base.util.toFixed(1)}%)</button>
    `;
    document.getElementById("swNew").onclick = () => { state.viewVersion = "new"; renderAllItem(); };
    document.getElementById("swBase").onclick = () => { state.viewVersion = "base"; renderAllItem(); };
  } else {
    sw.innerHTML = "";
  }

  // Highlight Set dropdown
  const sel = document.getElementById("highlightSet");
  const setIds = Array.from(new Set(sol.placements.map(p => p.s))).sort((a,b) => a - b);
  sel.innerHTML = `<option value="">Tất cả Set (${setIds.length})</option>` +
    setIds.map(s => `<option value="${s}" ${String(s) === state.highlightSet ? "selected" : ""}>Chỉ nổi Set #${s}</option>`).join("");

  // Detail stats
  const L = it.meta.L, W = it.meta.W;
  const dn = it.base ? it.new.n - it.base.n : null;
  document.getElementById("detailStats").innerHTML = `
    <div class="mini-stat"><div class="ml">Số bộ (n)</div><div class="mv">${sol.n} ${dn !== null && state.viewVersion === "new" ? `<span style="font-size:12px" class="${dn>0?'pos':dn<0?'neg':'neu'}">(${dn>=0?'+':''}${dn})</span>` : ""}</div></div>
    <div class="mini-stat"><div class="ml">Hiệu suất vải</div><div class="mv">${sol.util.toFixed(2)}%</div></div>
    <div class="mini-stat"><div class="ml">Vải thừa (WA)</div><div class="mv">${fmtNum(sol.wa, 0)} mm²</div></div>
    <div class="mini-stat"><div class="ml">Diện tích 1 bộ</div><div class="mv">${fmtNum(it.meta.set_area, 0)} mm²</div></div>
    <div class="mini-stat"><div class="ml">Tổng mảnh đặt</div><div class="mv">${sol.count} (${it.meta.pieces_per_set}/bộ)</div></div>
    <div class="mini-stat"><div class="ml">Chiều dài dùng (Max X)</div><div class="mv">${sol.used_max_x.toFixed(1)} / ${L} mm</div></div>
  `;

  document.getElementById("tailNote").textContent = `Khoảng trống đuôi phải: ${sol.tail_slack.toFixed(1)} mm`;

  // Density bars
  const db = document.getElementById("densityBars");
  db.innerHTML = sol.density.map((pct, idx) => {
    const col = pct >= 70 ? "#22c55e" : pct >= 45 ? "#38bdf8" : pct >= 15 ? "#f59e0b" : "#ef4444";
    return `<div class="d-bar-wrap" title="Khoang ${idx*250}..${(idx+1)*250} mm: ~${pct}% phủ vải">
      <div class="d-bar" style="height:${Math.max(4, pct)}%; background:${col};"></div>
    </div>`;
  }).join("");

  renderSVG(it, sol);
  resetViewBox(L, W);
}

function renderSVG(it, sol) {
  const L = it.meta.L, W = it.meta.W;
  const pieceTypes = Array.from(new Set(sol.placements.map(p => p.p))).sort();
  const pieceColorMap = {};
  pieceTypes.forEach((p, idx) => { pieceColorMap[p] = PALETTE[idx % PALETTE.length]; });

  let parts = [];
  // Sheet background
  parts.push(`<rect x="0" y="0" width="${L}" height="${W}" fill="#ffffff" stroke="#0f172a" stroke-width="6"/>`);

  // Optional 500mm Grid
  if (state.showGrid) {
    for (let x = 500; x < L; x += 500) {
      parts.push(`<line x1="${x}" y1="0" x2="${x}" y2="${W}" stroke="#cbd5e1" stroke-width="2" stroke-dasharray="14,10"/>`);
      parts.push(`<text x="${x + 12}" y="${W - 18}" font-size="36" fill="#64748b" font-family="monospace">${x}</text>`);
    }
    for (let y = 500; y < W; y += 500) {
      const sy = W - y;
      parts.push(`<line x1="0" y1="${sy}" x2="${L}" y2="${sy}" stroke="#cbd5e1" stroke-width="2" stroke-dasharray="14,10"/>`);
    }
  }

  // Pieces
  for (let i = 0; i < sol.placements.length; i++) {
    const pl = sol.placements[i];
    const col = state.colorMode === "set"
      ? PALETTE[(pl.s - 1) % PALETTE.length]
      : pieceColorMap[pl.p];
    const isDim = state.highlightSet && String(pl.s) !== state.highlightSet;
    const fillOp = isDim ? "0.08" : "0.42";
    const strokeOp = isDim ? "0.2" : "0.95";
    const sw = isDim ? "1.5" : "2.4";

    if (pl.t === "p") {
      const pts = pl.v.map(pt => `${pt[0]},${(W - pt[1]).toFixed(2)}`).join(" ");
      parts.push(`<polygon class="piece-el" data-pi="${i}" points="${pts}" fill="${col}" fill-opacity="${fillOp}" stroke="${col}" stroke-opacity="${strokeOp}" stroke-width="${sw}"/>`);
    } else {
      const sy = (W - pl.c[1]).toFixed(2);
      parts.push(`<circle class="piece-el" data-pi="${i}" cx="${pl.c[0]}" cy="${sy}" r="${pl.r}" fill="${col}" fill-opacity="${fillOp}" stroke="${col}" stroke-opacity="${strokeOp}" stroke-width="${sw}"/>`);
    }
  }

  // Max X line
  if (state.showMaxX && sol.used_max_x > 0) {
    parts.push(`<line x1="${sol.used_max_x}" y1="-40" x2="${sol.used_max_x}" y2="${W + 40}" stroke="#ef4444" stroke-width="5" stroke-dasharray="18,10"/>`);
    parts.push(`<text x="${Math.min(L - 360, sol.used_max_x + 15)}" y="-18" font-size="42" font-weight="bold" fill="#dc2626" font-family="monospace">max_x = ${sol.used_max_x.toFixed(1)} mm</text>`);
  }

  // Origin marker (0,0) at bottom-left
  parts.push(`<circle cx="0" cy="${W}" r="18" fill="#ef4444"/>`);

  const svg = document.getElementById("fabricSvg");
  svg.innerHTML = parts.join("");

  // Hover tooltip bindings
  const tt = document.getElementById("tooltip");
  svg.querySelectorAll(".piece-el").forEach(el => {
    el.addEventListener("mousemove", e => {
      const pl = sol.placements[Number(el.dataset.pi)];
      tt.style.display = "block";
      tt.style.left = (e.clientX + 14) + "px";
      tt.style.top = (e.clientY + 14) + "px";
      tt.innerHTML = `
        <div class="tt-title">Set #${pl.s} — ${pl.p}</div>
        <div class="tt-row"><span>Loại:</span><b>${pl.t === "c" ? "Hình tròn (R=" + pl.r + " mm)" : "Đa giác (" + pl.v.length + " đỉnh)"}</b></div>
        <div class="tt-row"><span>Diện tích:</span><b>${fmtNum(pl.a, 1)} mm²</b></div>
        <div class="tt-row"><span>AABB X:</span><b>${pl.bb[0]} .. ${pl.bb[2]} mm</b></div>
        <div class="tt-row"><span>AABB Y:</span><b>${pl.bb[1]} .. ${pl.bb[3]} mm</b></div>
      `;
    });
    el.addEventListener("mouseleave", () => { tt.style.display = "none"; });
  });
}

// Controls & Zoom/Pan
document.getElementById("modeSet").onclick = () => {
  state.colorMode = "set";
  document.getElementById("modeSet").classList.add("active");
  document.getElementById("modePiece").classList.remove("active");
  renderAllItem();
};
document.getElementById("modePiece").onclick = () => {
  state.colorMode = "piece";
  document.getElementById("modePiece").classList.add("active");
  document.getElementById("modeSet").classList.remove("active");
  renderAllItem();
};
document.getElementById("highlightSet").onchange = e => {
  state.highlightSet = e.target.value;
  const it = REPORT_DATA.items[state.selectedIdx];
  renderSVG(it, state.viewVersion === "base" ? it.base : it.new);
};
document.getElementById("chkGrid").onchange = e => {
  state.showGrid = e.target.checked;
  const it = REPORT_DATA.items[state.selectedIdx];
  renderSVG(it, state.viewVersion === "base" ? it.base : it.new);
};
document.getElementById("chkMaxX").onchange = e => {
  state.showMaxX = e.target.checked;
  const it = REPORT_DATA.items[state.selectedIdx];
  renderSVG(it, state.viewVersion === "base" ? it.base : it.new);
};
document.getElementById("searchInput").oninput = e => {
  state.search = e.target.value;
  renderTable();
};
document.querySelectorAll("th[data-sort]").forEach(th => {
  th.onclick = () => {
    const k = th.dataset.sort;
    if (state.sortKey === k) state.sortDir *= -1;
    else { state.sortKey = k; state.sortDir = k === "name" ? 1 : -1; }
    renderTable();
  };
});
document.getElementById("btnPrev").onclick = () => {
  const idxs = getFilteredIndices();
  const pos = idxs.indexOf(state.selectedIdx);
  if (pos > 0) { state.selectedIdx = idxs[pos - 1]; state.highlightSet = ""; renderAllItem(); }
};
document.getElementById("btnNext").onclick = () => {
  const idxs = getFilteredIndices();
  const pos = idxs.indexOf(state.selectedIdx);
  if (pos >= 0 && pos < idxs.length - 1) { state.selectedIdx = idxs[pos + 1]; state.highlightSet = ""; renderAllItem(); }
};

function zoomAt(factor, cxRatio=0.5, cyRatio=0.5) {
  const nw = Math.max(250, Math.min(12000, state.vb.w * factor));
  const nh = nw * (state.vb.h / state.vb.w);
  state.vb.x += (state.vb.w - nw) * cxRatio;
  state.vb.y += (state.vb.h - nh) * cyRatio;
  state.vb.w = nw; state.vb.h = nh;
  applyViewBox();
}
document.getElementById("btnZoomIn").onclick = () => zoomAt(0.75);
document.getElementById("btnZoomOut").onclick = () => zoomAt(1.33);
document.getElementById("btnFit").onclick = () => {
  const it = REPORT_DATA.items[state.selectedIdx];
  if (it) resetViewBox(it.meta.L, it.meta.W);
};

const vbox = document.getElementById("viewerBox");
vbox.addEventListener("wheel", e => {
  e.preventDefault();
  const rect = vbox.getBoundingClientRect();
  const rx = (e.clientX - rect.left) / rect.width;
  const ry = (e.clientY - rect.top) / rect.height;
  zoomAt(e.deltaY < 0 ? 0.85 : 1.18, rx, ry);
}, { passive: false });

vbox.addEventListener("mousedown", e => {
  state.dragging = true;
  state.dragStart = { x: e.clientX, y: e.clientY, vbx: state.vb.x, vby: state.vb.y };
});
window.addEventListener("mousemove", e => {
  if (!state.dragging) return;
  const rect = vbox.getBoundingClientRect();
  const dx = (e.clientX - state.dragStart.x) * (state.vb.w / rect.width);
  const dy = (e.clientY - state.dragStart.y) * (state.vb.h / rect.height);
  state.vb.x = state.dragStart.vbx - dx;
  state.vb.y = state.dragStart.vby - dy;
  applyViewBox();
});
window.addEventListener("mouseup", () => { state.dragging = false; });

renderKPIs();
renderAllItem();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="Build interactive HTML evaluation dashboard for fabric-nest outputs")
    ap.add_argument("--input-dir", type=Path, required=True, help="Directory with input problem JSONs (e.g. train)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory with solver output JSONs (e.g. out_v3)")
    ap.add_argument("--baseline-dir", type=Path, default=None, help="Optional baseline output dir for A/B comparison (e.g. out_shard1)")
    ap.add_argument("--report", type=Path, default=Path("out_eval/report.html"), help="Output HTML report path")
    ap.add_argument("--title", type=str, default="V3 Optimized vs V2 Baseline", help="Dashboard title")
    args = ap.parse_args()

    out_files = sorted(args.out_dir.glob("*.json"))
    if not out_files:
        raise SystemExit(f"No JSON output files found in {args.out_dir}")

    items = []
    has_baseline = False
    for out_path in out_files:
        in_path = args.input_dir / out_path.name
        if not in_path.exists():
            continue
        prob = json.loads(in_path.read_text(encoding="utf-8"))
        sol_new = json.loads(out_path.read_text(encoding="utf-8"))
        meta = compute_problem_meta(prob)
        new_data = analyze_solution(meta, sol_new)

        base_data = None
        if args.baseline_dir is not None:
            base_path = args.baseline_dir / out_path.name
            if base_path.exists():
                sol_base = json.loads(base_path.read_text(encoding="utf-8"))
                base_data = analyze_solution(meta, sol_base)
                has_baseline = True

        items.append({
            "name": out_path.name,
            "meta": {
                "L": meta["L"],
                "W": meta["W"],
                "set_area": round(meta["set_area"], 2),
                "pieces_per_set": meta["pieces_per_set"],
                "piece_types": meta["piece_types"],
            },
            "new": new_data,
            "base": base_data,
        })

    from datetime import datetime
    payload = {
        "title": args.title,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "has_baseline": has_baseline,
        "items": items,
    }
    html = HTML_TEMPLATE.replace("__REPORT_DATA__", json.dumps(payload, separators=(",", ":")))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(html, encoding="utf-8")
    print(f"Wrote interactive evaluation dashboard ({len(items)} files) to {args.report}")


if __name__ == "__main__":
    main()
