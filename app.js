"use strict";

/**
 * mechinterp-sae-atlas Interactive Browser Explorer
 * Zero-dependency client reading real exported telemetry from ./data/sae_atlas_data.json
 * and executing real-time linear causal steering interventions in residual space.
 */

const FEATURE_COLORS = ["#38bdf8", "#2dd4bf", "#fbbf24", "#fb7185", "#a78bfa"];
const ARCH_COLORS = {
  "L1-SAE": "#fb7185",
  "TopK-SAE": "#38bdf8",
  "JumpReLU-SAE": "#2dd4bf",
};

const state = {
  data: null,
  activeTab: "superposition",
  regimeIdx: 3, // default to S=0.96 pentagon
  sweepTimer: null,
  paretoFilters: {
    "L1-SAE": true,
    "TopK-SAE": true,
    "JumpReLU-SAE": true,
  },
  selectedRunId: null,
  steerMode: "sae", // "sae" | "raw"
  behaviorFilter: "all",
  selectedSaeIdx: 0,
  selectedRawIdx: 0,
  alpha: 3.0,
  circuitPct: 25,
  circuitBehFilter: "all",
  circuitLockedNode: null,
  circuitHoverNode: null,
  circuitHoverEdge: null,
};

const $ = (id) => document.getElementById(id);

function svgEl(tag, attrs = {}, textContent = null) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (textContent !== null) el.textContent = textContent;
  return el;
}

function softmax(logits) {
  const maxVal = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function matVec(W, x, b) {
  return W.map((row, r) => {
    let acc = b ? b[r] : 0;
    for (let c = 0; c < row.length; c++) acc += row[c] * x[c];
    return acc;
  });
}

function l2Norm(arr) {
  return Math.sqrt(arr.reduce((acc, v) => acc + v * v, 0));
}

function klDivergence(p, q) {
  let kl = 0;
  for (let i = 0; i < p.length; i++) {
    const pi = Math.max(p[i], 1e-12);
    const qi = Math.max(q[i], 1e-12);
    kl += pi * Math.log(pi / qi);
  }
  return kl;
}

function fmtSigned(v, digits = 2) {
  const n = Number(v);
  return `${n >= 0 ? "+" : ""}${n.toFixed(digits)}`;
}

function showTooltip(el, html, evt) {
  el.innerHTML = html;
  el.classList.remove("hidden");
  const pad = 14;
  const x = Math.min(window.innerWidth - 280, evt.clientX + pad);
  const y = Math.min(window.innerHeight - 190, evt.clientY + pad);
  el.style.left = `${Math.max(8, x)}px`;
  el.style.top = `${Math.max(8, y)}px`;
}

function hideTooltip(el) {
  if (el) el.classList.add("hidden");
}

function hideAllTooltips() {
  hideTooltip($("polytope-tooltip"));
  hideTooltip($("pareto-tooltip"));
  hideTooltip($("circuit-tooltip"));
}

/* =========================================================================
 * Header & Top KPIs
 * ========================================================================= */
function hydrateTopKpis() {
  const { meta, experiment2_sae_pareto: exp2, experiment3_steering_and_purity: exp3 } = state.data;
  const champ = exp2.best_by_arch["TopK-SAE"] || Object.values(exp2.best_by_arch)[0];
  const s = exp3.summary;

  const badge = $("badge-gradcheck");
  if (meta.gradcheck_all_passed) {
    badge.textContent = "GradCheck < 1e-6 PASS";
    badge.className = "pill pill-pass";
  } else {
    badge.textContent = "GradCheck WARN";
  }

  $("kpi-mmcs").textContent = `${Number(champ.hungarian_mmcs).toFixed(4)}`;
  $("kpi-mmcs-sub").textContent = `${champ.recovered_above_95}/24 concepts ≥ 0.95 (${champ.arch} ${champ.param_label})`;

  $("kpi-purity").textContent = `${s.purity_gain_factor.toFixed(1)}×`;
  $("kpi-purity-sub").textContent = `SAE ${s.sae_latent_mean_purity.toFixed(3)} vs. Raw ${s.raw_neuron_mean_purity.toFixed(3)}`;

  $("kpi-selectivity").textContent = `${s.sae_latent_mean_selectivity.toFixed(1)}×`;
  $("kpi-selectivity-sub").textContent = `vs. Raw ${s.raw_neuron_mean_selectivity.toFixed(2)}× (−${s.bleed_reduction_pct.toFixed(1)}% bleed)`;

  $("kpi-dims").textContent = `${exp2.n_concepts} → ${exp2.d_in} → ${exp2.n_latents}`;
  $("kpi-dims-sub").textContent = `True L₀* = ${exp2.true_l0.toFixed(2)} · Runtime ${meta.runtime_seconds}s`;
}

/* =========================================================================
 * Tab 1: Superposition Geometry Explorer
 * ========================================================================= */
function initSuperpositionTab() {
  const regimes = state.data.experiment1_superposition.regimes;
  const pillBox = $("regime-pills");
  pillBox.innerHTML = "";

  regimes.forEach((reg, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `regime-pill${idx === state.regimeIdx ? " active" : ""}`;
    btn.textContent = `S = ${reg.sparsity.toFixed(2)}`;
    btn.addEventListener("click", () => {
      stopSweep();
      state.regimeIdx = idx;
      renderSuperposition();
    });
    pillBox.appendChild(btn);
  });

  $("btn-sweep-play").addEventListener("click", () => {
    if (state.sweepTimer) {
      stopSweep();
    } else {
      startSweep();
    }
  });

  $("svg-polytope").addEventListener("mouseleave", () => hideTooltip($("polytope-tooltip")));

  renderSuperposition();
}

function startSweep() {
  const btn = $("btn-sweep-play");
  btn.textContent = "❚❚ Pause Sweep";
  const n = state.data.experiment1_superposition.regimes.length;
  state.sweepTimer = window.setInterval(() => {
    state.regimeIdx = (state.regimeIdx + 1) % n;
    renderSuperposition();
  }, 1400);
}

function stopSweep() {
  if (state.sweepTimer) {
    window.clearInterval(state.sweepTimer);
    state.sweepTimer = null;
  }
  $("btn-sweep-play").textContent = "▶ Play Phase Transition";
}

function renderSuperposition() {
  const regimes = state.data.experiment1_superposition.regimes;
  const reg = regimes[state.regimeIdx];
  const pills = $("regime-pills").querySelectorAll(".regime-pill");
  pills.forEach((p, idx) => p.classList.toggle("active", idx === state.regimeIdx));

  $("regime-label").textContent = `${reg.label} · Active prob 1−S = ${reg.active_prob.toFixed(2)} · Loss ${reg.final_loss.toFixed(4)}`;
  $("regime-capacity-badge").textContent = `D_avg = ${reg.mean_active_dimensionality.toFixed(2)} · ‖W‖² = ${reg.frobenius_capacity.toFixed(2)}`;
  $("regime-interf-badge").textContent = `Interf = ${reg.total_interference.toFixed(2)}`;

  // 1. SVG 2D Polytope Plot
  const svg = $("svg-polytope");
  const tooltip = $("polytope-tooltip");
  svg.innerHTML = "";

  const W = reg.W_2d; // [2][5]
  const norms = reg.feature_norms;
  const dims = reg.feature_dimensionalities;
  const angles = reg.feature_angles_deg;
  const interfs = reg.per_feature_interference;
  const biases = reg.bias;

  const cx = 230;
  const cy = 200;
  const maxCoord = Math.max(1.38, ...W[0].map(Math.abs), ...W[1].map(Math.abs)) * 1.18;
  const scale = 160 / maxCoord;
  const mapX = (x) => cx + x * scale;
  const mapY = (y) => cy - y * scale;

  // Defs for glow
  const defs = svgEl("defs");
  const markerColors = FEATURE_COLORS;
  markerColors.forEach((col, i) => {
    const marker = svgEl("marker", {
      id: `arrow-f${i}`,
      viewBox: "0 0 10 10",
      refX: "8",
      refY: "5",
      markerWidth: "6",
      markerHeight: "6",
      orient: "auto-start-reverse",
    });
    marker.appendChild(svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: col }));
    defs.appendChild(marker);
  });
  svg.appendChild(defs);

  // Subtle concentric rings + axes
  [0.5, 1.0].forEach((r) => {
    svg.appendChild(
      svgEl("circle", {
        cx,
        cy,
        r: r * scale,
        fill: "none",
        stroke: r === 1.0 ? "rgba(148,163,184,0.34)" : "rgba(148,163,184,0.14)",
        "stroke-dasharray": r === 1.0 ? "4 4" : "2 4",
        "stroke-width": 1.1,
      })
    );
  });
  svg.appendChild(svgEl("line", { x1: 30, y1: cy, x2: 430, y2: cy, stroke: "rgba(148,163,184,0.22)", "stroke-width": 1 }));
  svg.appendChild(svgEl("line", { x1: cx, y1: 22, x2: cx, y2: 378, stroke: "rgba(148,163,184,0.22)", "stroke-width": 1 }));
  svg.appendChild(svgEl("text", { x: 424, y: cy - 8, fill: "#64748b", "font-size": 11, "text-anchor": "end", "font-family": "monospace" }, "h₁"));
  svg.appendChild(svgEl("text", { x: cx + 8, y: 32, fill: "#64748b", "font-size": 11, "font-family": "monospace" }, "h₂"));

  // Active polytope polygon hull
  const activePts = [];
  for (let i = 0; i < 5; i++) {
    if (norms[i] >= 0.35) {
      activePts.push({ i, x: W[0][i], y: W[1][i], ang: Math.atan2(W[1][i], W[0][i]) });
    }
  }
  if (activePts.length >= 3) {
    activePts.sort((a, b) => a.ang - b.ang);
    const ptsStr = activePts.map((p) => `${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`).join(" ");
    svg.appendChild(
      svgEl("polygon", {
        points: ptsStr,
        fill: "rgba(99, 102, 241, 0.14)",
        stroke: "rgba(129, 140, 248, 0.65)",
        "stroke-dasharray": "5 4",
        "stroke-width": 1.4,
      })
    );
  }

  // Feature vectors
  for (let i = 0; i < 5; i++) {
    const x = W[0][i];
    const y = W[1][i];
    const px = mapX(x);
    const py = mapY(y);
    const col = FEATURE_COLORS[i % FEATURE_COLORS.length];
    const isActive = norms[i] >= 0.15;

    const grp = svgEl("g", { style: "cursor: pointer;" });
    if (isActive) {
      grp.appendChild(
        svgEl("line", {
          x1: cx,
          y1: cy,
          x2: px,
          y2: py,
          stroke: col,
          "stroke-width": 2.8,
          "marker-end": `url(#arrow-f${i})`,
        })
      );
      const lx = mapX(x * 1.18);
      const ly = mapY(y * 1.18);
      grp.appendChild(
        svgEl(
          "text",
          {
            x: lx,
            y: ly + 4,
            fill: col,
            "font-size": 13,
            "font-weight": "700",
            "font-family": "monospace",
            "text-anchor": "middle",
          },
          `w${i}`
        )
      );
    }

    const hit = svgEl("circle", {
      cx: px,
      cy: py,
      r: isActive ? 9 : 6,
      fill: isActive ? col : "rgba(148,163,184,0.35)",
      "fill-opacity": isActive ? "0.26" : "0.5",
      stroke: col,
      "stroke-width": isActive ? 2 : 1,
    });
    grp.appendChild(hit);

    const html = `
      <strong>Feature f${i} (${isActive ? "Represented" : "Collapsed"})</strong>
      <div class="tt-row"><span>Coords (h₁, h₂)</span><span>(${x.toFixed(3)}, ${y.toFixed(3)})</span></div>
      <div class="tt-row"><span>Norm ‖Wᵢ‖₂</span><span>${norms[i].toFixed(4)}</span></div>
      <div class="tt-row"><span>Angle</span><span>${angles[i].toFixed(1)}°</span></div>
      <div class="tt-row"><span>Dimensionality Dᵢ</span><span>${dims[i].toFixed(3)}</span></div>
      <div class="tt-row"><span>Interference Σ(WᵢᵀWⱼ)²</span><span>${interfs[i].toFixed(3)}</span></div>
      <div class="tt-row"><span>Learned Bias bᵢ</span><span>${biases[i].toFixed(3)}</span></div>
    `;
    grp.addEventListener("mouseenter", (e) => showTooltip(tooltip, html, e));
    grp.addEventListener("mousemove", (e) => showTooltip(tooltip, html, e));
    grp.addEventListener("mouseleave", () => hideTooltip(tooltip));
    svg.appendChild(grp);
  }

  svg.appendChild(svgEl("circle", { cx, cy, r: 3.5, fill: "#f8fafc" }));

  // 2. Gram Matrix W^T W Heatmap
  const gramBox = $("gram-matrix-grid");
  gramBox.innerHTML = "";
  gramBox.appendChild(document.createElement("div"));
  for (let c = 0; c < 5; c++) {
    const h = document.createElement("div");
    h.className = "gram-hdr";
    h.textContent = `f${c}`;
    gramBox.appendChild(h);
  }
  const gram = reg.gram_matrix;
  for (let r = 0; r < 5; r++) {
    const rh = document.createElement("div");
    rh.className = "gram-hdr";
    rh.textContent = `f${r}`;
    gramBox.appendChild(rh);
    for (let c = 0; c < 5; c++) {
      const val = gram[r][c];
      const cell = document.createElement("div");
      cell.className = "gram-cell";
      const mag = Math.min(1, Math.abs(val) / 1.3);
      if (val >= 0) {
        cell.style.background = `rgba(244, 63, 94, ${(0.08 + mag * 0.72).toFixed(2)})`;
      } else {
        cell.style.background = `rgba(56, 189, 248, ${(0.08 + mag * 0.72).toFixed(2)})`;
      }
      cell.style.color = mag > 0.45 ? "#f8fafc" : "#cbd5e1";
      cell.textContent = val.toFixed(2);
      gramBox.appendChild(cell);
    }
  }

  // 3. Dimensionality Bars
  const dimBox = $("dim-bars");
  dimBox.innerHTML = "";
  for (let i = 0; i < 5; i++) {
    const row = document.createElement("div");
    row.className = "dim-row";
    const pct = Math.min(100, Math.max(0, dims[i] * 100));
    row.innerHTML = `
      <span style="color:${FEATURE_COLORS[i]}">f${i}</span>
      <div class="dim-track"><div class="dim-fill" style="width:${pct.toFixed(1)}%;background:${FEATURE_COLORS[i]}"></div></div>
      <span>${dims[i].toFixed(2)}</span>
    `;
    dimBox.appendChild(row);
  }

  const summaries = {
    0.0: "Dense regime (S = 0.00): features co-occur constantly, so the network dedicates orthogonal axes to the top 2 features (Dᵢ ≈ 1.00) and drops features f₂–f₄ to avoid interference.",
    0.7: "Intermediate sparsity (S = 0.70): the network undergoes a phase transition, packing 4 features into two antipodal digon pairs (a square, Dᵢ ≈ 0.50) while using negative ReLU biases to filter cross-talk.",
    0.9: "High sparsity (S = 0.90): all 5 features enter full geometric superposition as a symmetric regular pentagon (72° spacing, Dᵢ = 2/5 = 0.40), encoding 2.5× more concepts than dimensions.",
    0.96: "Extreme sparsity (S = 0.96): rare co-activation expands the regular pentagon's norm budget (‖W‖² ≈ 6.54, Dᵢ = 0.40), achieving near-zero reconstruction loss despite heavy Gram interference.",
  };
  const key = Number(reg.sparsity.toFixed(2));
  $("regime-summary").textContent =
    summaries[key] ||
    `Active features: ${reg.active_feature_count}/5 · Mean dimensionality D = ${reg.mean_active_dimensionality.toFixed(3)}.`;
}

/* =========================================================================
 * Tab 2: SAE Architecture Pareto Lab
 * ========================================================================= */
function initParetoTab() {
  const exp2 = state.data.experiment2_sae_pareto;
  $("pareto-true-l0").textContent = `True Ground-Truth L₀* = ${exp2.true_l0.toFixed(2)}`;
  state.selectedRunId = state.data.experiment3_steering_and_purity.champion_run_id;

  const filterBindings = [
    ["filter-l1", "L1-SAE"],
    ["filter-topk", "TopK-SAE"],
    ["filter-jumprelu", "JumpReLU-SAE"],
  ];
  filterBindings.forEach(([id, arch]) => {
    $(id).addEventListener("change", (e) => {
      state.paretoFilters[arch] = Boolean(e.target.checked);
      hideTooltip($("pareto-tooltip"));
      renderPareto();
    });
  });

  $("svg-pareto-fve").addEventListener("mouseleave", () => hideTooltip($("pareto-tooltip")));
  $("svg-pareto-mmcs").addEventListener("mouseleave", () => hideTooltip($("pareto-tooltip")));

  renderPareto();
}

function drawParetoChart(svgId, yKey, yLabel) {
  const svg = $(svgId);
  const tooltip = $("pareto-tooltip");
  svg.innerHTML = "";

  const exp2 = state.data.experiment2_sae_pareto;
  const allPts = exp2.points;
  const trueL0 = exp2.true_l0;

  const pad = { left: 56, right: 20, top: 20, bottom: 42 };
  const width = 540;
  const height = 340;
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xMin = 0.5;
  const xMax = 11.2;
  const yMin = 0.45;
  const yMax = 1.03;

  const sx = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;
  const sy = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  // Background gridlines
  [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach((yv) => {
    const py = sy(yv);
    svg.appendChild(svgEl("line", { x1: pad.left, y1: py, x2: width - pad.right, y2: py, stroke: "rgba(148,163,184,0.12)", "stroke-dasharray": "3 3" }));
    svg.appendChild(svgEl("text", { x: pad.left - 8, y: py + 4, fill: "#94a3b8", "font-size": 10.5, "font-family": "monospace", "text-anchor": "end" }, yv.toFixed(1)));
  });
  [2, 4, 6, 8, 10].forEach((xv) => {
    const px = sx(xv);
    svg.appendChild(svgEl("line", { x1: px, y1: pad.top, x2: px, y2: height - pad.bottom, stroke: "rgba(148,163,184,0.10)", "stroke-dasharray": "3 3" }));
    svg.appendChild(svgEl("text", { x: px, y: height - pad.bottom + 16, fill: "#94a3b8", "font-size": 10.5, "font-family": "monospace", "text-anchor": "middle" }, String(xv)));
  });

  // Axes
  svg.appendChild(svgEl("line", { x1: pad.left, y1: height - pad.bottom, x2: width - pad.right, y2: height - pad.bottom, stroke: "rgba(148,163,184,0.35)" }));
  svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top, x2: pad.left, y2: height - pad.bottom, stroke: "rgba(148,163,184,0.35)" }));

  // Axis labels
  svg.appendChild(svgEl("text", { x: pad.left + plotW / 2, y: height - 8, fill: "#cbd5e1", "font-size": 11.5, "text-anchor": "middle" }, "Active Latents per Sample (L₀)"));
  svg.appendChild(
    svgEl(
      "text",
      {
        x: 16,
        y: pad.top + plotH / 2,
        fill: "#cbd5e1",
        "font-size": 11.5,
        "text-anchor": "middle",
        transform: `rotate(-90 16 ${pad.top + plotH / 2})`,
      },
      yLabel
    )
  );

  // True L0* vertical reference line + non-colliding pill badge
  const tx = sx(trueL0);
  svg.appendChild(svgEl("line", { x1: tx, y1: pad.top, x2: tx, y2: height - pad.bottom, stroke: "#fbbf24", "stroke-width": 1.3, "stroke-dasharray": "4 4" }));
  const badgeY = yKey === "hungarian_mmcs" ? sy(0.54) : pad.top + 4;
  const pillX = tx + 8;
  const pillW = 68;
  const pillH = 18;
  const refBadge = svgEl("g", { class: "ref-l0-badge" });
  refBadge.appendChild(
    svgEl("rect", {
      x: pillX,
      y: badgeY,
      width: pillW,
      height: pillH,
      rx: 5,
      fill: "rgba(7, 11, 20, 0.90)",
      stroke: "rgba(251, 191, 36, 0.58)",
      "stroke-width": 1,
    })
  );
  refBadge.appendChild(
    svgEl(
      "text",
      {
        x: pillX + pillW / 2,
        y: badgeY + 12.5,
        fill: "#fbbf24",
        "font-size": 10,
        "font-family": "monospace",
        "text-anchor": "middle",
      },
      `L₀*=${trueL0.toFixed(2)}`
    )
  );
  svg.appendChild(refBadge);

  // Curves & points per architecture
  ["L1-SAE", "TopK-SAE", "JumpReLU-SAE"].forEach((arch) => {
    if (!state.paretoFilters[arch]) return;
    const col = ARCH_COLORS[arch];
    const pts = allPts.filter((p) => p.arch === arch).sort((a, b) => a.l0 - b.l0);
    if (pts.length === 0) return;

    const pathD = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.l0).toFixed(1)} ${sy(p[yKey]).toFixed(1)}`).join(" ");
    svg.appendChild(
      svgEl("path", {
        d: pathD,
        fill: "none",
        stroke: col,
        "stroke-width": 2.3,
        "stroke-dasharray": arch === "L1-SAE" ? "6 4" : "none",
      })
    );

    pts.forEach((p) => {
      const px = sx(p.l0);
      const py = sy(p[yKey]);
      const isSelected = p.run_id === state.selectedRunId;

      if (isSelected) {
        svg.appendChild(
          svgEl("circle", {
            cx: px,
            cy: py,
            r: 11,
            fill: "none",
            stroke: "#f8fafc",
            "stroke-width": 1.8,
            "stroke-dasharray": "3 2",
          })
        );
      }

      const dot = svgEl("circle", {
        cx: px,
        cy: py,
        r: isSelected ? 6.2 : 5,
        fill: col,
        stroke: "#070b14",
        "stroke-width": 1.6,
        style: "cursor:pointer;",
      });

      const html = `
        <strong>${p.arch} · ${p.param_label}</strong>
        <div class="tt-row"><span>L₀ Sparsity</span><span>${p.l0.toFixed(2)}</span></div>
        <div class="tt-row"><span>FVE (R²)</span><span>${p.fve.toFixed(4)}</span></div>
        <div class="tt-row"><span>Hungarian MMCS</span><span>${p.hungarian_mmcs.toFixed(4)}</span></div>
        <div class="tt-row"><span>Concepts ≥ 0.95</span><span>${p.recovered_above_95}/24</span></div>
        <div class="tt-row"><span>Shrinkage Ratio</span><span>${p.shrinkage_ratio.toFixed(3)}</span></div>
        <div class="tt-row"><span>Dead Latents</span><span>${p.dead_pct.toFixed(1)}%</span></div>
        <div class="tt-row"><span>Matched Purity</span><span>${p.mean_purity_matched.toFixed(3)}</span></div>
      `;
      dot.addEventListener("mouseenter", (e) => showTooltip(tooltip, html, e));
      dot.addEventListener("mousemove", (e) => showTooltip(tooltip, html, e));
      dot.addEventListener("mouseleave", () => hideTooltip(tooltip));
      dot.addEventListener("click", () => {
        state.selectedRunId = p.run_id;
        renderPareto();
      });
      svg.appendChild(dot);
    });
  });
}

function renderPareto() {
  drawParetoChart("svg-pareto-fve", "fve", "FVE (R²)");
  drawParetoChart("svg-pareto-mmcs", "hungarian_mmcs", "Hungarian MMCS");

  const pts = state.data.experiment2_sae_pareto.points.filter((p) => state.paretoFilters[p.arch]);
  const tbody = $("pareto-table-body");
  tbody.innerHTML = "";

  pts.forEach((p) => {
    const tr = document.createElement("tr");
    if (p.run_id === state.selectedRunId) tr.className = "row-selected";
    const col = ARCH_COLORS[p.arch];
    tr.innerHTML = `
      <td><span class="arch-dot" style="background:${col}"></span>${p.arch}</td>
      <td>${p.param_label}</td>
      <td>${p.l0.toFixed(2)}</td>
      <td>${p.fve.toFixed(4)}</td>
      <td><strong>${p.hungarian_mmcs.toFixed(4)}</strong></td>
      <td>${p.recovered_above_95}/24</td>
      <td>${p.shrinkage_ratio.toFixed(3)}</td>
      <td>${p.dead_pct.toFixed(1)}%</td>
      <td>${p.mean_purity_matched.toFixed(3)}</td>
    `;
    tr.addEventListener("click", () => {
      state.selectedRunId = p.run_id;
      renderPareto();
    });
    tbody.appendChild(tr);
  });

  const sel = state.data.experiment2_sae_pareto.points.find((p) => p.run_id === state.selectedRunId);
  if (sel) {
    let note = `${sel.arch} (${sel.param_label}): L₀=${sel.l0.toFixed(2)}, FVE=${sel.fve.toFixed(4)}, MMCS=${sel.hungarian_mmcs.toFixed(4)}, ${sel.recovered_above_95}/24 concepts recovered ≥0.95.`;
    if (sel.arch === "L1-SAE" && sel.shrinkage_ratio < 0.78) {
      note += ` Note the severe activation shrinkage bias (ratio ${sel.shrinkage_ratio.toFixed(3)}) depressing FVE despite high directional MMCS.`;
    } else if (sel.arch === "TopK-SAE" && sel.param_value <= 3) {
      note += ` Hard k-sparse gating eliminates shrinkage bias (ratio ${sel.shrinkage_ratio.toFixed(3)}) and achieves near-perfect monosemantic alignment.`;
    } else if (sel.arch === "JumpReLU-SAE" && sel.recovered_above_95 >= 20) {
      note += ` Learnable JumpReLU thresholds automatically prune surplus dictionary slots while preserving 24/24 monosemantic features with minimal shrinkage.`;
    }
    $("pareto-spotlight-note").textContent = note;
  }
}

/* =========================================================================
 * Tab 3: Live Causal Activation Steering Playground
 * ========================================================================= */
function initSteeringTab() {
  const readout = state.data.experiment3_steering_and_purity.readout_model;

  $("mode-sae").addEventListener("click", () => {
    state.steerMode = "sae";
    $("mode-sae").classList.add("active");
    $("mode-raw").classList.remove("active");
    $("behavior-filters").classList.remove("hidden");
    renderUnitList();
    renderLiveSteering();
  });

  $("mode-raw").addEventListener("click", () => {
    state.steerMode = "raw";
    $("mode-raw").classList.add("active");
    $("mode-sae").classList.remove("active");
    $("behavior-filters").classList.add("hidden");
    renderUnitList();
    renderLiveSteering();
  });

  // Behavior filter chips
  const filterRow = $("behavior-filters");
  filterRow.innerHTML = "";
  const allChip = document.createElement("button");
  allChip.type = "button";
  allChip.className = "beh-chip active";
  allChip.textContent = "All (24)";
  allChip.addEventListener("click", () => {
    state.behaviorFilter = "all";
    renderBehaviorChips();
    renderUnitList();
  });
  filterRow.appendChild(allChip);

  readout.behavior_names.forEach((bName, bIdx) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "beh-chip";
    chip.dataset.behIdx = String(bIdx);
    chip.textContent = bName.split(" ")[0];
    chip.addEventListener("click", () => {
      state.behaviorFilter = String(bIdx);
      renderBehaviorChips();
      renderUnitList();
    });
    filterRow.appendChild(chip);
  });

  // Steering slider, reset button & presets with full keyboard support
  const slider = $("steer-slider");
  const setAlpha = (val) => {
    const clamped = Math.max(-4.0, Math.min(4.0, Math.round(val * 10) / 10));
    state.alpha = Object.is(clamped, -0) ? 0.0 : clamped;
    slider.value = String(state.alpha);
    syncPresetButtons();
    renderLiveSteering();
  };

  slider.addEventListener("input", () => {
    setAlpha(parseFloat(slider.value));
  });

  slider.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 0.5 : 0.1;
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
      e.preventDefault();
      setAlpha(state.alpha - step);
    } else if (e.key === "ArrowRight" || e.key === "ArrowUp") {
      e.preventDefault();
      setAlpha(state.alpha + step);
    } else if (e.key === "Home") {
      e.preventDefault();
      setAlpha(-4.0);
    } else if (e.key === "End") {
      e.preventDefault();
      setAlpha(4.0);
    } else if (e.key === "0") {
      e.preventDefault();
      setAlpha(0.0);
    }
  });

  $("btn-reset-alpha").addEventListener("click", () => {
    setAlpha(0.0);
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      setAlpha(parseFloat(btn.dataset.alpha));
    });
  });

  renderUnitList();
  renderLiveSteering();
}

function renderBehaviorChips() {
  const chips = $("behavior-filters").querySelectorAll(".beh-chip");
  chips.forEach((c) => {
    const idx = c.dataset.behIdx ?? "all";
    c.classList.toggle("active", idx === state.behaviorFilter);
  });
}

function syncPresetButtons() {
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    const val = parseFloat(btn.dataset.alpha);
    btn.classList.toggle("active", Math.abs(val - state.alpha) < 1e-6);
  });
}

function bindUnitItemEvents(btn, onSelect) {
  btn.addEventListener("click", onSelect);
  btn.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onSelect();
      const activeBtn = $("unit-list").querySelector(".unit-item.active");
      if (activeBtn) activeBtn.focus();
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const items = Array.from($("unit-list").querySelectorAll(".unit-item"));
      const cur = items.indexOf(btn);
      if (cur === -1 || items.length === 0) return;
      const nextIdx = (cur + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      items[nextIdx].click();
      const activeBtn = $("unit-list").querySelector(".unit-item.active");
      if (activeBtn) activeBtn.focus();
    }
  });
}

function renderUnitList() {
  const exp3 = state.data.experiment3_steering_and_purity;
  const list = $("unit-list");
  list.innerHTML = "";

  if (state.steerMode === "sae") {
    const latents = exp3.sae_latents.filter(
      (l) => state.behaviorFilter === "all" || String(l.behavior_idx) === state.behaviorFilter
    );
    latents.forEach((lat) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.setAttribute("role", "option");
      const isActive = lat.concept_idx === state.selectedSaeIdx;
      btn.setAttribute("aria-selected", String(isActive));
      btn.className = `unit-item${isActive ? " active" : ""}`;
      btn.innerHTML = `
        <div class="unit-item-top">
          <span><span class="arch-dot" style="background:${lat.behavior_color}"></span>${lat.concept_name}</span>
          <span style="color:#2dd4bf">z_${lat.latent_idx}</span>
        </div>
        <div class="unit-item-sub">
          <span>${lat.behavior_name}</span>
          <span>purity ${lat.purity.toFixed(2)} · cos ${lat.cosine_to_true.toFixed(3)}</span>
        </div>
      `;
      bindUnitItemEvents(btn, () => {
        state.selectedSaeIdx = lat.concept_idx;
        renderUnitList();
        renderLiveSteering();
      });
      list.appendChild(btn);
    });
  } else {
    exp3.raw_neurons.forEach((nr) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.setAttribute("role", "option");
      const isActive = nr.neuron_idx === state.selectedRawIdx;
      btn.setAttribute("aria-selected", String(isActive));
      btn.className = `unit-item${isActive ? " active" : ""}`;
      const mixed = nr.top3_concepts.map((c) => c.concept.split(".")[1]).join(", ");
      btn.innerHTML = `
        <div class="unit-item-top">
          <span><span class="arch-dot" style="background:#fb7185"></span>Raw Neuron ${nr.label}</span>
          <span style="color:#fb7185">purity ${nr.purity.toFixed(2)}</span>
        </div>
        <div class="unit-item-sub">
          <span>Mixed: ${mixed}</span>
          <span>sel ${nr.selectivity_ratio.toFixed(2)}×</span>
        </div>
      `;
      bindUnitItemEvents(btn, () => {
        state.selectedRawIdx = nr.neuron_idx;
        renderUnitList();
        renderLiveSteering();
      });
      list.appendChild(btn);
    });
  }
}

function computeSteeringOutcome(steeringVec, targetBehIdx, alpha) {
  const rm = state.data.experiment3_steering_and_purity.readout_model;
  const hBase = rm.baseline_h_mean;
  const hSteered = hBase.map((v, i) => v + alpha * steeringVec[i]);

  const baseLogits = matVec(rm.readout_W, hBase, rm.readout_b);
  const steeredLogits = matVec(rm.readout_W, hSteered, rm.readout_b);
  const baseProbs = softmax(baseLogits);
  const steeredProbs = softmax(steeredLogits);

  const deltaLogits = steeredLogits.map((v, i) => v - baseLogits[i]);
  const deltaProbs = steeredProbs.map((v, i) => v - baseProbs[i]);
  const targetShift = deltaLogits[targetBehIdx];
  const offDeltas = deltaLogits.filter((_, i) => i !== targetBehIdx);
  const bleedL2 = l2Norm(offDeltas);
  const selectivity = Math.abs(alpha) < 1e-6 ? 0.0 : Math.abs(targetShift) / (bleedL2 + 1e-8);
  const kl = klDivergence(steeredProbs, baseProbs);

  return {
    baseLogits,
    steeredLogits,
    baseProbs,
    steeredProbs,
    deltaLogits,
    deltaProbs,
    targetShift,
    bleedL2,
    selectivity,
    kl,
  };
}

function renderLiveSteering() {
  const exp3 = state.data.experiment3_steering_and_purity;
  const rm = exp3.readout_model;
  const alpha = state.alpha;

  $("steer-alpha-val").textContent = fmtSigned(alpha, 1);

  let activeUnit;
  let targetBehIdx;
  let steerVec;

  if (state.steerMode === "sae") {
    activeUnit = exp3.sae_latents.find((l) => l.concept_idx === state.selectedSaeIdx) || exp3.sae_latents[0];
    targetBehIdx = activeUnit.behavior_idx;
    steerVec = activeUnit.steering_vector;

    $("selected-unit-title").textContent = `SAE Latent z_${activeUnit.latent_idx} → ${activeUnit.concept_name}`;
    $("selected-unit-meta").textContent =
      `Monosemantic feature (${activeUnit.behavior_name}) · cos(w_dec, w_true) = ${activeUnit.cosine_to_true.toFixed(4)} · fire rate ${(activeUnit.fire_rate * 100).toFixed(1)}%`;
    $("selected-unit-badge").textContent = `Purity: ${activeUnit.purity.toFixed(3)}`;
    $("ablation-readout").textContent =
      `Zero-ablation on ${activeUnit.ablation_active_samples} active samples drops target logit by ${fmtSigned(activeUnit.ablation_target_drop, 3)} (off-target L₂: ${activeUnit.ablation_off_target_l2.toFixed(3)}).`;
  } else {
    activeUnit = exp3.raw_neurons.find((r) => r.neuron_idx === state.selectedRawIdx) || exp3.raw_neurons[0];
    targetBehIdx = activeUnit.dominant_behavior_idx;
    steerVec = activeUnit.steering_vector;

    const top3Str = activeUnit.top3_concepts.map((c) => `${c.concept} (${c.abs_corr.toFixed(2)})`).join(" · ");
    $("selected-unit-title").textContent = `Raw Polysemantic Neuron ${activeUnit.label} (Dominant: ${activeUnit.dominant_behavior})`;
    $("selected-unit-meta").textContent = `Entangled concepts: ${top3Str}`;
    $("selected-unit-badge").textContent = `Purity: ${activeUnit.purity.toFixed(3)}`;
    $("ablation-readout").textContent =
      `Raw neuron ${activeUnit.label} mixes concepts across multiple behavioral groups; steering induces heavy off-target collateral bleed.`;
  }

  const out = computeSteeringOutcome(steerVec, targetBehIdx, alpha);

  $("steer-target-shift").textContent = fmtSigned(out.targetShift, 3);
  $("steer-bleed").textContent = out.bleedL2.toFixed(3);
  $("steer-selectivity").textContent = Math.abs(alpha) < 1e-6 ? "—" : `${out.selectivity.toFixed(2)}×`;
  $("steer-kl").textContent = out.kl.toFixed(4);

  // Render live 4-behavior probability + logit bars
  const barsBox = $("steering-bars");
  barsBox.innerHTML = "";
  rm.behavior_names.forEach((bName, idx) => {
    const isTarget = idx === targetBehIdx;
    const col = rm.behavior_colors[idx];
    const basePct = out.baseProbs[idx] * 100;
    const steeredPct = out.steeredProbs[idx] * 100;
    const dPct = out.deltaProbs[idx] * 100;
    const dLog = out.deltaLogits[idx];

    const card = document.createElement("div");
    card.className = `beh-bar-card${isTarget ? " is-target" : ""}`;
    card.innerHTML = `
      <div class="beh-bar-top">
        <div class="beh-bar-name">
          <span class="arch-dot" style="background:${col}"></span>
          <span>${bName}</span>
          ${isTarget ? '<span class="target-tag">TARGET</span>' : ""}
        </div>
        <div class="beh-bar-nums">
          P = <strong>${steeredPct.toFixed(1)}%</strong> (${fmtSigned(dPct, 1)}pp) · Δℓ = <strong>${fmtSigned(dLog, 2)}</strong>
        </div>
      </div>
      <div class="beh-bar-track">
        <div class="beh-bar-base-mark" style="left:${basePct.toFixed(1)}%" title="Baseline ${basePct.toFixed(1)}%"></div>
        <div class="beh-bar-fill" style="width:${steeredPct.toFixed(1)}%;background:${col}"></div>
      </div>
    `;
    barsBox.appendChild(card);
  });

  // Head-to-head SAE vs Raw Neuron comparison at same alpha & target behavior
  const bestSaeForBeh =
    state.steerMode === "sae"
      ? activeUnit
      : exp3.sae_latents
          .filter((l) => l.behavior_idx === targetBehIdx)
          .sort((a, b) => b.selectivity_ratio - a.selectivity_ratio)[0];

  // Best-aligned raw neuron for that target behavior
  let bestRawForBeh = exp3.raw_neurons[0];
  let bestAlign = -1;
  exp3.raw_neurons.forEach((nr) => {
    const wCol = rm.readout_W[targetBehIdx][nr.neuron_idx];
    if (Math.abs(wCol) > bestAlign) {
      bestAlign = Math.abs(wCol);
      bestRawForBeh = nr;
    }
  });
  const rawAlignedVec = bestRawForBeh.steering_vector.map((v, idx) =>
    idx === bestRawForBeh.neuron_idx ? (rm.readout_W[targetBehIdx][idx] >= 0 ? 1 : -1) : 0
  );

  const cmpSae = computeSteeringOutcome(bestSaeForBeh.steering_vector, targetBehIdx, alpha);
  const cmpRaw = computeSteeringOutcome(rawAlignedVec, targetBehIdx, alpha);

  const bleedDiffPct =
    cmpRaw.bleedL2 > 1e-6 ? ((1 - cmpSae.bleedL2 / cmpRaw.bleedL2) * 100).toFixed(1) : "0.0";

  $("steering-comparison").innerHTML = `
    <div class="cmp-row" style="border-color:rgba(45,212,191,0.45)">
      <div class="cmp-title">
        <span style="color:#2dd4bf">SAE: ${bestSaeForBeh.concept_name}</span>
        <span>α = ${fmtSigned(alpha, 1)}</span>
      </div>
      <div class="cmp-metrics">
        <div>Target Δℓ<strong>${fmtSigned(cmpSae.targetShift, 2)}</strong></div>
        <div>Off-Target L₂<strong style="color:#34d399">${cmpSae.bleedL2.toFixed(3)}</strong></div>
        <div>Selectivity<strong style="color:#38bdf8">${Math.abs(alpha) < 1e-6 ? "—" : cmpSae.selectivity.toFixed(1) + "×"}</strong></div>
      </div>
    </div>
    <div class="cmp-row" style="border-color:rgba(251,113,133,0.45)">
      <div class="cmp-title">
        <span style="color:#fb7185">Raw Neuron: ${bestRawForBeh.label} (best aligned)</span>
        <span>α = ${fmtSigned(alpha, 1)}</span>
      </div>
      <div class="cmp-metrics">
        <div>Target Δℓ<strong>${fmtSigned(cmpRaw.targetShift, 2)}</strong></div>
        <div>Off-Target L₂<strong style="color:#fb7185">${cmpRaw.bleedL2.toFixed(3)}</strong></div>
        <div>Selectivity<strong style="color:#fb7185">${Math.abs(alpha) < 1e-6 ? "—" : cmpRaw.selectivity.toFixed(1) + "×"}</strong></div>
      </div>
    </div>
    <div class="insight-box" style="margin-top:2px">
      At α = ${fmtSigned(alpha, 1)}, steering via monosemantic SAE direction <strong>${bestSaeForBeh.concept_name}</strong> reduces off-target behavioral bleed by <strong>${bleedDiffPct}%</strong> relative to the strongest raw hidden neuron (<strong>${bestRawForBeh.label}</strong>).
    </div>
  `;

  renderPurityAuditSvg();
}

function renderPurityAuditSvg() {
  const exp3 = state.data.experiment3_steering_and_purity;
  const svg = $("purity-audit-svg");
  svg.innerHTML = "";

  const pad = { left: 36, right: 12, top: 18, bottom: 32 };
  const W = 480;
  const H = 205;
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const raw = exp3.raw_neurons;
  const sae = exp3.sae_latents;
  const totalSlots = raw.length + 2 + sae.length;
  const barW = plotW / totalSlots - 2;

  const sy = (v) => pad.top + plotH - v * plotH;

  [0, 0.5, 1.0].forEach((tick) => {
    const py = sy(tick);
    svg.appendChild(svgEl("line", { x1: pad.left, y1: py, x2: W - pad.right, y2: py, stroke: "rgba(148,163,184,0.14)", "stroke-dasharray": "3 3" }));
    svg.appendChild(svgEl("text", { x: pad.left - 6, y: py + 3, fill: "#94a3b8", "font-size": 9.5, "font-family": "monospace", "text-anchor": "end" }, tick.toFixed(1)));
  });

  raw.forEach((nr, idx) => {
    const x = pad.left + idx * (barW + 2);
    const y = sy(nr.purity);
    const h = pad.top + plotH - y;
    const isSel = state.steerMode === "raw" && nr.neuron_idx === state.selectedRawIdx;
    svg.appendChild(
      svgEl("rect", {
        x,
        y,
        width: barW,
        height: Math.max(2, h),
        rx: 2,
        fill: isSel ? "#f8fafc" : "#fb7185",
        opacity: isSel ? 1 : 0.85,
      })
    );
  });

  sae.forEach((lat, idx) => {
    const x = pad.left + (raw.length + 2 + idx) * (barW + 2);
    const y = sy(lat.purity);
    const h = pad.top + plotH - y;
    const isSel = state.steerMode === "sae" && lat.concept_idx === state.selectedSaeIdx;
    svg.appendChild(
      svgEl("rect", {
        x,
        y,
        width: barW,
        height: Math.max(2, h),
        rx: 2,
        fill: isSel ? "#f8fafc" : "#2dd4bf",
        opacity: isSel ? 1 : 0.85,
      })
    );
  });

  svg.appendChild(
    svgEl(
      "text",
      { x: pad.left + (raw.length * (barW + 2)) / 2, y: H - 10, fill: "#fb7185", "font-size": 10, "font-family": "monospace", "text-anchor": "middle" },
      `Raw (${exp3.summary.raw_neuron_mean_purity.toFixed(2)})`
    )
  );
  svg.appendChild(
    svgEl(
      "text",
      {
        x: pad.left + (raw.length + 2 + sae.length / 2) * (barW + 2),
        y: H - 10,
        fill: "#2dd4bf",
        "font-size": 10,
        "font-family": "monospace",
        "text-anchor": "middle",
      },
      `24 SAE Latents (mean ${exp3.summary.sae_latent_mean_purity.toFixed(2)})`
    )
  );
}

/* =========================================================================
 * Tab 4: 2-Layer Causal Feature Circuits & Dictionary-Width Splitting
 * ========================================================================= */
function interpolateCircuitMetrics(pct) {
  const curve = state.data.experiment4_circuits_and_splitting.causal_circuit.faithfulness_curve;
  if (!curve || curve.length === 0) return null;
  if (pct <= curve[0].edge_pct) return curve[0];
  if (pct >= curve[curve.length - 1].edge_pct) return curve[curve.length - 1];
  for (let i = 0; i < curve.length - 1; i++) {
    const a = curve[i];
    const b = curve[i + 1];
    if (pct >= a.edge_pct && pct <= b.edge_pct) {
      const t = (pct - a.edge_pct) / Math.max(b.edge_pct - a.edge_pct, 1e-6);
      const lerp = (u, v) => u + t * (v - u);
      return {
        edge_pct: pct,
        n_edges_kept: Math.round(lerp(a.n_edges_kept, b.n_edges_kept)),
        n_edges_total: a.n_edges_total,
        topk_faithfulness_r2: lerp(a.topk_faithfulness_r2, b.topk_faithfulness_r2),
        topk_kl_nats: lerp(a.topk_kl_nats, b.topk_kl_nats),
        random_faithfulness_r2_mean: lerp(a.random_faithfulness_r2_mean, b.random_faithfulness_r2_mean),
        random_faithfulness_r2_std: lerp(a.random_faithfulness_r2_std, b.random_faithfulness_r2_std),
      };
    }
  }
  return curve[curve.length - 1];
}

function initCircuitsTab() {
  const exp4 = state.data.experiment4_circuits_and_splitting;
  if (!exp4) return;
  const rm = state.data.experiment3_steering_and_purity.readout_model;
  const cs = exp4.causal_circuit.model_summary;
  $("circuit-net-badge").textContent = `2-Layer MLP R² = ${cs.net_eval_r2.toFixed(4)} · L2-SAE FVE = ${cs.sae_l2_fve.toFixed(3)}`;

  const slider = $("circuit-slider");
  const setPct = (val) => {
    const clamped = Math.max(5, Math.min(100, Math.round(val / 5) * 5));
    state.circuitPct = clamped;
    slider.value = String(clamped);
    document.querySelectorAll(".circuit-preset-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.pct) === clamped);
    });
    renderCircuits();
  };

  slider.addEventListener("input", () => setPct(parseFloat(slider.value)));
  document.querySelectorAll(".circuit-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => setPct(Number(btn.dataset.pct)));
  });

  const behBox = $("circuit-beh-filters");
  behBox.innerHTML = "";
  const mkChip = (label, val) => {
    const c = document.createElement("button");
    c.type = "button";
    c.className = `beh-chip${val === state.circuitBehFilter ? " active" : ""}`;
    c.dataset.behVal = val;
    c.textContent = label;
    c.addEventListener("click", () => {
      state.circuitBehFilter = val;
      state.circuitLockedNode = val === "all" ? null : `OUT_${val}`;
      behBox.querySelectorAll(".beh-chip").forEach((el) => {
        el.classList.toggle("active", el.dataset.behVal === state.circuitBehFilter);
      });
      renderCircuits();
    });
    return c;
  };
  behBox.appendChild(mkChip("All", "all"));
  rm.behavior_names.forEach((bName, idx) => {
    behBox.appendChild(mkChip(bName.split(" ")[0], String(idx)));
  });

  $("btn-circuit-clear").addEventListener("click", () => {
    state.circuitLockedNode = null;
    state.circuitHoverNode = null;
    state.circuitHoverEdge = null;
    state.circuitBehFilter = "all";
    behBox.querySelectorAll(".beh-chip").forEach((el) => {
      el.classList.toggle("active", el.dataset.behVal === "all");
    });
    renderCircuits();
  });

  ["svg-circuit-graph", "svg-circuit-faithfulness", "svg-width-splitting"].forEach((id) => {
    $(id).addEventListener("mouseleave", () => hideTooltip($("circuit-tooltip")));
  });

  renderCircuits();
}

function getPathwayHighlight(visibleEdges, focusNodeId, focusEdgeKey) {
  if (!focusNodeId && !focusEdgeKey) return null;
  const activeNodes = new Set();
  const activeEdges = new Set();

  if (focusEdgeKey) {
    const edge = visibleEdges.find((e) => `${e.source}->${e.target}` === focusEdgeKey);
    if (!edge) return null;
    activeEdges.add(focusEdgeKey);
    activeNodes.add(edge.source);
    activeNodes.add(edge.target);
    // Trace upstream if L2->OUT or downstream if L1->L2
    if (edge.edge_type === "l2_to_out") {
      visibleEdges.forEach((e) => {
        if (e.target === edge.source) {
          activeEdges.add(`${e.source}->${e.target}`);
          activeNodes.add(e.source);
        }
      });
    } else {
      visibleEdges.forEach((e) => {
        if (e.source === edge.target) {
          activeEdges.add(`${e.source}->${e.target}`);
          activeNodes.add(e.target);
        }
      });
    }
    return { activeNodes, activeEdges };
  }

  activeNodes.add(focusNodeId);
  if (focusNodeId.startsWith("L1_")) {
    const mid = new Set();
    visibleEdges.forEach((e) => {
      if (e.source === focusNodeId) {
        activeEdges.add(`${e.source}->${e.target}`);
        activeNodes.add(e.target);
        mid.add(e.target);
      }
    });
    visibleEdges.forEach((e) => {
      if (mid.has(e.source)) {
        activeEdges.add(`${e.source}->${e.target}`);
        activeNodes.add(e.target);
      }
    });
  } else if (focusNodeId.startsWith("L2_")) {
    visibleEdges.forEach((e) => {
      if (e.target === focusNodeId || e.source === focusNodeId) {
        activeEdges.add(`${e.source}->${e.target}`);
        activeNodes.add(e.source);
        activeNodes.add(e.target);
      }
    });
  } else if (focusNodeId.startsWith("OUT_")) {
    const mid = new Set();
    visibleEdges.forEach((e) => {
      if (e.target === focusNodeId) {
        activeEdges.add(`${e.source}->${e.target}`);
        activeNodes.add(e.source);
        mid.add(e.source);
      }
    });
    visibleEdges.forEach((e) => {
      if (mid.has(e.target)) {
        activeEdges.add(`${e.source}->${e.target}`);
        activeNodes.add(e.source);
      }
    });
  }
  return { activeNodes, activeEdges };
}

function renderCircuitGraph() {
  const exp4 = state.data.experiment4_circuits_and_splitting;
  const graph = exp4.causal_circuit.graph;
  const svg = $("svg-circuit-graph");
  const tooltip = $("circuit-tooltip");
  svg.innerHTML = "";

  const W = 980;
  const H = 490;
  const colX = { l1: 175, l2: 500, out: 810 };
  const topPad = 48;
  const botPad = 24;
  const usableH = H - topPad - botPad;

  // Column Headers
  [
    [colX.l1, "LAYER 1 SAE LATENTS (Atomic Concepts)"],
    [colX.l2, "LAYER 2 SAE LATENTS (Compositional)"],
    [colX.out, "OUTPUT BEHAVIORS"],
  ].forEach(([cx, title]) => {
    svg.appendChild(
      svgEl(
        "text",
        {
          x: cx,
          y: 24,
          fill: "#94a3b8",
          "font-size": 10.5,
          "font-weight": "700",
          "font-family": "monospace",
          "text-anchor": "middle",
          "letter-spacing": "0.06em",
        },
        title
      )
    );
  });

  // Compute node coordinates
  const pos = {};
  const nodeMap = {};
  const placeColumn = (nodes, x, w, h) => {
    const step = usableH / Math.max(nodes.length, 1);
    nodes.forEach((nd, i) => {
      const y = topPad + step * (i + 0.5);
      pos[nd.id] = { x, y, w, h };
      nodeMap[nd.id] = nd;
    });
  };
  placeColumn(graph.l1_nodes, colX.l1, 186, 26);
  placeColumn(graph.l2_nodes, colX.l2, 162, 26);
  placeColumn(graph.out_nodes, colX.out, 174, 46);

  // Filter edges by slider percentile
  const visibleEdges = graph.edges.filter((e) => e.rank_pct <= state.circuitPct + 1e-6);
  const maxScore = Math.max(0.01, ...graph.edges.map((e) => e.attribution_score));

  const edgeEls = [];
  const nodeEls = [];

  const applyHighlight = (focusNodeId, focusEdgeKey) => {
    const hl = getPathwayHighlight(visibleEdges, focusNodeId, focusEdgeKey);
    edgeEls.forEach(({ el, key, baseW, baseOp, normMag }) => {
      const isHl = !hl || hl.activeEdges.has(key);
      const op = hl ? (isHl ? Math.min(0.96, 0.48 + normMag * 0.48) : 0.05) : baseOp;
      el.setAttribute("stroke-opacity", op.toFixed(2));
      el.setAttribute("stroke-width", (hl && isHl ? baseW + 0.8 : baseW).toFixed(2));
    });
    nodeEls.forEach(({ el, id }) => {
      const isHl = !hl || hl.activeNodes.has(id);
      el.setAttribute("opacity", isHl ? "1" : "0.22");
    });
  };

  // Draw edges first (smooth cubic Beziers)
  const edgeLayer = svgEl("g");
  visibleEdges.forEach((edge) => {
    const p1 = pos[edge.source];
    const p2 = pos[edge.target];
    if (!p1 || !p2) return;

    const key = `${edge.source}->${edge.target}`;
    const x1 = p1.x + p1.w / 2;
    const y1 = p1.y;
    const x2 = p2.x - p2.w / 2;
    const y2 = p2.y;
    const midX = (x1 + x2) / 2;

    const normMag = Math.min(1, edge.attribution_score / maxScore);
    const baseW = 1.2 + normMag * 4.4;
    const col = edge.signed_weight >= 0 ? "#2dd4bf" : "#fb7185";
    const baseOp = Math.min(0.75, 0.18 + normMag * 0.57);

    const path = svgEl("path", {
      d: `M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`,
      fill: "none",
      stroke: col,
      "stroke-width": baseW.toFixed(2),
      "stroke-opacity": baseOp.toFixed(2),
      class: "circuit-edge",
    });

    const srcNd = nodeMap[edge.source];
    const tgtNd = nodeMap[edge.target];
    const tipHtml = `
      <strong>Causal Edge #${edge.rank} (Top ${edge.rank_pct.toFixed(1)}%)</strong>
      <div class="tt-row"><span>Source</span><span>${srcNd.label}</span></div>
      <div class="tt-row"><span>Target</span><span>${tgtNd.label}</span></div>
      <div class="tt-row"><span>Signed Attribution</span><span>${fmtSigned(edge.signed_weight, 4)}</span></div>
      <div class="tt-row"><span>Causal Leverage</span><span>${edge.attribution_score.toFixed(4)}</span></div>
    `;
    path.addEventListener("mouseenter", (ev) => {
      state.circuitHoverEdge = key;
      showTooltip(tooltip, tipHtml, ev);
      applyHighlight(null, key);
      updateCircuitInspector(null, edge, visibleEdges, nodeMap);
    });
    path.addEventListener("mousemove", (ev) => showTooltip(tooltip, tipHtml, ev));
    path.addEventListener("mouseleave", () => {
      state.circuitHoverEdge = null;
      hideTooltip(tooltip);
      applyHighlight(state.circuitLockedNode, null);
      updateCircuitInspector(state.circuitLockedNode, null, visibleEdges, nodeMap);
    });
    edgeLayer.appendChild(path);
    edgeEls.push({ el: path, key, baseW, baseOp, normMag });
  });
  svg.appendChild(edgeLayer);

  // Draw nodes on top
  const nodeLayer = svgEl("g");
  const allNodes = [...graph.l1_nodes, ...graph.l2_nodes, ...graph.out_nodes];
  allNodes.forEach((nd) => {
    const p = pos[nd.id];
    const isLocked = state.circuitLockedNode === nd.id;

    const grp = svgEl("g", {
      class: "circuit-node",
      opacity: "1",
    });

    grp.appendChild(
      svgEl("rect", {
        x: p.x - p.w / 2,
        y: p.y - p.h / 2,
        width: p.w,
        height: p.h,
        rx: nd.layer === 3 ? 9 : 6,
        fill: isLocked ? "rgba(30, 41, 59, 0.98)" : "rgba(15, 23, 42, 0.94)",
        stroke: isLocked ? "#f8fafc" : nd.color,
        "stroke-width": isLocked ? 2.2 : nd.layer === 3 ? 1.8 : 1.2,
      })
    );

    grp.appendChild(
      svgEl("circle", {
        cx: p.x - p.w / 2 + 11,
        cy: p.y,
        r: nd.layer === 3 ? 4.5 : 3.5,
        fill: nd.color,
      })
    );

    grp.appendChild(
      svgEl(
        "text",
        {
          x: p.x - p.w / 2 + 21,
          y: p.y + (nd.layer === 3 ? 4 : 3.5),
          fill: "#f1f5f9",
          "font-size": nd.layer === 3 ? 11.5 : 10,
          "font-weight": nd.layer === 3 ? "700" : "600",
          "font-family": "monospace",
        },
        nd.label
      )
    );

    let tipHtml = `<strong>${nd.label}</strong>`;
    if (nd.layer === 1) {
      tipHtml += `
        <div class="tt-row"><span>Layer / Latent</span><span>L1 · z_${nd.latent_idx}</span></div>
        <div class="tt-row"><span>Behavior Group</span><span>${nd.behavior_name}</span></div>
        <div class="tt-row"><span>Monosemantic Purity</span><span>${nd.purity.toFixed(3)}</span></div>
        <div class="tt-row"><span>Fire Rate</span><span>${(nd.fire_rate * 100).toFixed(1)}%</span></div>
      `;
    } else if (nd.layer === 2) {
      tipHtml += `
        <div class="tt-row"><span>Layer / Latent</span><span>L2 · z_${nd.latent_idx}</span></div>
        <div class="tt-row"><span>Dominant Behavior</span><span>${nd.behavior_name}</span></div>
        <div class="tt-row"><span>Behavior Purity</span><span>${nd.behavior_purity.toFixed(3)}</span></div>
        <div class="tt-row"><span>Fire Rate</span><span>${(nd.fire_rate * 100).toFixed(1)}%</span></div>
      `;
    } else {
      tipHtml += `<div class="tt-row"><span>Output Logit</span><span>Behavior #${nd.behavior_idx}</span></div>`;
    }

    grp.addEventListener("mouseenter", (ev) => {
      showTooltip(tooltip, tipHtml, ev);
      if (!state.circuitLockedNode) {
        state.circuitHoverNode = nd.id;
        applyHighlight(nd.id, null);
        updateCircuitInspector(nd.id, null, visibleEdges, nodeMap);
      }
    });
    grp.addEventListener("mousemove", (ev) => showTooltip(tooltip, tipHtml, ev));
    grp.addEventListener("mouseleave", () => {
      hideTooltip(tooltip);
      if (!state.circuitLockedNode) {
        state.circuitHoverNode = null;
        applyHighlight(null, null);
        updateCircuitInspector(null, null, visibleEdges, nodeMap);
      }
    });
    grp.addEventListener("click", () => {
      state.circuitLockedNode = state.circuitLockedNode === nd.id ? null : nd.id;
      state.circuitHoverNode = null;
      renderCircuits();
    });
    nodeLayer.appendChild(grp);
    nodeEls.push({ el: grp, id: nd.id });
  });
  svg.appendChild(nodeLayer);

  applyHighlight(state.circuitLockedNode, null);
  updateCircuitInspector(state.circuitLockedNode, null, visibleEdges, nodeMap);
}

function updateCircuitInspector(nodeId, edge, visibleEdges, nodeMap) {
  const box = $("circuit-inspector");
  if (edge) {
    const s = nodeMap[edge.source];
    const t = nodeMap[edge.target];
    box.innerHTML = `<strong>Edge #${edge.rank}:</strong> <span class="mono">${s.label} → ${t.label}</span> · Signed attribution <strong>${fmtSigned(edge.signed_weight, 4)}</strong> · Causal leverage <strong>${edge.attribution_score.toFixed(4)}</strong> (Top ${edge.rank_pct.toFixed(1)}% of graph edges).`;
    return;
  }
  if (nodeId && nodeMap[nodeId]) {
    const nd = nodeMap[nodeId];
    const incoming = visibleEdges.filter((e) => e.target === nodeId);
    const outgoing = visibleEdges.filter((e) => e.source === nodeId);
    box.innerHTML = `<strong>Focused Node:</strong> <span class="mono">${nd.label}</span> (Layer ${nd.layer}) · <strong>${incoming.length}</strong> active upstream edges, <strong>${outgoing.length}</strong> active downstream edges at Top ${state.circuitPct}% retention. Click again or press "Clear Focus" to show all pathways.`;
    return;
  }
  box.textContent = `Showing ${visibleEdges.length} top-ranked graph edges (Top ${state.circuitPct}%). Click any Layer-1 concept, Layer-2 latent, or Output Behavior to lock its full upstream/downstream causal circuit.`;
}

function renderCircuitFaithfulnessSvg() {
  const curve = state.data.experiment4_circuits_and_splitting.causal_circuit.faithfulness_curve;
  const svg = $("svg-circuit-faithfulness");
  const tooltip = $("circuit-tooltip");
  svg.innerHTML = "";

  const pad = { left: 52, right: 18, top: 20, bottom: 40 };
  const W = 540;
  const H = 310;
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const sx = (pct) => pad.left + (pct / 100) * plotW;
  const sy = (r2) => pad.top + plotH - (Math.max(0, Math.min(1.04, r2)) / 1.04) * plotH;

  [0.0, 0.25, 0.5, 0.75, 1.0].forEach((tick) => {
    const py = sy(tick);
    svg.appendChild(svgEl("line", { x1: pad.left, y1: py, x2: W - pad.right, y2: py, stroke: "rgba(148,163,184,0.12)", "stroke-dasharray": "3 3" }));
    svg.appendChild(svgEl("text", { x: pad.left - 8, y: py + 3.5, fill: "#94a3b8", "font-size": 10, "font-family": "monospace", "text-anchor": "end" }, tick.toFixed(2)));
  });
  [0, 20, 40, 60, 80, 100].forEach((tick) => {
    const px = sx(tick);
    svg.appendChild(svgEl("line", { x1: px, y1: pad.top, x2: px, y2: H - pad.bottom, stroke: "rgba(148,163,184,0.09)", "stroke-dasharray": "3 3" }));
    svg.appendChild(svgEl("text", { x: px, y: H - pad.bottom + 15, fill: "#94a3b8", "font-size": 10, "font-family": "monospace", "text-anchor": "middle" }, `${tick}%`));
  });

  svg.appendChild(svgEl("line", { x1: pad.left, y1: H - pad.bottom, x2: W - pad.right, y2: H - pad.bottom, stroke: "rgba(148,163,184,0.35)" }));
  svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top, x2: pad.left, y2: H - pad.bottom, stroke: "rgba(148,163,184,0.35)" }));
  svg.appendChild(svgEl("text", { x: pad.left + plotW / 2, y: H - 7, fill: "#cbd5e1", "font-size": 11, "text-anchor": "middle" }, "Retained Circuit Edges (%)"));
  svg.appendChild(
    svgEl("text", { x: 14, y: pad.top + plotH / 2, fill: "#cbd5e1", "font-size": 11, "text-anchor": "middle", transform: `rotate(-90 14 ${pad.top + plotH / 2})` }, "Faithfulness R²")
  );

  // Shaded gain polygon between Top-K and Random
  const polyTop = curve.map((p) => `${sx(p.edge_pct).toFixed(1)},${sy(p.topk_faithfulness_r2).toFixed(1)}`);
  const polyBot = [...curve].reverse().map((p) => `${sx(p.edge_pct).toFixed(1)},${sy(p.random_faithfulness_r2_mean).toFixed(1)}`);
  svg.appendChild(svgEl("polygon", { points: [...polyTop, ...polyBot].join(" "), fill: "rgba(45, 212, 191, 0.12)" }));

  // Random baseline line
  const randD = curve.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.edge_pct).toFixed(1)} ${sy(p.random_faithfulness_r2_mean).toFixed(1)}`).join(" ");
  svg.appendChild(svgEl("path", { d: randD, fill: "none", stroke: "#fb7185", "stroke-width": 2.0, "stroke-dasharray": "5 4" }));

  // Top-K circuit line
  const topD = curve.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.edge_pct).toFixed(1)} ${sy(p.topk_faithfulness_r2).toFixed(1)}`).join(" ");
  svg.appendChild(svgEl("path", { d: topD, fill: "none", stroke: "#2dd4bf", "stroke-width": 2.5 }));

  // Live crosshair synced to slider
  const cx = sx(state.circuitPct);
  svg.appendChild(svgEl("line", { x1: cx, y1: pad.top, x2: cx, y2: H - pad.bottom, stroke: "#fbbf24", "stroke-width": 1.4, "stroke-dasharray": "3 3" }));

  curve.forEach((p) => {
    const px = sx(p.edge_pct);
    const pyTop = sy(p.topk_faithfulness_r2);
    const pyRnd = sy(p.random_faithfulness_r2_mean);
    const tipHtml = `
      <strong>Retained Top ${p.edge_pct}% (${p.n_edges_kept}/${p.n_edges_total} edges)</strong>
      <div class="tt-row"><span>Top-K Circuit R²</span><span style="color:#2dd4bf">${p.topk_faithfulness_r2.toFixed(4)}</span></div>
      <div class="tt-row"><span>Random Baseline R²</span><span style="color:#fb7185">${p.random_faithfulness_r2_mean.toFixed(4)} ± ${p.random_faithfulness_r2_std.toFixed(3)}</span></div>
      <div class="tt-row"><span>Top-K KL (nats)</span><span>${p.topk_kl_nats.toFixed(4)}</span></div>
    `;
    const dotTop = svgEl("circle", { cx: px, cy: pyTop, r: 4.8, fill: "#2dd4bf", stroke: "#070b14", "stroke-width": 1.5, style: "cursor:pointer;" });
    dotTop.addEventListener("mouseenter", (e) => showTooltip(tooltip, tipHtml, e));
    dotTop.addEventListener("mousemove", (e) => showTooltip(tooltip, tipHtml, e));
    dotTop.addEventListener("mouseleave", () => hideTooltip(tooltip));
    svg.appendChild(dotTop);
    svg.appendChild(svgEl("circle", { cx: px, cy: pyRnd, r: 3.6, fill: "#fb7185", stroke: "#070b14", "stroke-width": 1.2 }));
  });

  // Compact inline legend
  svg.appendChild(svgEl("rect", { x: W - 210, y: H - 90, width: 186, height: 42, rx: 6, fill: "rgba(7,11,20,0.88)", stroke: "rgba(148,163,184,0.22)" }));
  svg.appendChild(svgEl("line", { x1: W - 198, y1: H - 74, x2: W - 178, y2: H - 74, stroke: "#2dd4bf", "stroke-width": 2.4 }));
  svg.appendChild(svgEl("text", { x: W - 172, y: H - 70, fill: "#e2e8f0", "font-size": 10, "font-family": "monospace" }, "Top-K Causal Circuit"));
  svg.appendChild(svgEl("line", { x1: W - 198, y1: H - 57, x2: W - 178, y2: H - 57, stroke: "#fb7185", "stroke-width": 2.0, "stroke-dasharray": "4 3" }));
  svg.appendChild(svgEl("text", { x: W - 172, y: H - 53, fill: "#cbd5e1", "font-size": 10, "font-family": "monospace" }, "Random-Edge Baseline"));
}

function renderWidthSplittingSvg() {
  const ws = state.data.experiment4_circuits_and_splitting.width_splitting;
  const pts = ws.points;
  const svg = $("svg-width-splitting");
  const tooltip = $("circuit-tooltip");
  svg.innerHTML = "";

  const pad = { left: 46, right: 48, top: 38, bottom: 42 };
  const W = 540;
  const H = 310;
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const maxSplit = Math.max(12, ...pts.map((p) => p.total_split_latents)) * 1.3;
  const sx = (i) => pad.left + ((i + 0.5) / pts.length) * plotW;
  const sySplit = (v) => pad.top + plotH - (v / maxSplit) * plotH;
  const syMetric = (v) => pad.top + plotH - ((v - 0.7) / 0.34) * plotH;

  // Compact horizontal top legend bar (zero overlap with m=24 line or data curves)
  svg.appendChild(svgEl("rect", { x: pad.left, y: 6, width: plotW, height: 22, rx: 6, fill: "rgba(7,11,20,0.88)", stroke: "rgba(148,163,184,0.22)" }));
  svg.appendChild(svgEl("rect", { x: pad.left + 12, y: 13, width: 12, height: 8, rx: 2, fill: "rgba(99,102,241,0.5)", stroke: "#818cf8" }));
  svg.appendChild(svgEl("text", { x: pad.left + 30, y: 20, fill: "#e2e8f0", "font-size": 9.5, "font-family": "monospace" }, "Split Latents (+)"));
  svg.appendChild(svgEl("line", { x1: pad.left + 168, y1: 17, x2: pad.left + 184, y2: 17, stroke: "#38bdf8", "stroke-width": 2.2 }));
  svg.appendChild(svgEl("text", { x: pad.left + 190, y: 20, fill: "#7dd3fc", "font-size": 9.5, "font-family": "monospace" }, "FVE (R²)"));
  svg.appendChild(svgEl("line", { x1: pad.left + 276, y1: 17, x2: pad.left + 292, y2: 17, stroke: "#2dd4bf", "stroke-width": 2.2 }));
  svg.appendChild(svgEl("text", { x: pad.left + 298, y: 20, fill: "#5eead4", "font-size": 9.5, "font-family": "monospace" }, "Hungarian MMCS"));

  [0.75, 0.85, 0.95, 1.0].forEach((tick) => {
    const py = syMetric(tick);
    svg.appendChild(svgEl("line", { x1: pad.left, y1: py, x2: W - pad.right, y2: py, stroke: "rgba(148,163,184,0.11)", "stroke-dasharray": "3 3" }));
    svg.appendChild(svgEl("text", { x: W - pad.right + 6, y: py + 3.5, fill: "#2dd4bf", "font-size": 9.8, "font-family": "monospace" }, tick.toFixed(2)));
  });

  [0, 4, 8, 12].forEach((tick) => {
    if (tick > maxSplit) return;
    const py = sySplit(tick);
    svg.appendChild(svgEl("text", { x: pad.left - 8, y: py + 3.5, fill: "#a5b4fc", "font-size": 9.8, "font-family": "monospace", "text-anchor": "end" }, `+${tick}`));
  });

  svg.appendChild(svgEl("line", { x1: pad.left, y1: H - pad.bottom, x2: W - pad.right, y2: H - pad.bottom, stroke: "rgba(148,163,184,0.35)" }));
  svg.appendChild(svgEl("text", { x: pad.left + plotW / 2, y: H - 7, fill: "#cbd5e1", "font-size": 11, "text-anchor": "middle" }, "SAE Dictionary Width (n_latents, TopK k = 2)"));

  // Vertical reference at m = 24
  const idx24 = pts.findIndex((p) => p.n_latents === ws.n_true_concepts);
  if (idx24 >= 0) {
    const rx = sx(idx24);
    svg.appendChild(svgEl("line", { x1: rx, y1: pad.top, x2: rx, y2: H - pad.bottom, stroke: "#fbbf24", "stroke-width": 1.3, "stroke-dasharray": "4 4" }));
    svg.appendChild(svgEl("text", { x: rx + 6, y: pad.top + 13, fill: "#fbbf24", "font-size": 9.8, "font-weight": "700", "font-family": "monospace" }, `m=${ws.n_true_concepts} (true)`));
  }

  // Bars for excess split latents
  const barW = 44;
  pts.forEach((p, i) => {
    const cx = sx(i);
    const y = sySplit(p.total_split_latents);
    const h = H - pad.bottom - y;
    const tipHtml = `
      <strong>Width n = ${p.n_latents} (${p.expansion_ratio.toFixed(1)}× d_in)</strong>
      <div class="tt-row"><span>FVE (R²)</span><span style="color:#38bdf8">${p.fve.toFixed(4)}</span></div>
      <div class="tt-row"><span>Hungarian MMCS</span><span style="color:#2dd4bf">${p.hungarian_mmcs.toFixed(4)}</span></div>
      <div class="tt-row"><span>Recovered ≥ 0.95</span><span>${p.recovered_above_95}/24</span></div>
      <div class="tt-row"><span>Split Latents (cos≥0.70)</span><span style="color:#a5b4fc">+${p.total_split_latents} (${p.split_concepts_count} concepts)</span></div>
      <div class="tt-row"><span>Active Utilization</span><span>${p.utilization_pct.toFixed(1)}%</span></div>
    `;
    const rect = svgEl("rect", {
      x: cx - barW / 2,
      y,
      width: barW,
      height: Math.max(2, h),
      rx: 4,
      fill: "rgba(99, 102, 241, 0.34)",
      stroke: "#818cf8",
      "stroke-width": 1.2,
      style: "cursor:pointer;",
    });
    rect.addEventListener("mouseenter", (e) => showTooltip(tooltip, tipHtml, e));
    rect.addEventListener("mousemove", (e) => showTooltip(tooltip, tipHtml, e));
    rect.addEventListener("mouseleave", () => hideTooltip(tooltip));
    svg.appendChild(rect);
    svg.appendChild(svgEl("text", { x: cx, y: H - pad.bottom + 15, fill: "#cbd5e1", "font-size": 10, "font-family": "monospace", "text-anchor": "middle" }, `n=${p.n_latents}`));
  });

  // Lines for FVE & MMCS
  const fveD = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(i).toFixed(1)} ${syMetric(p.fve).toFixed(1)}`).join(" ");
  const mmcsD = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(i).toFixed(1)} ${syMetric(p.hungarian_mmcs).toFixed(1)}`).join(" ");
  svg.appendChild(svgEl("path", { d: fveD, fill: "none", stroke: "#38bdf8", "stroke-width": 2.2 }));
  svg.appendChild(svgEl("path", { d: mmcsD, fill: "none", stroke: "#2dd4bf", "stroke-width": 2.2 }));

  pts.forEach((p, i) => {
    const cx = sx(i);
    svg.appendChild(svgEl("circle", { cx, cy: syMetric(p.fve), r: 4.3, fill: "#38bdf8", stroke: "#070b14", "stroke-width": 1.3 }));
    svg.appendChild(svgEl("circle", { cx, cy: syMetric(p.hungarian_mmcs), r: 4.5, fill: "#2dd4bf", stroke: "#070b14", "stroke-width": 1.3 }));
  });
}

function renderCircuits() {
  const m = interpolateCircuitMetrics(state.circuitPct);
  $("circuit-pct-val").textContent = `Top ${state.circuitPct}%`;
  if (m) {
    $("circuit-edges-kept").textContent = `${m.n_edges_kept} / ${m.n_edges_total} (${state.circuitPct}%)`;
    $("circuit-r2-topk").textContent = m.topk_faithfulness_r2.toFixed(4);
    const delta = m.topk_faithfulness_r2 - m.random_faithfulness_r2_mean;
    $("circuit-r2-random").textContent = `${m.random_faithfulness_r2_mean.toFixed(4)} (${fmtSigned(delta, 2)} gap)`;
    $("circuit-kl-topk").textContent = `${m.topk_kl_nats.toFixed(4)} nats`;
  }
  renderCircuitGraph();
  renderCircuitFaithfulnessSvg();
  renderWidthSplittingSvg();
}

/* =========================================================================
 * Tab Navigation & Bootstrapping
 * ========================================================================= */
function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      state.activeTab = target;
      buttons.forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `panel-${target}`);
      });
      hideAllTooltips();
      if (target !== "superposition") stopSweep();
    });
  });
}

async function boot() {
  initTabs();
  window.addEventListener("scroll", hideAllTooltips, { passive: true });
  window.addEventListener("resize", hideAllTooltips, { passive: true });
  try {
    const resp = await fetch("./data/sae_atlas_data.json", { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} while fetching data/sae_atlas_data.json`);
    state.data = await resp.json();

    hydrateTopKpis();
    initSuperpositionTab();
    initParetoTab();
    initSteeringTab();
    initCircuitsTab();
  } catch (err) {
    const banner = $("load-error");
    banner.textContent =
      `Failed to load ./data/sae_atlas_data.json (${err.message}). ` +
      `If opening locally, serve via "python -m http.server 8000" from the repository root.`;
    banner.classList.remove("hidden");
  }
}

document.addEventListener("DOMContentLoaded", boot);
