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
  } catch (err) {
    const banner = $("load-error");
    banner.textContent =
      `Failed to load ./data/sae_atlas_data.json (${err.message}). ` +
      `If opening locally, serve via "python -m http.server 8000" from the repository root.`;
    banner.classList.remove("hidden");
  }
}

document.addEventListener("DOMContentLoaded", boot);
