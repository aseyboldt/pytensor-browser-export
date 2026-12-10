// Reading the draws (Arrow IPC streams, with Flechette) and plotting them (with
// Observable Plot), for any model: what to draw follows from the stored values' dims;
// a model adds overlays through its view (`app.js`).

import { tableFromIPC } from "https://cdn.jsdelivr.net/npm/@uwdata/flechette@2.8.1/+esm";
import * as Plot from "https://cdn.jsdelivr.net/npm/@observablehq/plot@0.6.19/+esm";

export { Plot };

/// The draws of Arrow IPC streams of nuts-rs's (`Run::finish`), a chain's each, the
/// first `rows` draws of each, or all, one chain after the other: their number
/// (`rows`); per column, its name, dims and shape, from the field's metadata (`fields`);
/// the coords of the dims, from the schema's (`coords`); and the values of a column as
/// floats, draw after draw, each in C order (`values(name)`, read once).
export function readArrow(streams, rows = null) {
  const tables = [streams].flat().map((bytes) => tableFromIPC(bytes));
  const taken = tables.map((table) => Math.min(rows ?? table.numRows, table.numRows));
  const total = taken.reduce((a, b) => a + b, 0);
  const fields = tables[0].schema.fields.map(({ name, metadata }) => {
    const dims = metadata?.get("dims")?.split(",") ?? [];
    const shape = metadata?.get("shape")?.split(",").map(Number) ?? [];
    return { name, dims, shape, size: shape.reduce((a, b) => a * b, 1) };
  });
  const read = new Map();
  const values = (name) => {
    if (read.has(name)) return read.get(name);
    const { size, dims } = fields.find((f) => f.name === name);
    const flat = new Float64Array(total * size);
    let row = 0;
    tables.forEach((table, t) => {
      const column = table.getChild(name).toArray();
      for (let i = 0; i < taken[t]; i++, row++) {
        if (dims.length) flat.set(column[i], row * size);
        else flat[row] = Number(column[i]);
      }
    });
    read.set(name, flat);
    return flat;
  };
  const coords = JSON.parse(tables[0].schema.metadata?.get("coords") ?? "{}");
  return { rows: total, fields, coords, values };
}

/// The labels of the scalars of `field` (`readArrow`), in C order, by its dims' coords
/// or, without, by index: `mu`, `theta[A]`, ...
export function labels({ name, dims, shape, size }, coords) {
  if (!dims.length) return [name];
  return Array.from({ length: size }, (_, flat) => {
    const index = [];
    for (let d = dims.length - 1; d >= 0; d--) {
      const k = flat % shape[d];
      flat = Math.floor(flat / shape[d]);
      index.unshift(coords[dims[d]]?.[k] ?? k);
    }
    return `${name}[${index.join(", ")}]`;
  });
}

/// The `q` quantile of the sorted `values`.
export function quantile(values, q) {
  return values[Math.min(values.length - 1, Math.floor(q * values.length))];
}

/// An HTML element of `tag`, with the attributes `attrs` (`text` for its text) and the
/// `children`.
export function html(tag, attrs = {}, children = []) {
  const e = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "text") e.textContent = value;
    else e.setAttribute(key, value);
  }
  e.append(...children);
  return e;
}

/// The value of the CSS custom property `name`, e.g. a colour of the palette, for the
/// current colour scheme.
export const css = (name) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/// Options every plot shares: the page's width and text colour.
export const BASE = {
  width: 680, marginLeft: 56, style: "color: var(--text-secondary); font-size: 11px",
};

/// Values with more scalars than this are summarized by a plot, not listed one by one.
const MANY = 30;

/// Values over two dims whose second has at most this many coords are plotted as a band
/// per coord of the second along the first.
const FEW = 8;

/// Whether the model's `view` hides the value `name` from the plots and the summary.
const hidden = (view, name) => view.hide?.(name) ?? false;

/// The positions of coords as a plot's x axis: dates for ISO dates, else the coords'
/// index, labelled by the coords.
function axisOf(coords) {
  if (coords.every((c) => /^\d{4}-\d{2}-\d{2}/.test(c))) {
    return { x: coords.map((c) => new Date(c)), scale: { type: "utc" } };
  }
  return { x: coords.map((_, k) => k), scale: { tickFormat: (k) => coords[k] } };
}

/// The colour scale of `chains` chains, with its legend: past the palette's eight
/// colours, every chain has the first.
function chainScale(chains) {
  const domain = Array.from({ length: chains }, (_, c) => `chain ${c + 1}`);
  if (chains > 8) return { domain, range: [css("--series-1")] };
  return { domain, range: domain.map((_, c) => css(`--chain-${c}`)), legend: true };
}

/// The draws of a finished sampling, as the plots take them: the posterior and the
/// sampler's stats (`readArrow`), the chains and draws per chain, every stored scalar
/// by label (`scalars`, `field` and index in it), and the draws of one (`column`).
export function draws(posterior, stats, chains) {
  const n = posterior.rows;
  const scalars = posterior.fields.flatMap((field) =>
    labels(field, posterior.coords).map((label, j) => ({ label, field, j })));
  const byLabel = new Map(scalars.map((s) => [s.label, s]));
  const column = (label) => {
    const { field, j } = byLabel.get(label);
    const values = posterior.values(field.name);
    return Float64Array.from({ length: n }, (_, i) => values[i * field.size + j]);
  };
  return { posterior, stats, chains, n, perChain: n / chains, scalars, column };
}

/// Mean, sd and 90% interval of every stored scalar, as table rows, but for values
/// with many scalars, which get a row saying where they are plotted.
export function summaryRows(result, view = {}) {
  const { n } = result;
  const rows = [];
  const fmt = (v) => v.toFixed(2);
  for (const field of result.posterior.fields.filter((f) => !hidden(view, f.name))) {
    if (field.size > MANY) {
      rows.push([field.name, `${field.size} values over ${field.dims.join(", ")}, plotted below`]);
      continue;
    }
    for (const { label } of result.scalars.filter((s) => s.field === field)) {
      const values = result.column(label).sort();
      const mean = values.reduce((a, b) => a + b, 0) / n;
      const sd = Math.sqrt(values.reduce((a, v) => a + (v - mean) ** 2, 0) / (n - 1));
      rows.push([label, fmt(mean), fmt(sd), fmt(quantile(values, 0.05)),
                 fmt(quantile(values, 0.95))]);
    }
  }
  return rows.map((cells) => {
    const row = html("tr");
    for (const cell of cells) row.append(html("td", { text: cell }));
    if (cells.length === 2) row.lastChild.colSpan = 4;
    return row;
  });
}

/// The posterior of each scalar of `field`, a value over one dim: its median, 50% and
/// 90% intervals, with the coord's label and position.
function quantiles(result, field) {
  const coords = result.posterior.coords[field.dims[0]] ??
    Array.from({ length: field.size }, (_, k) => String(k));
  const values = result.posterior.values(field.name);
  const { n } = result;
  return coords.map((label, k) => {
    const sorted = Float64Array.from({ length: n }, (_, i) => values[i * field.size + k]).sort();
    const [q05, q25, q50, q75, q95] = [0.05, 0.25, 0.5, 0.75, 0.95].map((p) => quantile(sorted, p));
    return { k, label, q05, q25, q50, q75, q95 };
  });
}

/// A value over one dim with few coords: a row per coord with the posterior's median,
/// 50% and 90% intervals, and the model's `overlay`, if any: per coord `k` a point `x`
/// with an interval from `lo` to `hi`, e.g. the effect a school reported.
function forestPlot(result, field, overlay) {
  const POSTERIOR = "posterior median, 50% and 90% intervals";
  const q = quantiles(result, field);
  const dy = overlay ? -4 : 0;
  const fmt = (v) => v.toFixed(2);
  const name = field.name;
  return Plot.plot({
    // Room for the longest label, at about 6.5 px a character.
    ...BASE, marginLeft: Math.max(80, 12 + 6.5 * Math.max(...q.map((r) => String(r.label).length))),
    height: 50 + 26 * q.length,
    x: { label: name, grid: true },
    // A point scale: a domain of two numbers would read as a continuous extent.
    y: { type: "point", domain: q.map((r) => r.k), tickFormat: (k) => q[k].label, label: null },
    color: { domain: overlay ? [POSTERIOR, overlay.label] : [POSTERIOR],
             range: [css("--series-1"), css("--series-2")], legend: true },
    marks: [
      Plot.ruleX([0], { strokeOpacity: 0.3 }),
      Plot.ruleY(q, { y: "k", x1: "q05", x2: "q95", stroke: () => POSTERIOR, strokeWidth: 1.5, dy }),
      Plot.ruleY(q, { y: "k", x1: "q25", x2: "q75", stroke: () => POSTERIOR, strokeWidth: 5,
                      strokeLinecap: "round", dy }),
      Plot.dot(q, { y: "k", x: "q50", fill: () => POSTERIOR, stroke: css("--surface"),
                    strokeWidth: 2, r: 4.5, dy, tip: true,
                    title: (r) => `${name}[${r.label}]: median ${fmt(r.q50)}\n` +
                      `50% ${fmt(r.q25)} to ${fmt(r.q75)}\n90% ${fmt(r.q05)} to ${fmt(r.q95)}` }),
      ...(overlay ? [
        Plot.ruleY(overlay.points, { y: "k", x1: "lo", x2: "hi", stroke: () => overlay.label,
                                     strokeWidth: 1.5, dy: 5 }),
        Plot.dot(overlay.points, { y: "k", x: "x", stroke: () => overlay.label,
                                   fill: css("--surface"), strokeWidth: 2, r: 3.5, dy: 5,
                                   tip: true, title: "title" }),
      ] : []),
    ],
  });
}

/// A value over one dim with many coords, e.g. days: the posterior's median and its
/// 50% and 90% bands along the coords, after the model's `transform`, if any, and its
/// `overlay` points beneath, e.g. the size of each day's return.
function bandPlot(result, field, { transform = (v) => v, label = field.name, overlay } = {}) {
  const POSTERIOR = "posterior median, 50% and 90% bands";
  const q = quantiles(result, field).map((r) => ({
    ...r, ...Object.fromEntries(["q05", "q25", "q50", "q75", "q95"].map((k) => [k, transform(r[k])])),
  }));
  const axis = axisOf(q.map((r) => r.label));
  const x = (r) => axis.x[r.k];
  const fmt = (v) => v.toPrecision(3);
  return Plot.plot({
    ...BASE, height: 260,
    x: { ...axis.scale, label: field.dims[0] },
    y: { label, grid: true },
    color: { domain: overlay ? [POSTERIOR, overlay.label] : [POSTERIOR],
             range: [css("--series-1"), css("--series-2")], legend: true },
    marks: [
      ...(overlay ? [Plot.dot(overlay.points, { x: (p) => axis.x[p.k], y: "y", r: 1.3,
                                                fill: () => overlay.label, fillOpacity: 0.45 })] : []),
      Plot.areaY(q, { x, y1: "q05", y2: "q95", fill: () => POSTERIOR, fillOpacity: 0.18 }),
      Plot.areaY(q, { x, y1: "q25", y2: "q75", fill: () => POSTERIOR, fillOpacity: 0.3 }),
      Plot.lineY(q, { x, y: "q50", stroke: () => POSTERIOR, strokeWidth: 1.5 }),
      Plot.tip(q, Plot.pointerX({ x, y: "q50", title: (r) => `${field.name}[${r.label}]\n` +
        `median ${fmt(r.q50)}\n50% ${fmt(r.q25)} to ${fmt(r.q75)}\n90% ${fmt(r.q05)} to ${fmt(r.q95)}` })),
    ],
  });
}

/// A value over two dims, the second with few coords, e.g. an effect by hour for working
/// days and the rest: per coord of the second, the posterior's median and 50% and 90%
/// bands along the first.
function profilePlot(result, field, { label = field.name } = {}) {
  const [rows, series] = field.shape;
  const coordsOf = (dim, length) => result.posterior.coords[dim] ??
    Array.from({ length }, (_, k) => String(k));
  const [xLabels, seriesLabels] = [coordsOf(field.dims[0], rows), coordsOf(field.dims[1], series)];
  const values = result.posterior.values(field.name);
  const { n } = result;
  const q = [];
  for (let j = 0; j < series; j++) {
    for (let k = 0; k < rows; k++) {
      const sorted = Float64Array.from({ length: n }, (_, i) => values[i * field.size + k * series + j]).sort();
      const [q05, q25, q50, q75, q95] = [0.05, 0.25, 0.5, 0.75, 0.95].map((p) => quantile(sorted, p));
      q.push({ k, series: String(seriesLabels[j]), label: xLabels[k], q05, q25, q50, q75, q95 });
    }
  }
  const axis = axisOf(xLabels.map(String));
  const x = (r) => axis.x[r.k];
  const domain = seriesLabels.map(String);
  const fmt = (v) => v.toPrecision(3);
  return Plot.plot({
    ...BASE, height: 260,
    x: { ...axis.scale, label: field.dims[0] },
    y: { label, grid: true },
    color: { domain, range: domain.map((_, j) => css(`--chain-${j}`)),
             legend: true },
    marks: [
      Plot.areaY(q, { x, y1: "q05", y2: "q95", z: "series", fill: "series", fillOpacity: 0.15 }),
      Plot.areaY(q, { x, y1: "q25", y2: "q75", z: "series", fill: "series", fillOpacity: 0.25 }),
      Plot.lineY(q, { x, y: "q50", z: "series", stroke: "series", strokeWidth: 1.5 }),
      Plot.tip(q, Plot.pointerX({ x, y: "q50", z: "series", title: (r) =>
        `${field.name}[${r.label}, ${r.series}]\nmedian ${fmt(r.q50)}\n` +
        `50% ${fmt(r.q25)} to ${fmt(r.q75)}\n90% ${fmt(r.q05)} to ${fmt(r.q95)}` })),
    ],
  });
}

/// The plots of a finished sampling (`draws`), with the model's `view`: per value over
/// one dim, its posterior along the dim's coords, with the view's `overlays` and
/// `bands` by value name (a band for many coords or the values the view lists in
/// `asBand`); per value over two dims, the second with few coords, a band per coord of
/// the second; per scalar value, its draws by chain; a scatter of two stored scalars,
/// coloured by the draws' Fisher distance, at first the view's `scatter`; and the
/// sampler's stats. The values `view.hide(name)` is true of are left out, here and in
/// `summaryRows`.
export function showPlots(result, view) {
  const { chains, perChain, stats } = result;
  const chainOf = (i) => `chain ${Math.floor(i / perChain) + 1}`;
  const sections = [html("h2", { text: "Posterior" })];

  const shown = result.posterior.fields.filter((f) => !hidden(view, f.name));
  for (const field of shown.filter((f) => f.dims.length === 1)) {
    const title = `${field.name}, by ${field.dims[0]}`;
    const plot = field.size > MANY || view.asBand?.includes(field.name)
      ? bandPlot(result, field, view.bands?.[field.name])
      : forestPlot(result, field, view.overlays?.[field.name]);
    sections.push(html("h3", { text: title }), plot);
  }
  for (const field of shown.filter((f) => f.dims.length === 2 && f.shape[1] <= FEW)) {
    sections.push(html("h3", { text: `${field.name}, by ${field.dims[0]} and ${field.dims[1]}` }),
                  profilePlot(result, field, view.bands?.[field.name]));
  }

  // Scalar values: their draws in the order sampled, a line per chain, and a rug of the
  // divergent draws below.
  const divergent = stats.values("diverging");
  const divergentDraws = Array.from(divergent.keys()).filter((i) => divergent[i]);
  const traces = shown.filter((f) => f.dims.length === 0).map((field) => {
    const all = result.column(field.name);
    let [lo, hi] = [Infinity, -Infinity];
    for (const v of all) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const rug = (hi - lo) * 0.1;
    return Plot.plot({
      ...BASE, height: 160,
      x: { label: "draw" }, y: { label: field.name, grid: true },
      color: { ...chainScale(chains), legend: false },
      marks: [
        Plot.lineY(all, { x: (_, i) => i % perChain, z: (_, i) => chainOf(i),
                          stroke: (_, i) => chainOf(i), strokeWidth: 1,
                          strokeOpacity: chains <= 8 ? 0.75 : 0.35, tip: true }),
        Plot.ruleX(divergentDraws, { x: (i) => i % perChain, y1: lo - rug, y2: lo - rug * 0.4,
                                     stroke: css("--text-primary"), strokeWidth: 1.5 }),
      ],
    });
  });
  if (traces.length) {
    sections.push(
      html("h3", { text: "Draws by chain" }),
      html("p", { class: "note", text: "Ticks along the bottom mark divergent draws." }),
      Plot.legend({ color: chainScale(chains), style: BASE.style }), ...traces);
  }

  sections.push(...scatterSection(result, view.scatter ?? {}, chainOf, view));
  sections.push(html("h2", { text: "Sampler" }), ...samplerPlots(result));
  return sections;
}

/// Two stored scalars against each other, each draw coloured by its Fisher distance:
/// grey for the typical draws, the worst tenth larger and on top, from orange to red.
/// The choices are the scalars of values with few, at first `initial`'s `x` and `y`.
function scatterSection(result, initial, chainOf, view) {
  const { stats, perChain } = result;
  const names = result.scalars.filter((s) => s.field.size <= MANY && !hidden(view, s.field.name))
    .map((s) => s.label);
  const scatter = html("div");
  const choose = (name, selected) => html("select", { name },
    names.map((label) => html("option", { value: label, text: label,
                                          ...(label === selected ? { selected: "" } : {}) })));
  const xSelect = choose("x", names.includes(initial.x) ? initial.x : names[0]);
  const ySelect = choose("y", names.includes(initial.y) ? initial.y : names[1] ?? names[0]);
  const logY = html("input", { type: "checkbox", style: "width: auto",
                               ...(initial.logY ? { checked: "" } : {}) });
  const fisher = stats.values("fisher_distance");
  const sortedFisher = fisher.slice().sort();
  const [q50, q90, q95, q995] = [0.5, 0.9, 0.95, 0.995].map((p) => quantile(sortedFisher, p));
  // The typical draws, small and faint, then the worst tenth on top, larger, the worst
  // last.
  const order = Array.from(fisher.keys()).sort((a, b) => fisher[a] - fisher[b]);
  const typical = order.filter((i) => fisher[i] <= q90);
  const tail = order.filter((i) => fisher[i] > q90);
  const draw = () => {
    const xs = result.column(xSelect.value), ys = result.column(ySelect.value);
    const log = logY.checked && ys.every((v) => v > 0);
    scatter.replaceChildren(Plot.plot({
      ...BASE, height: 320,
      x: { label: xSelect.value, grid: true },
      y: { label: ySelect.value, grid: true, type: log ? "log" : "linear", tickFormat: "~g" },
      color: { type: "log", label: "Fisher distance", legend: true, clamp: true, tickFormat: "~g",
               domain: [q50, q95, q995],
               range: [css("--heat-0"), css("--heat-1"), css("--heat-2")], interpolate: "hcl" },
      marks: [[typical, { r: 2, fillOpacity: 0.5 }],
              [tail, { r: 3.5, fillOpacity: 0.9, stroke: css("--surface"), strokeWidth: 0.75 }]]
        .map(([some, look]) => Plot.dot(some, {
          x: (i) => xs[i], y: (i) => ys[i], fill: (i) => fisher[i], ...look, tip: true,
          title: (i) => `${chainOf(i)}, draw ${i % perChain}\n` +
            `Fisher distance ${fisher[i].toPrecision(3)}\n` +
            `${xSelect.value} ${xs[i].toPrecision(3)}, ${ySelect.value} ${ys[i].toPrecision(3)}`,
        })),
    }));
  };
  for (const input of [xSelect, ySelect, logY]) input.addEventListener("change", draw);
  draw();
  return [
    html("h3", { text: "Draws against each other" }),
    html("p", { class: "note", text:
      "Coloured by each draw's Fisher distance, the sum of (p + g)² over the unconstrained " +
      "parameters, with p and g the position and the gradient of the log density after the " +
      "adapted mass matrix's transformation: zero where the posterior looks standard normal " +
      "to the sampler, large where the mass matrix fits it poorly. The worst tenth of the " +
      "draws are larger and drawn on top, from orange to red." }),
    html("div", { class: "controls" }, [
      html("label", {}, ["x ", xSelect]), html("label", {}, ["y ", ySelect]),
      html("label", {}, [logY, " log y"]),
    ]),
    scatter,
  ];
}

/// The sampler's stats: per unconstrained parameter and chain, the mean of (p + g)² over
/// the draws, the tree depth of the draws, and how the energy changes from draw to draw
/// against how it varies overall, with E-BFMI and the step size per chain.
function samplerPlots({ stats, chains, perChain }) {
  const [depth, energy, step_size, p, g] = ["depth", "energy", "step_size",
    "transformed_position", "transformed_gradient"].map(stats.values);
  const fmt = (v) => v.toPrecision(3);
  const out = [];

  // The Fisher divergence by parameter: which of them the mass matrix fits worst. A dot
  // per chain for a few parameters, a line per chain along them for many.
  const dim = p.length / stats.rows;
  const parameters = stats.coords.unconstrained_parameter ??
    Array.from({ length: dim }, (_, j) => String(j));
  const means = [];
  for (let c = 0; c < chains; c++) {
    const sums = new Float64Array(dim);
    for (let i = c * perChain; i < (c + 1) * perChain; i++) {
      for (let j = 0; j < dim; j++) sums[j] += (p[i * dim + j] + g[i * dim + j]) ** 2;
    }
    sums.forEach((sum, j) => means.push({ j, chain: `chain ${c + 1}`, value: sum / perChain }));
  }
  const title = (m) => `${parameters[m.j]}, ${m.chain}: ${fmt(m.value)}`;
  const LABEL = "mean of (p + g)² over draws";
  const byParameter = dim <= MANY
    ? Plot.plot({
      ...BASE, marginLeft: 100, height: 50 + 22 * dim,
      x: { type: "log", label: LABEL, grid: true, tickFormat: "~g" },
      y: { domain: parameters.map((_, j) => j), tickFormat: (j) => parameters[j], label: null },
      color: chainScale(chains),
      marks: [Plot.dot(means, { x: "value", y: "j", fill: "chain", stroke: css("--surface"),
                                strokeWidth: 1.5, r: 4, tip: true, title })],
    })
    : Plot.plot({
      ...BASE, height: 240,
      x: { label: "unconstrained parameter, in order", ticks: 3,
           tickFormat: (j) => parameters[j] ?? "" },
      y: { type: "log", label: LABEL, grid: true, tickFormat: "~g" },
      color: chainScale(chains),
      marks: [Plot.lineY(means, { x: "j", y: "value", z: "chain", stroke: "chain",
                                  strokeWidth: 1, strokeOpacity: 0.8, tip: true, title })],
    });
  out.push(
    html("h3", { text: "Fisher divergence by parameter" }),
    html("p", { class: "note", text:
      "Per unconstrained parameter and chain, the mean over the draws of (p + g)², the " +
      "terms of the Fisher distance: which parameters the mass matrix fits worst." }),
    byParameter);

  // Tree depth: a bar per depth, the number of draws that took it.
  out.push(html("h3", { text: "Tree depth" }), Plot.plot({
    ...BASE, height: 180,
    x: { label: "tree depth" }, y: { label: "draws", grid: true },
    marks: [
      Plot.barY(depth, Plot.groupX({ y: "count" }, { x: (d) => d, fill: css("--series-1"),
                                                      tip: true })),
      Plot.ruleY([0]),
    ],
  }));

  // Energy: the marginal energy, centred per chain, against the energy transitions
  // between consecutive draws. A transition distribution much narrower than the
  // marginal one (low E-BFMI) means the sampler explores the energy levels slowly.
  const marginal = [], transitions = [], bfmi = [];
  for (let c = 0; c < chains; c++) {
    const e = energy.slice(c * perChain, (c + 1) * perChain);
    const mean = e.reduce((a, b) => a + b, 0) / e.length;
    let num = 0, den = 0;
    e.forEach((v, i) => {
      marginal.push(v - mean);
      den += (v - mean) ** 2;
      if (i) { transitions.push(v - e[i - 1]); num += (v - e[i - 1]) ** 2; }
    });
    bfmi.push(num / den);
  }
  let [lo, hi] = [Infinity, -Infinity];
  for (const v of [...marginal, ...transitions]) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const thresholds = Array.from({ length: 41 }, (_, b) => lo + (hi - lo) * b / 40);
  const MARGINAL = "marginal energy, centred", TRANSITION = "energy transition";
  const histogram = (values, label) => [
    Plot.areaY(values, Plot.binX({ y: "proportion" }, { x: (v) => v, thresholds, curve: "step",
                                                       fill: () => label, fillOpacity: 0.15 })),
    Plot.lineY(values, Plot.binX({ y: "proportion" }, { x: (v) => v, thresholds, curve: "step",
                                                       stroke: () => label, strokeWidth: 2 })),
  ];
  const steps = Array.from({ length: chains }, (_, c) => step_size[c * perChain]);
  const meanDepth = depth.reduce((a, b) => a + b, 0) / depth.length;
  out.push(
    html("h3", { text: "Energy" }),
    html("p", { class: "note", text:
      `E-BFMI per chain: ${bfmi.map(fmt).join(", ")} (below 0.3 is a warning sign). ` +
      `Step size per chain: ${steps.map(fmt).join(", ")}. ` +
      `Mean tree depth: ${meanDepth.toFixed(2)}.` }),
    Plot.plot({
      ...BASE, height: 200,
      x: { label: "energy" }, y: { label: "share of draws", grid: true },
      color: { domain: [MARGINAL, TRANSITION], range: [css("--series-1"), css("--series-2")],
               legend: true },
      marks: [...histogram(marginal, MARGINAL), ...histogram(transitions, TRANSITION),
              Plot.ruleY([0])],
    }));
  return out;
}
