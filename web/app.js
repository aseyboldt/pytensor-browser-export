// The page: a model to pick, its data to enter, the sampler's settings, and the
// results. Each model has an input panel that gives its dataset, or the problem with
// it, and the view of its results (`plots.js`): overlays of the data, the first scatter.

import { Plot, html, css, BASE, readArrow, draws, summaryRows, showPlots } from "./plots.js";
import { SOURCES, PARAMETRIZATION, parseBikes, bikeDataset } from "./bike.js";

const $ = (id) => document.getElementById(id);
const [form, progressCard, status, problem, summary, plots] =
  ["settings", "progress", "status", "problem", "summary", "plots"].map($);
const sampleButton = form.querySelector("button[type=submit]");
const stopButton = $("stop");

/// Is a sampling running? Are the models set up, for `refresh`?
let running = false, ready = false;
/// The model picked.
let current = "eight_schools";
/// The running or last sampling: its model, view and chains, the message that samples a
/// chain, the chains not started yet, per chain its latest progress (`reports`) and, once
/// done, its draws (`traces`), and the progress card.
let run;
/// Per model, what the page shows of its last sampling: the progress card's contents,
/// the status line, the summary's rows and the plots. Choosing a model shows its own.
const shown = {};

/// Whether `text` is a number.
const numeric = (text) => text.trim() !== "" && Number.isFinite(Number(text));

/// `text` as an ISO date (`2008-05-05`), if it is a date.
function isoDate(text) {
  if (/^\d{4}-\d{2}-\d{2}/.test(text)) return text.slice(0, 10);
  if (numeric(text)) return null;
  const time = Date.parse(text);
  return Number.isNaN(time) ? null : new Date(time).toISOString().slice(0, 10);
}

/// A table typed or pasted, or read from a CSV file: its columns of text, separated by
/// commas, semicolons, tabs or spaces, and their names from the first line if it holds
/// names, else `column 1`, ...
function parseTable(text) {
  const lines = text.split(/\r?\n/).map((line) => line.trim()).filter((line) => line);
  const [delimiter, count] = [",", ";", "\t"]
    .map((d) => [d, (lines[0] ?? "").split(d).length])
    .sort((a, b) => b[1] - a[1])[0];
  const split = count > 1
    ? (line) => line.split(delimiter).map((c) => c.trim().replace(/^"(.*)"$/, "$1"))
    : (line) => line.split(/\s+/);
  const rows = lines.map(split);
  const named = rows.length > 1 && rows[0].some((c) => !numeric(c) && !isoDate(c));
  const header = named ? rows.shift() : (rows[0] ?? []).map((_, k) => `column ${k + 1}`);
  return { header, columns: header.map((_, k) => rows.map((row) => row[k] ?? "")) };
}

/// The ways to give a panel a table as text: a CSV file to open, or to drop on the
/// panel's `zone`, and a box to paste into, with the `placeholder` as an example.
/// `load(text, name)` takes the text and where it came from.
function fileSources(zone, load, placeholder) {
  const file = html("input", { type: "file", accept: ".csv,.tsv,.txt,text/csv,text/plain" });
  file.addEventListener("change", async () => {
    if (file.files[0]) load(await file.files[0].text(), file.files[0].name);
    // So that opening the same file again, e.g. after editing it, loads it again.
    file.value = "";
  });
  zone.classList.add("dropzone");
  zone.addEventListener("dragover", (event) => {
    event.preventDefault();
    zone.classList.add("dragging");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragging"));
  zone.addEventListener("drop", async (event) => {
    event.preventDefault();
    zone.classList.remove("dragging");
    const dropped = event.dataTransfer.files[0];
    if (dropped) load(await dropped.text(), dropped.name);
  });
  const pasted = html("textarea", { spellcheck: "false", placeholder });
  const usePasted = html("button", { type: "button", text: "Use the pasted data" });
  usePasted.addEventListener("click", () => load(pasted.value, "pasted data"));
  return {
    picker: [html("label", { class: "file" }, ["Open a CSV file… ", file]),
             html("span", { class: "note", text: "or drop one here" })],
    paste: html("details", {}, [html("summary", { text: "Paste data" }), pasted, usePasted]),
  };
}

// Eight schools: a table of schools, each with a name, the effect it reported and the
// standard error of that, typed, or loaded from a CSV file or pasted text.

const SCHOOLS = [
  ["A", 28, 15], ["B", 8, 10], ["C", -3, 16], ["D", 7, 11],
  ["E", -1, 9], ["F", 1, 11], ["G", 18, 10], ["H", 12, 18],
];

function schoolsPanel(changed) {
  let rows = [];
  const body = html("tbody");
  const reset = () => {
    rows = SCHOOLS.map(([name, y, sigma]) => ({ name, y: String(y), sigma: String(sigma) }));
    render();
  };
  const cell = (row, key, attrs) => {
    const input = html("input", { value: row[key], "aria-label": attrs.label, ...attrs.input });
    input.addEventListener("input", () => { row[key] = input.value; changed(); });
    row.inputs[key] = input;
    return html("td", {}, [input]);
  };
  const render = () => {
    body.replaceChildren(...rows.map((row, k) => {
      row.inputs = {};
      const remove = html("button", { type: "button", class: "remove", text: "×",
                                      "aria-label": `Remove school ${row.name || k + 1}` });
      remove.addEventListener("click", () => { rows.splice(k, 1); render(); });
      return html("tr", {}, [
        cell(row, "name", { label: "Name", input: { type: "text", class: "name" } }),
        cell(row, "y", { label: "Effect", input: { type: "number", step: "any" } }),
        cell(row, "sigma", { label: "Standard error", input: { type: "number", step: "any", min: "0" } }),
        html("td", {}, [remove]),
      ]);
    }));
    changed();
  };
  const add = html("button", { type: "button", text: "Add school" });
  add.addEventListener("click", () => {
    rows.push({ name: "", y: "", sigma: "" });
    render();
    rows.at(-1).inputs.name.focus();
  });
  const example = html("button", { type: "button", text: "Reset to the eight schools" });
  const sourceLine = html("p", { class: "note" });
  example.addEventListener("click", () => {
    sourceLine.textContent = "";
    reset();
  });

  /// Fill the table from a table as text: the effects and standard errors from the
  /// columns named so (`effect`, `y`, ...; `se`, `sigma`, `std error`, ...), else the
  /// first two columns of numbers, and the names from the first other column.
  const load = (text, name) => {
    const { header, columns } = parseTable(text);
    const all = header.map((_, k) => k);
    const numbers = all.filter((k) => columns[k].length && columns[k].every(numeric));
    const named = (pattern) => numbers.find((k) => pattern.test(header[k].trim()));
    const y = named(/^(y|effects?|estimates?|mean)\b/i) ?? numbers[0];
    const sigma = named(/^(se|sigma|sd|std\.?( ?err(or)?)?|standard error)\b/i) ??
      numbers.find((k) => k !== y);
    if (y === undefined || sigma === undefined || y === sigma) {
      sourceLine.textContent = `${name} needs two columns of numbers: an effect and a ` +
        "standard error per school.";
      sourceLine.className = "error";
      return;
    }
    const names = all.find((k) => !numbers.includes(k));
    rows = columns[y].map((_, r) => ({
      name: names === undefined ? "" : columns[names][r], y: columns[y][r], sigma: columns[sigma][r],
    }));
    sourceLine.className = "note";
    sourceLine.textContent = `${name}: ${rows.length} schools, effects from "${header[y]}", ` +
      `standard errors from "${header[sigma]}"` +
      (names === undefined ? "." : `, names from "${header[names]}".`);
    render();
  };

  const element = html("div");
  const sources = fileSources(element, load, "school,effect,se\nA,28,15\nB,8,10\n…");
  element.append(
    html("p", { class: "note", text:
      "Rubin's eight schools: each school reported the effect of a coaching programme and " +
      "its standard error. The model pools the effects, as much as they agree." }),
    html("div", { class: "row" }, sources.picker),
    sources.paste,
    sourceLine,
    html("table", { class: "editable" }, [
      html("thead", {}, [html("tr", {}, ["School", "Effect", "Standard error", ""]
        .map((text) => html("th", { text })))]),
      body,
    ]),
    html("div", { class: "row" }, [add, example]),
  );
  reset();

  /// The dataset, or the problem with it; marks the cells at fault.
  const dataset = () => {
    if (!rows.length) return { problem: "Add a school." };
    let first = null;
    const check = (row, key, ok) => {
      row.inputs[key].setAttribute("aria-invalid", String(!ok));
      if (!ok && !first) first = row;
      return ok;
    };
    for (const row of rows) {
      check(row, "y", numeric(row.y));
      check(row, "sigma", numeric(row.sigma) && Number(row.sigma) > 0);
    }
    if (first) {
      const k = rows.indexOf(first) + 1;
      return { problem: `School ${first.name || k} needs an effect and a positive standard error.` };
    }
    const school = rows.map((row, k) => row.name.trim() || String(k + 1));
    const y = Float64Array.from(rows, (row) => Number(row.y));
    const sigma = Float64Array.from(rows, (row) => Number(row.sigma));
    return {
      data: { y, sigma },
      coords: { school },
      view: {
        overlays: {
          theta: {
            label: "reported effect ± standard error",
            points: school.map((label, k) => ({
              k, x: y[k], lo: y[k] - sigma[k], hi: y[k] + sigma[k],
              title: `${label} reported ${y[k]} ± ${sigma[k]}`,
            })),
          },
        },
        scatter: { x: `theta[${school[0]}]`, y: "tau", logY: true },
      },
    };
  };
  return { element, dataset };
}

// Bike sharing: the hourly rentals of the example, over a range of days, and how each
// source of variance is parametrized.


function bikePanel(changed) {
  /// The example's columns (`parseBikes`) and its rentals per day, once loaded.
  let table = null, daily = [];
  const from = html("input", { type: "date", "aria-label": "From" });
  const to = html("input", { type: "date", "aria-label": "To" });
  const sourceLine = html("p", { class: "note" });
  const preview = html("div");
  for (const input of [from, to]) input.addEventListener("change", changed);

  // Per source, its parametrization: 1 centered, 0 non-centered.
  const parametrization = Object.fromEntries(SOURCES.map((source) => {
    const input = html("input", { type: "number", min: "0", max: "1", step: "0.1",
                                  value: String(PARAMETRIZATION[source]), "aria-label": source });
    input.addEventListener("input", changed);
    return [source, input];
  }));

  const element = html("div");
  element.append(
    html("p", { class: "note", text:
      "Hourly rentals of Capital Bikeshare in Washington, D.C., in 2011 and 2012, with the " +
      "weather. A negative binomial regression of the counts: the log rate adds up effects of " +
      "the month, the weekday, the day, the hour (for working days and the rest), the weather " +
      "(relative to clear), the temperature (a spline), the humidity and the wind. The variance " +
      "of the effects is split between their sources; the slopes of humidity and wind and the " +
      "overdispersion of the counts have priors of their own. Every hour modelled adds to the " +
      "time a draw takes." }),
    html("p", { class: "note" }, [
      "Data: Fanaee-T and Gama (2013), from the ",
      html("a", { href: "https://doi.org/10.24432/C5W894", text: "UCI Machine Learning Repository" }),
      ", CC BY 4.0.",
    ]),
    html("div", { class: "choices" }, [
      html("label", {}, ["From ", from]),
      html("label", {}, ["to ", to]),
    ]),
    sourceLine,
    preview,
    html("details", {}, [
      html("summary", { text: "Parametrization" }),
      html("p", { class: "note", text:
        "Per source of variance, between centered (1) and non-centered (0): its effects are " +
        "sd ** (1 - p) * <source>_raw, where <source>_raw has the standard deviation sd ** p." }),
      html("div", { class: "row" }, Object.entries(parametrization).map(([source, input]) =>
        html("label", {}, [`${source} `, input]))),
    ]),
  );

  const loadExample = async () => {
    const response = await fetch("examples/bike_sharing.csv");
    table = parseBikes(await response.text());
    for (const input of [from, to]) [input.min, input.max] = [table.date[0], table.date.at(-1)];
    // All of it, at first.
    [from.value, to.value] = [table.date[0], table.date.at(-1)];
    const perDay = new Map();
    table.date.forEach((d, i) => perDay.set(d, (perDay.get(d) ?? 0) + table.rentals[i]));
    daily = [...perDay].map(([date, rentals]) => ({ date: new Date(date), rentals }));
    changed();
  };

  /// The dataset of the range, or the problem with it; redraws the preview.
  const dataset = () => {
    if (!table) return { problem: "Loading the data…" };
    preview.replaceChildren(Plot.plot({
      ...BASE, height: 140,
      x: { type: "utc", label: "date" },
      y: { label: "rentals per day", grid: true },
      marks: [
        ...(from.value && to.value ? [Plot.rectX([0], {
          x1: new Date(from.value), x2: new Date(to.value), fill: css("--series-1"), fillOpacity: 0.15,
        })] : []),
        Plot.lineY(daily, { x: "date", y: "rentals", stroke: css("--text-secondary"), strokeWidth: 0.75 }),
      ],
    }));
    if (!from.value || !to.value || from.value > to.value) {
      sourceLine.textContent = "";
      return { problem: "Choose a range of days, the first before the last." };
    }
    const choice = Object.fromEntries(
      Object.entries(parametrization).map(([source, input]) => [source, Number(input.value)]));
    if (Object.values(choice).some((p) => !(p >= 0 && p <= 1))) {
      return { problem: "A parametrization is a number from 0 to 1." };
    }
    const set = bikeDataset(table, from.value, to.value, choice);
    if (set.problem) {
      sourceLine.textContent = "";
      return set;
    }
    const { hours, days, months } = set.info;
    sourceLine.textContent = `${hours} hours over ${days} days in ${months} ` +
      `month${months > 1 ? "s" : ""} are modelled.`;
    return {
      data: set.data,
      shapes: set.shapes,
      coords: set.coords,
      view: {
        // With every source centered, the raw effects are the effects.
        hide: (name) => name.endsWith("_raw"),
        asBand: ["hour_effect", "day_effect"],
        bands: {
          temperature_curve: { label: "effect on the log rate" },
          hour_profile: { label: "effect on the log rate" },
          hour_workingday_effect: { label: "effect on the log rate" },
        },
        scatter: { x: "total_sigma", y: "variance_share[day]" },
      },
    };
  };
  return { element, dataset, loadExample };
}

// The models, the picker and the sampler's settings.

const panels = $("panels");
const MODELS = {
  eight_schools: { title: "Eight schools", settings: { chains: 4, tune: 1000, draws: 1000 },
                   panel: schoolsPanel(refresh) },
  bike_sharing: { title: "Bike sharing", settings: { chains: 4, tune: 500, draws: 500 },
                  panel: bikePanel(refresh) },
};
ready = true;

const picker = $("picker");
for (const [name, model] of Object.entries(MODELS)) {
  const radio = html("input", { type: "radio", name: "model", value: name });
  radio.addEventListener("change", () => choose(name));
  picker.append(html("label", {}, [radio, model.title]));
  model.panel.element.hidden = true;
  panels.append(model.panel.element);
}

/// Show the model `name`'s panel, with its sampler settings.
function choose(name) {
  current = name;
  picker.querySelector(`input[value=${name}]`).checked = true;
  for (const [other, model] of Object.entries(MODELS)) model.panel.element.hidden = other !== name;
  for (const [key, value] of Object.entries(MODELS[name].settings)) form.elements[key].value = value;
  if (MODELS[name].panel.loadExample && !MODELS[name].loaded) {
    MODELS[name].loaded = true;
    MODELS[name].panel.loadExample();
  }
  show(name);
  refresh();
}

/// Show what the page has of the model `name`'s last sampling, if any.
function show(name) {
  const { progress = null, text = "", error = false, rows = null, sections = [] } = shown[name] ?? {};
  progressCard.replaceChildren(...(progress ?? []));
  progressCard.hidden = !progress;
  status.className = error ? "error" : "";
  status.textContent = text;
  summary.tBodies[0].replaceChildren(...(rows ?? []));
  summary.hidden = !rows;
  plots.replaceChildren(...sections);
}

/// Record `state` of the model `name`'s sampling, and show it if it is the model shown.
function record(name, state) {
  shown[name] = { ...shown[name], ...state };
  if (name === current) show(name);
}

/// Check the current model's dataset: the Sample button is enabled only for a valid one.
function refresh() {
  if (!ready) return;
  const { problem: text } = MODELS[current].panel.dataset();
  problem.textContent = text ?? "";
  sampleButton.disabled = running || Boolean(text);
}

/// Seconds as text, e.g. "12 s" or "3 min 20 s".
function duration(seconds) {
  if (seconds < 10) return `${seconds.toFixed(1)} s`;
  if (seconds < 60) return `${Math.round(seconds)} s`;
  return `${Math.floor(seconds / 60)} min ${String(Math.round(seconds % 60)).padStart(2, "0")} s`;
}

/// The sampler's progress in the progress card, after nutpie's: the draws of all
/// chains, the time so far and an estimate of the time left, and a row per chain with
/// its draws, divergences, step size, and the gradients and log Fisher distance of
/// its latest draw. Chains still tuning have pale bars. `update` takes the seconds
/// so far and the reports of the chains (`Run::progress`, src/lib.rs); `finish` the
/// seconds it took, or null if it failed, and whether it was stopped.
function progressView(chains) {
  const fill = (color) => {
    const element = html("div", { class: "fill" });
    if (color) element.style.background = color;
    return element;
  };
  const phase = html("strong", { text: "Starting…" });
  const time = html("span", { class: "note" });
  const totalFill = fill();
  const cells = (c) => ({
    fill: fill(`var(--chain-${c}, var(--series-1))`),
    draws: html("td"), divergences: html("td"), stepSize: html("td"),
    gradients: html("td"), logFisher: html("td"),
  });
  const rows = Array.from({ length: chains }, (_, c) => cells(c));
  const nodes = [
    html("div", { class: "head" }, [phase, time]),
    html("div", { class: "bar total" }, [totalFill]),
    html("table", {}, [
      html("thead", {}, [html("tr", {}, ["Chain", "", "Draws", "Divergences", "Step size",
        "Gradients/draw", "Log Fisher"].map((text) => html("th", { text })))]),
      html("tbody", {}, rows.map((row, c) => html("tr", {}, [
        html("td", {}, [html("span", { class: "swatch",
          style: `background: var(--chain-${c}, var(--series-1))` }), String(c)]),
        html("td", { class: "bar-cell" }, [html("div", { class: "bar" }, [row.fill])]),
        row.draws, row.divergences, row.stepSize, row.gradients, row.logFisher,
      ]))),
    ]),
  ];
  const number = (value, digits) => (value === null ? "–" : value.toFixed(digits));
  return {
    nodes,
    update({ elapsed, chains }) {
      let finished = 0, total = 0, tuning = false;
      chains.forEach((chain, c) => {
        const row = rows[c];
        row.fill.style.width = `${(100 * chain.finished) / chain.total}%`;
        row.fill.classList.toggle("tuning", chain.tuning);
        row.draws.textContent = chain.finished;
        row.divergences.textContent = chain.divergences;
        row.stepSize.textContent = chain.finished ? number(chain.step_size, 2) : "–";
        row.gradients.textContent = chain.finished ? chain.gradients : "–";
        row.logFisher.textContent = chain.finished ? number(chain.log_fisher, 2) : "–";
        finished += chain.finished;
        total += chain.total;
        tuning ||= chain.tuning && chain.finished < chain.total;
      });
      totalFill.style.width = `${(100 * finished) / total}%`;
      phase.textContent = `${tuning ? "Tuning" : "Sampling"}: ${finished} of ${total} draws`;
      // The time left is that of the draws left at the pace so far, of all chains
      // together, as many of them run at once.
      const left = finished ? (elapsed * (total - finished)) / finished : null;
      time.textContent = `${duration(elapsed)}` +
        (left === null ? "" : `, about ${duration(left)} left`);
    },
    finish(seconds, stopped = false) {
      if (seconds === null) {
        phase.textContent = "Failed";
        return;
      }
      time.textContent = duration(seconds);
      if (stopped) {
        phase.textContent = "Stopped";
        return;
      }
      totalFill.style.width = "100%";
      for (const row of rows) {
        row.fill.style.width = "100%";
        row.fill.classList.remove("tuning");
      }
      phase.textContent = "Done";
    },
  };
}

// Sampling: a chain per web worker (`worker.js`), as many at once as the machine has
// cores, the others queued. The wasm module is compiled once, for all workers.

const wasmModule = WebAssembly.compileStreaming(fetch("pkg/browser_demo_bg.wasm"));
/// The workers, started as needed, each with the chain it samples, if any.
const workers = [];
const MAX_WORKERS = Math.max(1, navigator.hardwareConcurrency || 4);

/// A worker, started and sent the wasm module.
async function startWorker() {
  const worker = new Worker("worker.js", { type: "module" });
  worker.postMessage({ module: await wasmModule });
  worker.onmessage = ({ data }) => received(data);
  return worker;
}

/// A chain's progress before it starts.
const waiting = (settings) => ({ finished: 0, total: settings.tune + settings.draws,
  divergences: 0, tuning: true, step_size: null, gradients: 0, log_fisher: null });

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const dataset = MODELS[current].panel.dataset();
  if (dataset.problem) return;
  const settings = Object.fromEntries(
    ["seed", "chains", "tune", "draws"].map((key) => [key, Number(form.elements[key].value)]));
  settings.mass_matrix = form.elements.mass_matrix.value;
  const { chains, ...config } = settings;
  run = {
    model: current, view: dataset.view, chains,
    message: { model: current, data: dataset.data, shapes: dataset.shapes,
               coords: dataset.coords, ...config },
    queue: Array.from({ length: chains }, (_, c) => c),
    reports: Array.from({ length: chains }, () => waiting(settings)),
    traces: [], error: null, stopped: false, start: performance.now(),
    card: progressView(chains),
  };
  running = true;
  refresh();
  stopButton.hidden = false;
  stopButton.disabled = false;
  shown[current] = { progress: run.card.nodes };
  show(current);
  while (workers.length < Math.min(chains, MAX_WORKERS)) {
    workers.push({ worker: await startWorker(), chain: null });
  }
  for (const slot of workers) next(slot);
  // Stopped while the workers started.
  if (!workers.some((s) => s.chain !== null)) finish((performance.now() - run.start) / 1000);
});

/// Give the worker of `slot` the next chain in the queue, if any.
function next(slot) {
  slot.chain = run.queue.shift() ?? null;
  if (slot.chain !== null) slot.worker.postMessage({ chain: slot.chain, ...run.message });
}

/// Stop the sampling: drop the chains not started, and have the running ones stop,
/// keeping their draws so far.
function stop() {
  run.stopped = true;
  run.queue = [];
  stopButton.disabled = true;
  for (const slot of workers) if (slot.chain !== null) slot.worker.postMessage({ stop: true });
}
stopButton.addEventListener("click", stop);

/// A message of the worker sampling `data.chain`.
function received(data) {
  const elapsed = (performance.now() - run.start) / 1000;
  if ("progress" in data) {
    run.reports[data.chain] = data.progress;
    run.card.update({ elapsed, chains: run.reports });
    return;
  }
  const slot = workers.find((s) => s.chain === data.chain);
  if (data.error) {
    run.error ??= `chain ${data.chain}: ${data.error}`;
    if (!run.stopped) stop();
  } else {
    run.traces[data.chain] = data;
    if (data.stopped) run.stopped = true;
  }
  next(slot);
  if (workers.some((s) => s.chain !== null)) return;
  finish(elapsed);
}

/// All chains are done, or stopped: show their draws, of the chains that have any, each
/// cut to the shortest, so that the chains have equally many.
function finish(seconds) {
  running = false;
  refresh();
  stopButton.hidden = true;
  run.card.finish(run.error ? null : seconds, run.stopped);
  if (run.error) {
    record(run.model, { text: run.error, error: true });
    return;
  }
  const traces = run.traces.filter(Boolean)
    .map((trace) => ({ ...trace, rows: readArrow(trace.sampleStats).rows }))
    .filter((trace) => trace.rows > 0);
  if (!traces.length) {
    record(run.model, { text: "Stopped before any draws after tuning.", error: true });
    return;
  }
  const rows = Math.min(...traces.map((trace) => trace.rows));
  const result = draws(readArrow(traces.map((t) => t.posterior), rows),
                       readArrow(traces.map((t) => t.sampleStats), rows), traces.length);
  const divergences = result.stats.values("diverging").reduce((a, b) => a + b, 0);
  const stopped = run.stopped
    ? ` Stopped: ${traces.length} of ${run.chains} chains with draws, ${rows} each.` : "";
  record(run.model, {
    text: `${MODELS[run.model].title}: ${result.n} draws in ${seconds.toFixed(2)} s, ` +
      `${divergences} divergent after tuning.${stopped}`,
    rows: summaryRows(result, run.view),
    sections: showPlots(result, run.view),
  });
}

// `index.html?model=bike_sharing` picks a model, `?autostart` samples right
// away, e.g. for a headless browser.
const query = new URLSearchParams(location.search);
choose(MODELS[query.get("model")] ? query.get("model") : "eight_schools");
if (query.has("autostart")) {
  // The example of a model loads asynchronously.
  const start = () => (sampleButton.disabled ? setTimeout(start, 100) : form.requestSubmit());
  start();
}
