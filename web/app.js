// The page: a model to pick, its data to enter, the sampler's settings, and the
// results. Each model has an input panel that gives its dataset, or the problem with
// it, and the view of its results (`plots.js`): overlays of the data, the first scatter.

import { Plot, html, css, BASE, readArrow, draws, summaryRows, showPlots } from "./plots.js";

const worker = new Worker("worker.js", { type: "module" });
const $ = (id) => document.getElementById(id);
const [form, progressCard, status, problem, summary, plots] =
  ["settings", "progress", "status", "problem", "summary", "plots"].map($);
const sampleButton = form.querySelector("button[type=submit]");

/// Is a sampling running? Are the models set up, for `refresh`?
let running = false, ready = false;
/// The model picked.
let current = "eight_schools";
/// The model and view of the running or last sampling, and its progress view.
let run;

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

// Stochastic volatility: daily returns, or prices to take them from, with dates if
// there are, from the example, a CSV file or pasted text, and the days to model.

/// The days of the example to model at first: the crash of 2008, about 290 days.
const EXAMPLE_RANGE = ["2008-05-05", "2009-06-30"];
/// The days of other data to model at first: the last ones, as sampling takes longer
/// with every day.
const DAYS = 300;

function volatilityPanel(changed) {
  /// The table loaded, its name, and the choices made of it.
  let table = null, source = "";
  const dateSelect = html("select", { "aria-label": "Date column" });
  const valueSelect = html("select", { "aria-label": "Value column" });
  const kind = html("select", { "aria-label": "The values are" }, [
    html("option", { value: "returns", text: "log returns" }),
    html("option", { value: "prices", text: "prices" }),
  ]);
  const from = html("input", { "aria-label": "From" });
  const to = html("input", { "aria-label": "To" });
  const sourceLine = html("p", { class: "note" });
  const preview = html("div");
  const choices = html("div", { class: "choices", hidden: "" }, [
    html("label", {}, ["Dates ", dateSelect]),
    html("label", {}, ["Values ", valueSelect]),
    html("label", {}, ["are ", kind]),
    html("br"),
    html("label", {}, ["From ", from]),
    html("label", {}, ["to ", to]),
  ]);

  /// The whole series of the table and choices: per day its log return and, if there
  /// is a date column, its date; or the problem with it.
  const series = () => {
    if (!table) return { problem: "Load the example, a CSV file, or paste your data." };
    const texts = table.columns[Number(valueSelect.value)];
    let values = texts.map(Number);
    const bad = values.findIndex((v) => !Number.isFinite(v));
    if (bad >= 0) return { problem: `Row ${bad + 1} has "${texts[bad]}", not a number.` };
    let dates = dateSelect.value === "" ? null : table.columns[Number(dateSelect.value)].map(isoDate);
    if (dates && dates.some((d) => !d)) return { problem: "The date column has a cell that isn't a date." };
    if (dates) {
      // Oldest first, as some sources list the newest first.
      const order = dates.map((_, t) => t).sort((a, b) => dates[a].localeCompare(dates[b]));
      [dates, values] = [order.map((t) => dates[t]), order.map((t) => values[t])];
    }
    let returns = values;
    if (kind.value === "prices") {
      if (values.some((v) => v <= 0)) return { problem: "Prices must be positive." };
      returns = values.slice(1).map((v, t) => Math.log(v / values[t]));
      dates = dates?.slice(1) ?? null;
    }
    return { returns, dates };
  };

  /// Set the range inputs up for `whole`, the series, covering `range` (dates or
  /// positions) or, without, the last `DAYS`.
  const setRange = (whole, range) => {
    const dated = Boolean(whole.dates);
    for (const input of [from, to]) {
      input.type = dated ? "date" : "number";
      input.min = dated ? whole.dates[0] : "1";
      input.max = dated ? whole.dates.at(-1) : String(whole.returns.length);
    }
    const n = whole.returns.length;
    const [first, last] = range ?? (dated
      ? [whole.dates[Math.max(0, n - DAYS)], whole.dates.at(-1)]
      : [String(Math.max(1, n - DAYS + 1)), String(n)]);
    [from.value, to.value] = [first, last];
  };

  /// The positions in the series the range covers, from `start` to `end`, excluded.
  const span = (whole) => {
    if (whole.dates) {
      const start = whole.dates.findIndex((d) => d >= from.value);
      const end = whole.dates.findLastIndex((d) => d <= to.value) + 1;
      return [Math.max(0, start), end];
    }
    return [Number(from.value) - 1, Number(to.value)];
  };

  const load = (text, name, range) => {
    table = parseTable(text);
    source = name;
    const options = (select, columns, none) => select.replaceChildren(
      ...(none ? [html("option", { value: "", text: "none" })] : []),
      ...columns.map((k) => html("option", { value: String(k), text: table.header[k] })));
    const all = table.header.map((_, k) => k);
    const numbers = all.filter((k) => table.columns[k].every(numeric));
    const dated = all.filter((k) => !numbers.includes(k) && table.columns[k].every(isoDate));
    options(dateSelect, dated, true);
    options(valueSelect, numbers.length ? numbers : all, false);
    dateSelect.value = dated.length ? String(dated[0]) : "";
    valueSelect.value = String((numbers.length ? numbers : all).at(-1) ?? "");
    // Prices are positive and mostly far from zero; log returns are small.
    const values = table.columns[Number(valueSelect.value)]?.map(Number) ?? [];
    kind.value = values.every((v) => v > 0) && values.some((v) => v > 2) ? "prices" : "returns";
    choices.hidden = false;
    const whole = series();
    if (!whole.problem) setRange(whole, range);
    changed();
  };

  const example = html("button", { type: "button", text: "Load the S&P 500 example" });
  example.addEventListener("click", async () => {
    const response = await fetch("examples/sp500.csv");
    load(await response.text(), "S&P 500 daily log returns, 2008 to 2019", EXAMPLE_RANGE);
  });
  for (const input of [dateSelect, valueSelect, kind]) {
    input.addEventListener("change", () => {
      const whole = series();
      if (!whole.problem) setRange(whole);
      changed();
    });
  }
  for (const input of [from, to]) input.addEventListener("change", changed);

  const element = html("div");
  const sources = fileSources(element, load, "date,close\n2024-01-02,4742.83\n2024-01-03,4704.81\n…");
  element.append(
    html("p", { class: "note", text:
      "Daily returns of a stock or an index, with a volatility that drifts from day to day " +
      "as a random walk, and Student-t noise for the days that jump. Each day gets its own " +
      "volatility, so sampling takes longer with every day modelled." }),
    html("div", { class: "row" }, [example, ...sources.picker]),
    sources.paste,
    sourceLine,
    choices,
    preview,
  );

  /// The dataset, the days in the range, or the problem with it; redraws the preview.
  const dataset = () => {
    const whole = series();
    if (whole.problem) {
      preview.replaceChildren();
      sourceLine.textContent = table ? source : "";
      return { problem: whole.problem };
    }
    const [start, end] = span(whole);
    const days = end - start;
    const dates = whole.dates?.slice(start, end) ?? null;
    const returns = Float64Array.from(whole.returns.slice(start, end));
    const at = (t) => (whole.dates ? new Date(whole.dates[t]) : t + 1);
    sourceLine.textContent = `${source}: ${whole.returns.length} days, of which ` +
      (days > 0 ? `${days} from ${dates?.[0] ?? start + 1} to ${dates?.at(-1) ?? end} are modelled.`
                : "none are in the range.");
    preview.replaceChildren(Plot.plot({
      ...BASE, height: 160,
      x: { type: whole.dates ? "utc" : "linear", label: whole.dates ? "date" : "day" },
      y: { label: "log return", grid: true },
      marks: [
        ...(days > 0 ? [Plot.rectX([0], { x1: at(start), x2: at(end - 1), fill: css("--series-1"),
                                          fillOpacity: 0.12 })] : []),
        Plot.lineY(whole.returns, { x: (_, t) => at(t), stroke: css("--text-secondary"),
                                    strokeWidth: 0.75 }),
      ],
    }));
    if (days < 10) return { problem: "Model at least 10 days." };
    return {
      data: { returns },
      coords: dates ? { time: dates } : {},
      view: {
        bands: {
          volatility: {
            transform: Math.exp,
            label: "scale of the returns, exp(volatility)",
            overlay: { label: "size of the day's return",
                       points: Array.from(returns, (r, k) => ({ k, y: Math.abs(r) })) },
          },
        },
        scatter: { x: "step_size", y: "nu", logY: true },
      },
    };
  };
  return { element, dataset, loadExample: () => example.click() };
}

// The models, the picker and the sampler's settings.

const panels = $("panels");
const MODELS = {
  eight_schools: { title: "Eight schools", settings: { chains: 4, tune: 1000, draws: 1000 },
                   panel: schoolsPanel(refresh) },
  stochastic_volatility: { title: "Stochastic volatility",
                           settings: { chains: 4, tune: 500, draws: 500 },
                           panel: volatilityPanel(refresh) },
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
  if (name === "stochastic_volatility" && !MODELS[name].loaded) {
    MODELS[name].loaded = true;
    MODELS[name].panel.loadExample();
  }
  refresh();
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
/// its latest draw. Chains still tuning have pale bars. `update` takes a report of
/// `sample` (src/lib.rs); `finish` the seconds it took, or null if it failed.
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
  progressCard.replaceChildren(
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
  );
  progressCard.hidden = false;
  const number = (value, digits) => (value === null ? "–" : value.toFixed(digits));
  return {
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
      // The chains run one after the other, so the time left is that of the draws left
      // at the pace so far.
      const left = finished ? (elapsed * (total - finished)) / finished : null;
      time.textContent = `${duration(elapsed)}` +
        (left === null ? "" : `, about ${duration(left)} left`);
    },
    finish(seconds) {
      if (seconds === null) {
        phase.textContent = "Failed";
        return;
      }
      totalFill.style.width = "100%";
      for (const row of rows) {
        row.fill.style.width = "100%";
        row.fill.classList.remove("tuning");
      }
      phase.textContent = "Done";
      time.textContent = duration(seconds);
    },
  };
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const dataset = MODELS[current].panel.dataset();
  if (dataset.problem) return;
  const settings = Object.fromEntries(
    ["seed", "chains", "tune", "draws"].map((key) => [key, Number(form.elements[key].value)]));
  settings.mass_matrix = form.elements.mass_matrix.value;
  run = { model: current, view: dataset.view, chains: settings.chains };
  running = true;
  refresh();
  summary.hidden = true;
  plots.replaceChildren();
  status.className = "";
  status.textContent = "";
  run.progress = progressView(settings.chains);
  worker.postMessage({ model: current, data: dataset.data, coords: dataset.coords, ...settings });
});

worker.onmessage = ({ data }) => {
  if (data.progress) {
    run.progress.update(data.progress);
    return;
  }
  running = false;
  refresh();
  run.progress.finish(data.error ? null : data.ms / 1000);
  if (data.error) {
    status.className = "error";
    status.textContent = data.error;
    return;
  }
  const result = draws(readArrow(data.posterior), readArrow(data.sampleStats), run.chains);
  const divergences = result.stats.values("diverging").reduce((a, b) => a + b, 0);
  status.textContent = `${MODELS[run.model].title}: ${result.n} draws in ` +
    `${(data.ms / 1000).toFixed(2)} s, ${divergences} divergent after tuning.`;
  summary.tBodies[0].replaceChildren(...summaryRows(result));
  summary.hidden = false;
  plots.replaceChildren(...showPlots(result, run.view));
};

// `index.html?model=stochastic_volatility` picks a model, `?autostart` samples right
// away, e.g. for a headless browser.
const query = new URLSearchParams(location.search);
choose(MODELS[query.get("model")] ? query.get("model") : "eight_schools");
if (query.has("autostart")) {
  // The example of a model loads asynchronously.
  const start = () => (sampleButton.disabled ? setTimeout(start, 100) : form.requestSubmit());
  start();
}
