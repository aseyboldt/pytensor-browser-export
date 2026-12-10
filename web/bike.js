// The bike sharing model's data (`bike_sharing` in export_model.py): the hourly rentals
// of `examples/bike_sharing.csv`, over a range of days, as the arrays the model takes.
// No DOM, so that the benchmarks (bench/) prepare the same data in Node.

/// The sources of the effects' variance, in the order of the model's `source` dim; the
/// residual and the slopes of humidity and wind have priors of their own.
export const SOURCES = [
  "month", "weekday", "day", "hour", "hour_workingday", "weather", "temperature",
];

/// Per source, its parametrization at first: 1 centered, 0 non-centered (`<source>_raw`
/// has the standard deviation `sd ** p`). Centered throughout: each level has many
/// hours of data. On two weeks (2012-05-25 to 2012-06-07), it has a few divergences (5 to 26 of 2000
/// draws), some at small weekday shares, where each weekday has two days of data.
/// Non-centered weekdays had 6 to 8, at 24 gradients a draw instead of 19.5; other
/// sources non-centered had as many divergences or more, with more gradients a draw.
export const PARAMETRIZATION = Object.fromEntries(SOURCES.map((s) => [s, 1]));

/// Interior knots of the temperature spline, at quantiles of the range's temperatures,
/// and the points of the temperature curve the model stores.
const INTERIOR_KNOTS = 3;
const GRID = 40;

/// The rows of the CSV (`date,hour,weekday,workingday,weather,temperature,humidity,wind,
/// rentals`) as columns.
export function parseBikes(text) {
  const lines = text.trim().split(/\r?\n/);
  const header = lines[0].split(",");
  const columns = Object.fromEntries(header.map((name) => [name, []]));
  for (const line of lines.slice(1)) {
    line.split(",").forEach((value, k) => columns[header[k]].push(value));
  }
  const numbers = (name) => Float64Array.from(columns[name], Number);
  return {
    date: columns.date,
    hour: numbers("hour"), weekday: numbers("weekday"), workingday: numbers("workingday"),
    weather: numbers("weather"), temperature: numbers("temperature"),
    humidity: numbers("humidity"), wind: numbers("wind"), rentals: numbers("rentals"),
  };
}

/// The cubic B-spline basis on `knots` (with the boundary knots repeated), at `x`.
function bsplineRow(x, knots, size) {
  const degree = 3;
  // Clamp to the boundary, so that the last basis function is 1 there.
  const t = Math.min(Math.max(x, knots[0]), knots[knots.length - 1] - 1e-9);
  let b = knots.slice(0, -1).map((k, i) => (t >= k && t < knots[i + 1] ? 1 : 0));
  for (let d = 1; d <= degree; d++) {
    const next = [];
    for (let i = 0; i < b.length - 1; i++) {
      const left = knots[i + d] > knots[i] ? ((t - knots[i]) / (knots[i + d] - knots[i])) * b[i] : 0;
      const right = knots[i + d + 1] > knots[i + 1]
        ? ((knots[i + d + 1] - t) / (knots[i + d + 1] - knots[i + 1])) * b[i + 1] : 0;
      next.push(left + right);
    }
    b = next;
  }
  return b.slice(0, size);
}

const quantileOf = (sorted, q) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];

/// The dataset of the days from `first` to `last` (ISO dates, both included), with the
/// parametrization `parametrization` (by source, default `PARAMETRIZATION`): the data
/// by name, their shapes, the coords of their dims, and what the panel shows of it; or
/// `{problem}`.
export function bikeDataset(table, first, last, parametrization = PARAMETRIZATION) {
  const rows = [];
  for (let i = 0; i < table.date.length; i++) {
    if (table.date[i] >= first && table.date[i] <= last) rows.push(i);
  }
  const days = [...new Set(rows.map((i) => table.date[i]))];
  if (days.length < 7) return { problem: "Model at least a week." };
  const months = [...new Set(days.map((d) => d.slice(0, 7)))];
  const dayOf = new Map(days.map((d, k) => [d, k]));
  const monthOf = new Map(months.map((m, k) => [m, k]));
  const n = rows.length;
  const column = (name, f = (v) => v) => Float64Array.from(rows, (i) => f(table[name][i]));

  // Per day: its month, weekday and whether it is a working day, from its first hour.
  const firstRow = new Map();
  for (const i of rows) if (!firstRow.has(table.date[i])) firstRow.set(table.date[i], i);
  const perDay = (f) => Float64Array.from(days, (d) => f(firstRow.get(d)));

  // Humidity and wind standardized over the range.
  const standardized = (name) => {
    const x = column(name);
    const mean = x.reduce((a, b) => a + b, 0) / n;
    const sd = Math.sqrt(x.reduce((a, b) => a + (b - mean) ** 2, 0) / n) || 1;
    return x.map((v) => (v - mean) / sd);
  };

  // The temperature spline: knots at quantiles of the range's temperatures, the basis
  // scaled so that its rows' sum of squares is 1 on average, so that the coefficients'
  // variance is about the curve's.
  const temperature = column("temperature");
  const sorted = temperature.slice().sort();
  const [lo, hi] = [sorted[0], sorted[n - 1]];
  const inner = Array.from({ length: INTERIOR_KNOTS }, (_, k) =>
    quantileOf(sorted, (k + 1) / (INTERIOR_KNOTS + 1)));
  const knots = [lo, lo, lo, lo, ...inner, hi, hi, hi, hi];
  const size = INTERIOR_KNOTS + 4;
  const basisRows = Array.from(temperature, (x) => bsplineRow(x, knots, size));
  const scale = Math.sqrt(basisRows.reduce((a, r) => a + r.reduce((s, b) => s + b * b, 0), 0) / n);
  const temperatureBasis = Float64Array.from(basisRows.flat(), (b) => b / scale);
  const grid = Array.from({ length: GRID }, (_, k) => lo + ((hi - lo) * k) / (GRID - 1));
  const gridBasis = Float64Array.from(grid.flatMap((x) => bsplineRow(x, knots, size)), (b) => b / scale);
  // A basis function labelled by where it peaks.
  const knotLabels = Array.from({ length: size }, (_, k) => {
    let best = 0;
    grid.forEach((x, g) => { if (gridBasis[g * size + k] > gridBasis[best * size + k]) best = g; });
    return `${grid[best].toFixed(1)} °C`;
  });

  return {
    data: {
      rentals: column("rentals"),
      day_index: column("date", (d) => dayOf.get(d)),
      hour_index: column("hour"),
      weather_index: column("weather", (w) => w - 1),
      humidity: standardized("humidity"),
      wind: standardized("wind"),
      temperature_basis: temperatureBasis,
      day_month: perDay((i) => monthOf.get(table.date[i].slice(0, 7))),
      day_weekday: perDay((i) => table.weekday[i]),
      day_workingday: perDay((i) => table.workingday[i]),
      temperature_grid_basis: gridBasis,
      parametrization: Float64Array.from(SOURCES, (s) => parametrization[s] ?? 1),
      month_number: Float64Array.from(months, (m) => Number(m.slice(5, 7))),
    },
    shapes: { temperature_basis: [n, size], temperature_grid_basis: [GRID, size] },
    coords: {
      day: days,
      month: months,
      source: SOURCES,
      temperature_knot: knotLabels,
      temperature_grid: grid.map((x) => `${x.toFixed(1)} °C`),
    },
    info: { hours: n, days: days.length, months: months.length },
  };
}
