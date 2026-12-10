# PyMC in the browser

[Open the browser demo](https://aseyboldt.github.io/pytensor-browser-export/).

PyMC models compiled by PyTensor's LLVM backend to WebAssembly
(`pytensor.link.llvm.export`) and sampled by [nuts-rs](https://github.com/pymc-devs/nuts-rs)
in a web worker, their draws stored with nuts-rs's Arrow backend. No Python runs in the
browser. Two models, each with its own data input:

- **Eight schools**: an editable table of schools, any number of them.
- **Stochastic volatility**: daily returns with a volatility that follows a random walk.
  The data are the S&P 500 example (`web/examples/sp500.csv`, PyMC's example data), a
  CSV file opened or dropped on the page, or pasted text; prices or log returns, with
  dates if there are, and a range of days to model. Every day has its own volatility,
  so this one takes a while: about 13 s for the example's default year.

The files:

- `export_model.py` builds the models with PyMC and exports them with a general helper
  for PyMC models with `pm.Data` (`export_pymc_model`): three packages per model, the
  shapes of the unconstrained parameters, the log density with its gradient, and the
  values stored per draw, and `<model>.json`, the dims of the data and of the stored
  values. All take the data as inputs of dynamic length, so one export serves every
  dataset; the coords of the data's dims, e.g. the schools' names or the days' dates,
  come with it.
- `src/nuts.rs` samples any model `export_pymc_model` exported with nuts-rs, given its
  packages, its metadata and a dataset (`ExportedModel`), and writes the draws as Arrow
  IPC streams: the stored values' dims are in their fields' metadata, the coords of all
  dims in the schema's.
- `src/lib.rs` links the models' packages with the `pytensor-llvm-runtime` crate
  (`MODELS`) and gives JavaScript `sample`, which samples a model to the end in one
  call, reporting progress to a callback.
- `web/` is the page: `app.js`, the models' inputs and the worker's results;
  `plots.js`, which reads the draws with [Flechette](https://github.com/uwdata/flechette)
  and plots them with [Observable Plot](https://observablehq.com/plot/), both from a
  CDN; and `worker.js`, which calls `sample`. The posterior is laid out by the dims and
  coords in the streams, a forest plot for a value over a few coords, a band over many;
  the sampler's stats give the Fisher divergence per draw and per parameter,
  divergences, tree depth, energy and step size.

## In the browser

Needs [wasm-pack](https://github.com/drager/wasm-pack) (`cargo install wasm-pack`), which
fetches the `wasm-bindgen` matching `Cargo.lock` and the Rust target itself:

```sh
python export_model.py model --wasm32
wasm-pack build --release --target web --out-dir web/pkg
python -m http.server -d web
```

Then open <http://localhost:8000>. `index.html?model=stochastic_volatility` picks a model,
`?autostart` samples right away.

## Natively

The same crate links packages exported for this machine; the tests sample the models
and check the posterior:

```sh
python export_model.py model-native
DEMO_MODELS=model-native cargo test --release
```
