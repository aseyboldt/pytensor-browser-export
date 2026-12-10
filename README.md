# PyMC in the browser

PyMC models compiled by PyTensor's LLVM backend to WebAssembly
(`pytensor.link.llvm.export`) and sampled by [nuts-rs](https://github.com/pymc-devs/nuts-rs)
in web workers, a chain each, their draws stored with nuts-rs's Arrow backend. No Python runs in the
browser. Two models, each with its own data input:

- **Eight schools**: an editable table of schools, any number of them.
- **Bike sharing**: hourly rentals of Capital Bikeshare, 2011 and 2012
  (`web/examples/bike_sharing.csv`; Fanaee-T and Gama, 2013,
  [UCI Machine Learning Repository](https://doi.org/10.24432/C5W894), CC BY 4.0), over a
  range of days to model. A negative binomial regression whose log rate adds up effects
  of the month, weekday, day, hour (for working days and the rest), weather (relative to
  clear), temperature (a spline), humidity and wind. The variance of the effects but
  the slopes is split between their sources (`variance_share`, a Dirichlet, times
  `total_sigma`); the slopes of the standardized humidity and wind have a normal prior
  of fixed scale, and the overdispersion of the counts one of its own
  (`residual_sigma`). The other categories' effects are zero-sum normal, and each
  source can be parametrized between centered and non-centered on the page. Every hour
  adds to the time a draw takes: with four chains in parallel, about 2 minutes for the
  default, all of 2011 and 2012, and 2.5 s for two weeks.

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
  (`MODELS`) and gives JavaScript `Run`, a chain of a model that draws in slices, so
  that the worker running it can report progress and be stopped in between.
- `web/` is the page: `app.js`, the models' inputs, the workers, a chain each, as many
  at once as there are cores, and their results, joined; `bike.js`,
  the bike sharing data of a range of days as the model takes them;
  `plots.js`, which reads the draws with [Flechette](https://github.com/uwdata/flechette)
  and plots them with [Observable Plot](https://observablehq.com/plot/), both from a
  CDN; and `worker.js`, which samples a chain with `Run`. The posterior is laid out by the dims and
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

Then open <http://localhost:8000>. `index.html?model=bike_sharing` picks a model,
`?autostart` samples right away.

## Natively

The same crate links packages exported for this machine; the tests sample the models
and check the posterior:

```sh
python export_model.py model-native
DEMO_MODELS=model-native cargo test --release
```

## Benchmarks

`bench/grad.mjs` times one evaluation of the bike sharing model's log density and
gradient in the wasm module against [TyMC](https://github.com/pymc-labs/tymc)'s port of
the model (`bench/shared.mjs`, with TyMC built in `../tymc`), and writes the data for
`examples/logp_loop.rs`, which times the same natively or samples the model:

```sh
node bench/grad.mjs [first-day] [last-day]
DEMO_MODELS=model-native cargo run --release --example logp_loop [sample [seed [low_rank]]]
```
