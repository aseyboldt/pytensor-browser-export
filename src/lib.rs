//! PyMC models, exported by PyTensor's LLVM backend (`export_model.py`) and sampled by
//! nuts-rs, in the browser: eight schools and a stochastic volatility model.
//!
//! Each model is three packages linked into this crate and their metadata (`MODELS`);
//! sampling them is the business of `nuts`, which knows nothing of the models.
//! JavaScript calls `sample` from a web worker (`web/worker.js`), which hands back the
//! draws as Arrow IPC streams.

pub mod nuts;

use anyhow::{Context, Result};
use nuts::{Coords, Data, ExportedModel, Packages};
use pytensor_llvm_runtime::package::Entry;
use nuts_rs::{ChainProgress, DiagNutsSettings, LowRankNutsSettings, NutsSettings, ProgressCallback};
use pytensor_llvm_runtime::package::Package;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::fmt::Debug;
use std::time::Duration;
use wasm_bindgen::prelude::*;

unsafe extern "C" {
    fn ptl_package_eight_schools_shapes(error: *mut c_char, error_len: usize) -> *const c_void;
    fn ptl_package_eight_schools_logp(error: *mut c_char, error_len: usize) -> *const c_void;
    fn ptl_package_eight_schools_expand(error: *mut c_char, error_len: usize) -> *const c_void;
    fn ptl_package_stochastic_volatility_shapes(e: *mut c_char, len: usize) -> *const c_void;
    fn ptl_package_stochastic_volatility_logp(e: *mut c_char, len: usize) -> *const c_void;
    fn ptl_package_stochastic_volatility_expand(e: *mut c_char, len: usize) -> *const c_void;
}

/// A model linked into this crate (build.rs): the name it was exported under, its
/// metadata (`<name>.json`, `nuts::Metadata`) and the entries of its packages.
pub struct LinkedModel {
    pub name: &'static str,
    pub metadata: &'static str,
    /// shapes, logp and expand
    entries: [Entry; 3],
}

/// The models linked into this crate.
pub const MODELS: [LinkedModel; 2] = [
    LinkedModel {
        name: "eight_schools",
        metadata: include_str!(env!("EIGHT_SCHOOLS_METADATA")),
        entries: [
            ptl_package_eight_schools_shapes,
            ptl_package_eight_schools_logp,
            ptl_package_eight_schools_expand,
        ],
    },
    LinkedModel {
        name: "stochastic_volatility",
        metadata: include_str!(env!("STOCHASTIC_VOLATILITY_METADATA")),
        entries: [
            ptl_package_stochastic_volatility_shapes,
            ptl_package_stochastic_volatility_logp,
            ptl_package_stochastic_volatility_expand,
        ],
    },
];

impl LinkedModel {
    /// The linked model of `name`, e.g. `eight_schools`.
    pub fn find(name: &str) -> Result<&'static LinkedModel> {
        MODELS
            .iter()
            .find(|m| m.name == name)
            .with_context(|| format!("no model {name} is linked"))
    }

    /// The model's packages, set up.
    pub fn packages(&self) -> Result<Packages> {
        let [shapes, logp, expand] = self.entries.map(|entry| {
            // SAFETY: the entries of packages linked into this crate (build.rs).
            unsafe { Package::new(entry) }
                .map_err(anyhow::Error::msg)
                .with_context(|| format!("setting up {}", self.name))
        });
        Ok(Packages { shapes: shapes?, logp: logp?, expand: expand? })
    }
}

/// nuts-rs's settings `base`, e.g. `DiagNutsSettings::default()`, for `chains` chains
/// of `tune` tuning and `draws` stored draws each, storing the transformed position and
/// gradient of each draw, for the Fisher divergence per parameter.
pub fn settings<A: Debug + Copy + Default + Serialize>(
    base: NutsSettings<A>,
    seed: u64,
    chains: u64,
    tune: u64,
    draws: u64,
) -> NutsSettings<A> {
    NutsSettings {
        num_tune: tune,
        num_draws: draws,
        num_chains: chains as usize,
        seed,
        store_transformed: true,
        ..base
    }
}

/// How the sampler adapts its mass matrix while tuning: to the posterior's variances,
/// or, in addition, to the directions where the draws and gradients say it is most
/// stretched or squeezed, for posteriors with correlations.
#[derive(Deserialize, Default, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum MassMatrix {
    #[default]
    Diag,
    LowRank,
}

/// The metadata of the linked model `model`, as JSON, e.g. for the order of its data.
#[wasm_bindgen]
pub fn metadata(model: &str) -> Result<String, JsError> {
    Ok(LinkedModel::find(model).map_err(js_error)?.metadata.into())
}

/// The rest of what `sample` takes: the shape of each data, the coords of the data's
/// dims, and the sampler's settings.
#[derive(Deserialize)]
struct Config {
    shapes: Vec<Vec<i64>>,
    #[serde(default)]
    coords: HashMap<String, Coords>,
    seed: u64,
    chains: u64,
    tune: u64,
    draws: u64,
    #[serde(default)]
    mass_matrix: MassMatrix,
}

/// The draws of all chains as Arrow IPC streams: the stored values and the sampler's
/// stats.
#[wasm_bindgen(getter_with_clone)]
pub struct Trace {
    pub posterior: Vec<u8>,
    pub sample_stats: Vec<u8>,
}

thread_local! {
    /// The JavaScript function `sample` reports progress to, while it runs: nuts-rs
    /// wants a callback it can send to another thread, which a JavaScript function isn't.
    static PROGRESS: RefCell<Option<js_sys::Function>> = const { RefCell::new(None) };
}

/// What `sample` reports of a chain's progress, as JSON, for a view like nutpie's.
#[derive(Serialize)]
struct ChainReport {
    finished: usize,
    /// All draws of the chain, tuning included.
    total: usize,
    divergences: usize,
    tuning: bool,
    /// Null before the chain starts.
    step_size: f64,
    /// Of the latest draw.
    gradients: usize,
    /// Of the latest draw, see `nuts_rs::Point::fisher_distance`; null before the chain
    /// starts.
    log_fisher: f64,
}

/// The progress `sample` reports: the seconds since it started, and the chains.
#[derive(Serialize)]
struct Report {
    elapsed: f64,
    chains: Vec<ChainReport>,
}

fn js_error(err: anyhow::Error) -> JsError {
    JsError::new(&format!("{err:#}"))
}

/// Sample the linked model `model` of a dataset to the end, in one call, from a web
/// worker:
///
/// ```js
/// const { data } = JSON.parse(metadata("eight_schools"));  // [{name: "y", ...}, ...]
/// const trace = sample(
///   "eight_schools",
///   [y, sigma],  // Float64Arrays, in the metadata's order
///   JSON.stringify({ shapes: [[8], [8]], coords: { school: ["A", ...] },
///                    seed: 42, chains: 4, tune: 1000, draws: 1000,
///                    mass_matrix: "diag" }),  // or "low_rank"
///   (report) => postMessage({ progress: JSON.parse(report) }),
/// );
/// ```
///
/// `progress` gets, every 100 ms, the progress as JSON: `{elapsed, chains: [{finished,
/// total, divergences, tuning, step_size, gradients, log_fisher}, ...]}`, where
/// `elapsed` is in seconds, and `gradients` and `log_fisher` are of the latest draw.
#[wasm_bindgen]
pub fn sample(
    model: &str,
    data: Vec<js_sys::Float64Array>,
    config: &str,
    progress: js_sys::Function,
) -> Result<Trace, JsError> {
    let config: Config = serde_json::from_str(config)
        .context("the config")
        .map_err(js_error)?;
    let data = (data.iter().zip(config.shapes))
        .map(|(values, shape)| Data { values: values.to_vec(), shape })
        .collect();
    let linked = LinkedModel::find(model).map_err(js_error)?;
    let packages = linked.packages().map_err(js_error)?;
    let model =
        ExportedModel::new(packages, linked.metadata, data, config.coords).map_err(js_error)?;
    let report = |elapsed: Duration, chains: Box<[ChainProgress]>| {
        let chains = (chains.iter())
            .map(|c| ChainReport {
                finished: c.finished_draws,
                total: c.total_draws,
                divergences: c.divergences,
                tuning: c.tuning,
                step_size: c.step_size,
                gradients: c.latest_num_gradients,
                log_fisher: c.fisher_distance.ln(),
            })
            .collect();
        // serde_json writes the NaNs of chains that haven't started as null.
        let report = Report { elapsed: elapsed.as_secs_f64(), chains };
        let Ok(json) = serde_json::to_string(&report) else { return };
        PROGRESS.with_borrow(|f| {
            // A failing progress report doesn't stop sampling.
            let _ = f.as_ref().map(|f| f.call1(&JsValue::NULL, &JsValue::from_str(&json)));
        });
    };
    let callback = ProgressCallback {
        callback: Box::new(report),
        rate: Duration::from_millis(100),
    };
    PROGRESS.set(Some(progress));
    let (seed, chains, tune, draws) = (config.seed, config.chains, config.tune, config.draws);
    let traces = match config.mass_matrix {
        MassMatrix::Diag => {
            let settings = settings(DiagNutsSettings::default(), seed, chains, tune, draws);
            nuts::sample(model.clone(), settings, Some(callback))
        }
        MassMatrix::LowRank => {
            let settings = settings(LowRankNutsSettings::default(), seed, chains, tune, draws);
            nuts::sample(model.clone(), settings, Some(callback))
        }
    };
    PROGRESS.set(None);
    let traces = traces.map_err(js_error)?;
    Ok(Trace {
        posterior: model.ipc(traces.iter().map(|t| &t.posterior)).map_err(js_error)?,
        sample_stats: model.ipc(traces.iter().map(|t| &t.sample_stats)).map_err(js_error)?,
    })
}
