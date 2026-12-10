//! PyMC models, exported by PyTensor's LLVM backend (`export_model.py`) and sampled by
//! nuts-rs, in the browser: eight schools and a regression of hourly bike rentals.
//!
//! Each model is three packages linked into this crate and their metadata (`MODELS`);
//! sampling them is the business of `nuts`, which knows nothing of the models.
//! JavaScript samples each chain in a web worker of its own (`web/worker.js`), with a
//! `Run`, which draws in slices and hands back the draws as Arrow IPC streams.

pub mod nuts;

use anyhow::{Context, Result};
use nuts::{Coords, Data, ExportedModel, Packages};
use pytensor_llvm_runtime::package::Entry;
use nuts_rs::{
    ArrowTrace, ChainProgress, DiagNutsSettings, LowRankNutsSettings, NutsSettings, Sampler,
    SamplerWaitResult,
};
use std::sync::Arc;
use pytensor_llvm_runtime::package::Package;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::fmt::Debug;
use std::time::Duration;
use wasm_bindgen::prelude::*;

unsafe extern "C" {
    fn ptl_package_eight_schools_shapes(error: *mut c_char, error_len: usize) -> *const c_void;
    fn ptl_package_eight_schools_logp(error: *mut c_char, error_len: usize) -> *const c_void;
    fn ptl_package_eight_schools_expand(error: *mut c_char, error_len: usize) -> *const c_void;
    fn ptl_package_bike_sharing_shapes(e: *mut c_char, len: usize) -> *const c_void;
    fn ptl_package_bike_sharing_logp(e: *mut c_char, len: usize) -> *const c_void;
    fn ptl_package_bike_sharing_expand(e: *mut c_char, len: usize) -> *const c_void;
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
        name: "bike_sharing",
        metadata: include_str!(env!("BIKE_SHARING_METADATA")),
        entries: [
            ptl_package_bike_sharing_shapes,
            ptl_package_bike_sharing_logp,
            ptl_package_bike_sharing_expand,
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

/// The rest of what `Run::new` takes: the shape of each data, the coords of the data's
/// dims, and the sampler's settings for the one chain `chain` of a sampling seeded
/// `seed`.
#[derive(Deserialize)]
struct Config {
    shapes: Vec<Vec<i64>>,
    #[serde(default)]
    coords: HashMap<String, Coords>,
    seed: u64,
    chain: u64,
    tune: u64,
    draws: u64,
    #[serde(default)]
    mass_matrix: MassMatrix,
}

/// The draws of a chain as Arrow IPC streams: the stored values and the sampler's stats.
#[wasm_bindgen(getter_with_clone)]
pub struct Trace {
    pub posterior: Vec<u8>,
    pub sample_stats: Vec<u8>,
}

/// What `Run::progress` reports of the chain, as JSON, for a view like nutpie's.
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

impl From<&ChainProgress> for ChainReport {
    fn from(c: &ChainProgress) -> Self {
        ChainReport {
            finished: c.finished_draws,
            total: c.total_draws,
            divergences: c.divergences,
            tuning: c.tuning,
            step_size: c.step_size,
            gradients: c.latest_num_gradients,
            log_fisher: c.fisher_distance.ln(),
        }
    }
}

fn js_error(err: anyhow::Error) -> JsError {
    JsError::new(&format!("{err:#}"))
}

/// A chain of the linked model `model` of a dataset, sampled in slices, from a web
/// worker, which can answer messages in between, e.g. to stop. A sampling of several
/// chains runs one `Run` per chain, each in a worker of its own:
///
/// ```js
/// const { data } = JSON.parse(metadata("eight_schools"));  // [{name: "y", ...}, ...]
/// const run = new Run(
///   "eight_schools",
///   [y, sigma],  // Float64Arrays, in the metadata's order
///   JSON.stringify({ shapes: [[8], [8]], coords: { school: ["A", ...] },
///                    seed: 42, chain: 0, tune: 1000, draws: 1000,
///                    mass_matrix: "diag" }),  // or "low_rank"
/// );
/// while (!stopped && !run.advance(100)) postMessage(JSON.parse(run.progress()));
/// const trace = run.finish();  // the draws so far, if stopped
/// ```
#[wasm_bindgen]
pub struct Run {
    model: Arc<ExportedModel>,
    /// Until the chain is done, or fails.
    sampler: Option<Sampler<Vec<ArrowTrace>>>,
    /// Once the chain is done.
    traces: Option<Vec<ArrowTrace>>,
    /// Of the latest slice.
    progress: Option<ChainReport>,
}

#[wasm_bindgen]
impl Run {
    #[wasm_bindgen(constructor)]
    pub fn new(model: &str, data: Vec<js_sys::Float64Array>, config: &str) -> Result<Run, JsError> {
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
        let seed = nuts::chain_seed(config.seed, config.chain);
        let (tune, draws) = (config.tune, config.draws);
        let sampler = match config.mass_matrix {
            MassMatrix::Diag => {
                let settings = settings(DiagNutsSettings::default(), seed, 1, tune, draws);
                nuts::start(model.clone(), settings, None)
            }
            MassMatrix::LowRank => {
                let settings = settings(LowRankNutsSettings::default(), seed, 1, tune, draws);
                nuts::start(model.clone(), settings, None)
            }
        };
        Ok(Run { model, sampler: Some(sampler.map_err(js_error)?), traces: None, progress: None })
    }

    /// Draw for about `ms` milliseconds (at least a draw); whether the chain is done.
    pub fn advance(&mut self, ms: f64) -> Result<bool, JsError> {
        let Some(sampler) = self.sampler.take() else {
            return Ok(self.traces.is_some());
        };
        match sampler.wait_timeout(Duration::from_secs_f64(ms.max(0.0) / 1000.0)) {
            SamplerWaitResult::Timeout(mut sampler) => {
                if let Ok(chains) = sampler.progress() {
                    self.progress = chains.first().map(ChainReport::from);
                }
                self.sampler = Some(sampler);
                Ok(false)
            }
            SamplerWaitResult::Trace(traces) => {
                if let Some(progress) = &mut self.progress {
                    progress.finished = progress.total;
                    progress.tuning = false;
                }
                self.traces = Some(traces);
                Ok(true)
            }
            SamplerWaitResult::Err(err, _) => Err(js_error(err)),
        }
    }

    /// The chain's progress after the latest slice, as JSON: `{finished, total,
    /// divergences, tuning, step_size, gradients, log_fisher}`, where `gradients` and
    /// `log_fisher` are of the latest draw; null before the first slice.
    pub fn progress(&self) -> String {
        serde_json::to_string(&self.progress).unwrap_or_else(|_| "null".into())
    }

    /// The chain's draws after tuning: all of them, once it is done, or, before, the
    /// ones so far, stopping it.
    pub fn finish(&mut self) -> Result<Trace, JsError> {
        let traces = match (self.traces.take(), self.sampler.take()) {
            (Some(traces), _) => traces,
            (None, Some(sampler)) => match sampler.abort().map_err(js_error)? {
                (Some(err), _) => return Err(js_error(err)),
                (None, traces) => traces,
            },
            (None, None) => return Err(JsError::new("the chain failed")),
        };
        Ok(Trace {
            posterior: self.model.ipc(traces.iter().map(|t| &t.posterior)).map_err(js_error)?,
            sample_stats: self.model.ipc(traces.iter().map(|t| &t.sample_stats)).map_err(js_error)?,
        })
    }
}

/// For benchmarks: the log density of the linked model `model` and its gradient at
/// `position`, `calls` times, as the sampler calls it; returns the log density.
#[wasm_bindgen]
pub fn logp_loop(
    model: &str,
    data: Vec<js_sys::Float64Array>,
    shapes: &str,
    position: &[f64],
    calls: u32,
) -> Result<f64, JsError> {
    let shapes: Vec<Vec<i64>> = serde_json::from_str(shapes).context("the shapes").map_err(js_error)?;
    let data = (data.iter().zip(shapes))
        .map(|(values, shape)| Data { values: values.to_vec(), shape })
        .collect();
    logp_loop_of(model, data, position, calls).map_err(js_error)
}

/// `logp_loop` of Rust's data.
pub fn logp_loop_of(model: &str, data: Vec<Data>, position: &[f64], calls: u32) -> Result<f64> {
    let linked = LinkedModel::find(model)?;
    let model = ExportedModel::new(linked.packages()?, linked.metadata, data, HashMap::new())?;
    nuts::logp_loop(model, position, calls)
}
