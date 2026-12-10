//! Sampling a model exported by `export_pymc_model` (`export_model.py`) with nuts-rs,
//! whatever the model: all it needs are the model's three packages, its metadata and a
//! dataset.
//!
//! ```ignore
//! let model = ExportedModel::new(packages, METADATA, data, coords)?;
//! let traces = sample(model.clone(), settings, None)?;  // or `start`, to draw in slices
//! let posterior = model.ipc(traces.iter().map(|t| &t.posterior))?;
//! ```
//!
//! The draws are stored with nuts-rs's Arrow backend: per chain a batch of the stored
//! values (`posterior`), a column each, and one of the sampler's stats (`sample_stats`).
//! The field of a value with dims names them in its metadata (`dims`, `shape`); the
//! coords of the dims, which the backend doesn't store, `ExportedModel::ipc` adds to the
//! schema's metadata.
//!
//! - `shapes(*data)`: the shape of each parameter's piece of the unconstrained vector,
//!   one int64 vector per parameter, in the order of the metadata's `parameters`;
//! - `logp(x, *data)`: their log density and its gradient, which the sampler calls;
//! - `expand(x, *data)`: the values stored for each draw, one output per value.

use anyhow::{Context, Result, bail};
use arrow::array::RecordBatch;
use arrow::ipc::writer::StreamWriter;
use nuts_rs::{
    ArrowConfig, ArrowTrace, CpuLogpFunc, CpuMath, CpuMathError, InitPositionError, LogpError,
    Model, ProgressCallback, Sampler, SamplerWaitResult, Settings,
};
use nuts_storable::{HasDims, ItemType, Storable, Value};
use pytensor_llvm_runtime::dtype::DType;
use pytensor_llvm_runtime::package::{Array, ArrayMut, CallError, OwnedArray, Package, Session};
use rand::{Rng, RngExt};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::collections::hash_map::Entry as MapEntry;
use std::sync::Arc;
use std::time::Duration;

/// The metadata of an exported model (`<name>.json`): its data and stored values, in
/// the order of the packages' inputs and of expand's outputs, the parameters making up
/// the unconstrained vector, in order, with the dims of their random variables, and the
/// coords of the dims that don't change with the data.
#[derive(Debug, Deserialize)]
pub struct Metadata {
    pub data: Vec<Variable>,
    pub values: Vec<Variable>,
    pub parameters: Vec<Variable>,
    pub coords: HashMap<String, Coords>,
}

/// A data, a stored value or a parameter: its name and the dims of its axes, e.g.
/// `theta`, over `school`.
#[derive(Debug, Deserialize)]
pub struct Variable {
    pub name: String,
    pub dims: Vec<String>,
}

/// The coords of a dim, its labels.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Coords {
    Ints(Vec<i64>),
    Floats(Vec<f64>),
    Strings(Vec<String>),
}

impl Coords {
    fn len(&self) -> usize {
        match self {
            Coords::Ints(c) => c.len(),
            Coords::Floats(c) => c.len(),
            Coords::Strings(c) => c.len(),
        }
    }

    fn label(&self, k: usize) -> String {
        match self {
            Coords::Ints(c) => c[k].to_string(),
            Coords::Floats(c) => c[k].to_string(),
            Coords::Strings(c) => c[k].clone(),
        }
    }
}

impl From<&Coords> for Value {
    fn from(coords: &Coords) -> Value {
        match coords {
            Coords::Ints(c) => Value::I64(c.clone()),
            Coords::Floats(c) => Value::F64(c.clone()),
            Coords::Strings(c) => Value::Strings(c.clone()),
        }
    }
}

/// The packages of an exported model, set up.
pub struct Packages {
    pub shapes: Package,
    pub logp: Package,
    pub expand: Package,
}

/// A data of a dataset: its values in C order, as floats, and its shape. The model
/// takes it in the dtype of the packages' input, e.g. counts as int64, which the
/// values must fit exactly.
#[derive(Clone, Debug)]
pub struct Data {
    pub values: Vec<f64>,
    pub shape: Vec<i64>,
}

/// A data in the dtype the packages take it in.
enum Input {
    F64(Vec<f64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    Bool(Vec<bool>),
}

impl Input {
    fn new(name: &str, values: &[f64], dtype: DType) -> Result<Input> {
        fn exact<T: Copy>(name: &str, values: &[f64], to: fn(f64) -> T, back: fn(T) -> f64) -> Result<Vec<T>> {
            values
                .iter()
                .map(|&v| {
                    let t = to(v);
                    if back(t) != v {
                        bail!("`{name}` takes {}, not {v}", std::any::type_name::<T>());
                    }
                    Ok(t)
                })
                .collect()
        }
        Ok(match dtype {
            DType::Float64 => Input::F64(values.to_vec()),
            DType::Float32 => Input::F32(values.iter().map(|&v| v as f32).collect()),
            DType::Int64 => Input::I64(exact(name, values, |v| v as i64, |v| v as f64)?),
            DType::Int32 => Input::I32(exact(name, values, |v| v as i32, |v| v as f64)?),
            DType::Bool => Input::Bool(exact(name, values, |v| v == 1.0, |v| v as u8 as f64)?),
            other => bail!("`{name}` has dtype {}, which data can't have", other.numpy_name()),
        })
    }

    fn array<'a>(&'a self, shape: &'a [i64]) -> Array<'a> {
        match self {
            Input::F64(v) => Array::new(v, shape),
            Input::F32(v) => Array::new(v, shape),
            Input::I64(v) => Array::new(v, shape),
            Input::I32(v) => Array::new(v, shape),
            Input::Bool(v) => Array::new(v, shape),
        }
    }
}

/// How nuts-rs stores the values of a dtype: integers it has no type for as int64.
fn item_type(dtype: DType) -> ItemType {
    match dtype {
        DType::Float64 => ItemType::F64,
        DType::Float32 => ItemType::F32,
        DType::Uint64 => ItemType::U64,
        DType::Bool => ItemType::Bool,
        _ => ItemType::I64,
    }
}

/// The values of `array` as nuts-rs stores them (`item_type`).
fn stored(array: &OwnedArray) -> Value {
    fn widen<T: pytensor_llvm_runtime::package::Element + Into<i64>>(a: &OwnedArray) -> Value {
        Value::I64(a.values::<T>().expect("the array's dtype").iter().map(|&v| v.into()).collect())
    }
    match array.dtype {
        DType::Float64 => Value::F64(array.values().expect("float64").to_vec()),
        DType::Float32 => Value::F32(array.values().expect("float32").to_vec()),
        DType::Uint64 => Value::U64(array.values().expect("uint64").to_vec()),
        DType::Bool => Value::Bool(array.values().expect("bool").to_vec()),
        DType::Int64 => Value::I64(array.values().expect("int64").to_vec()),
        DType::Int32 => widen::<i32>(array),
        DType::Int16 => widen::<i16>(array),
        DType::Int8 => widen::<i8>(array),
        DType::Uint32 => widen::<u32>(array),
        DType::Uint16 => widen::<u16>(array),
        DType::Uint8 => widen::<u8>(array),
    }
}

/// A failed call of the log density, as nuts-rs sees it: a recoverable one (a point
/// outside the support) is a divergence.
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct LogpFailed(#[from] CallError);

impl LogpError for LogpFailed {
    fn is_recoverable(&self) -> bool {
        self.0.recoverable
    }
}

/// An exported model and a dataset, shared by the chains: the packages, set up once,
/// the data in the packages' dtypes, and the lengths and coords of the dims.
pub struct ExportedModel {
    logp: Package,
    expand: Package,
    metadata: Metadata,
    /// the data in the packages' dtypes, with their shapes
    inputs: Vec<(Input, Vec<i64>)>,
    /// the length of the unconstrained vector, for `Array`s
    dim: [i64; 1],
    /// the dtypes of the stored values, in the order of `metadata.values`
    dtypes: Vec<DType>,
    dim_sizes: HashMap<String, u64>,
    /// the coords of the dims: the metadata's, the dataset's, and the labels of the
    /// unconstrained parameters
    coords: HashMap<String, Coords>,
}

impl ExportedModel {
    /// The length of the unconstrained vector.
    pub fn dimension(&self) -> usize {
        self.dim[0] as usize
    }

    /// The model of `packages` and `metadata` (`<name>.json`) for `data`, a data per
    /// the metadata's, in its order, and the coords of the data's dims, which come with
    /// the dataset, e.g. the schools' names.
    pub fn new(
        packages: Packages,
        metadata: &str,
        data: Vec<Data>,
        coords: HashMap<String, Coords>,
    ) -> Result<Arc<ExportedModel>> {
        let metadata: Metadata = serde_json::from_str(metadata).context("the metadata")?;
        let Packages { shapes, logp, expand } = packages;
        if data.len() != metadata.data.len() || logp.inputs().len() != data.len() + 1 {
            bail!(
                "the model takes the data {:?}, got {} arrays",
                metadata.data.iter().map(|d| &d.name).collect::<Vec<_>>(),
                data.len()
            );
        }
        let inputs = (metadata.data.iter().zip(data).zip(&logp.inputs()[1..]))
            .map(|((variable, data), input)| {
                let name = &variable.name;
                if data.shape.len() != input.ndim() {
                    bail!("`{name}` has {} dims, not {}", input.ndim(), data.shape.len());
                }
                Ok((Input::new(name, &data.values, input.dtype)?, data.shape))
            })
            .collect::<Result<Vec<_>>>()?;
        let arrays: Vec<Array> = inputs.iter().map(|(input, shape)| input.array(shape)).collect();

        let parameter_shapes = shapes
            .session()
            .call_new(&arrays)
            .context("the shapes of the parameters")?;
        let parameter_shapes = (parameter_shapes.iter())
            .map(|shape| shape.values::<i64>().context("shapes should return int64s"))
            .collect::<Result<Vec<_>>>()?;
        if parameter_shapes.len() != metadata.parameters.len() {
            bail!(
                "shapes returns {} shapes, the metadata names {} parameters",
                parameter_shapes.len(),
                metadata.parameters.len()
            );
        }
        let dim = [parameter_shapes.iter().map(|s| s.iter().product::<i64>()).sum()];
        // The shapes and dtypes of the stored values, from the values at a point.
        let origin = vec![0.0; dim[0] as usize];
        let at_origin = expand
            .session()
            .call_new(&[[Array::new(&origin, &dim)].as_slice(), &arrays].concat())
            .context("the stored values at the origin")?;
        if at_origin.len() != metadata.values.len() {
            bail!(
                "expand has {} outputs, the metadata names {}",
                at_origin.len(),
                metadata.values.len()
            );
        }
        let shapes: Vec<&[i64]> = at_origin.iter().map(|v| v.shape.as_slice()).collect();

        let mut dim_sizes = HashMap::from([("unconstrained_parameter".to_string(), dim[0] as u64)]);
        let data_shapes = inputs.iter().map(|(_, shape)| shape.as_slice());
        let variables = (metadata.values.iter().zip(shapes.iter().copied()))
            .chain(metadata.data.iter().zip(data_shapes));
        for (variable, shape) in variables {
            for (name, &length) in variable.dims.iter().zip(shape) {
                match dim_sizes.entry(name.clone()) {
                    MapEntry::Vacant(entry) => {
                        entry.insert(length as u64);
                    }
                    MapEntry::Occupied(entry) if *entry.get() != length as u64 => bail!(
                        "the dim {name} of {} has length {length}, elsewhere {}",
                        variable.name,
                        entry.get()
                    ),
                    MapEntry::Occupied(_) => {}
                }
            }
        }

        // The metadata's coords of dims the stored values and the data have, e.g. not
        // those of an observed variable's, and the dataset's.
        let known = metadata.coords.iter().filter(|(dim, _)| dim_sizes.contains_key(*dim));
        let mut coords: HashMap<String, Coords> =
            known.map(|(d, c)| (d.clone(), c.clone())).chain(coords).collect();
        // The entries of the unconstrained vector, by parameter, in C order: `mu`,
        // `z[Choate]`, ..., labelled by the coords of the parameter's dims where its piece
        // has their lengths, else by index, as a simplex's, one shorter.
        let mut labels = vec![];
        for (parameter, shape) in metadata.parameters.iter().zip(&parameter_shapes) {
            let name = &parameter.name;
            if shape.is_empty() {
                labels.push(name.clone());
                continue;
            }
            let fits = parameter.dims.len() == shape.len()
                && (parameter.dims.iter().zip(shape.iter()))
                    .all(|(d, &l)| dim_sizes.get(d).is_none_or(|&known| known == l as u64));
            let size = shape.iter().product::<i64>() as usize;
            for flat in 0..size {
                let (mut rest, mut index) = (flat, vec![]);
                for (axis, &length) in shape.iter().enumerate().rev() {
                    let k = rest % length as usize;
                    rest /= length as usize;
                    let coords = fits.then(|| coords.get(&parameter.dims[axis])).flatten();
                    index.push(coords.map_or_else(|| k.to_string(), |c| c.label(k)));
                }
                index.reverse();
                labels.push(format!("{name}[{}]", index.join(", ")));
            }
        }
        coords.insert("unconstrained_parameter".into(), Coords::Strings(labels));
        for (name, labels) in &coords {
            match dim_sizes.get(name) {
                Some(&length) if length != labels.len() as u64 => bail!(
                    "the dim {name} has length {length} but {} coords",
                    labels.len()
                ),
                Some(_) => {}
                None => bail!("coords for {name}, which the model has no dim of"),
            }
        }

        let dtypes = at_origin.iter().map(|v| v.dtype).collect();
        Ok(Arc::new(ExportedModel {
            logp,
            expand,
            metadata,
            inputs,
            dim,
            dtypes,
            dim_sizes,
            coords,
        }))
    }

    /// The batches of all chains as one Arrow IPC stream, the coords of the model's dims
    /// in the schema's metadata, as JSON: `{"coords": "{\"school\": [\"A\", ...]}"}`.
    pub fn ipc<'a>(&self, batches: impl IntoIterator<Item = &'a RecordBatch>) -> Result<Vec<u8>> {
        let mut batches = batches.into_iter().peekable();
        let Some(first) = batches.peek() else {
            bail!("no batches");
        };
        let coords = serde_json::to_string(&self.coords)?;
        let schema = Arc::new(
            (*first.schema())
                .clone()
                .with_metadata(HashMap::from([("coords".to_string(), coords)])),
        );
        let mut bytes = vec![];
        let mut writer = StreamWriter::try_new(&mut bytes, &schema)?;
        for batch in batches {
            writer.write(&batch.clone().with_schema(schema.clone())?)?;
        }
        writer.finish()?;
        drop(writer);
        Ok(bytes)
    }
}

/// The model's functions in one chain: a session of each package, called with the
/// model's data.
pub struct Functions {
    logp: Session,
    expand: Session,
    /// the arguments of a call to the log density, empty, kept for their memory
    arguments: Vec<Array<'static>>,
    model: Arc<ExportedModel>,
}

impl Functions {
    /// The arguments of a call at `position`: it, then the data.
    fn arguments<'a>(
        arguments: Vec<Array<'static>>,
        model: &'a ExportedModel,
        position: &'a [f64],
    ) -> Vec<Array<'a>> {
        let mut arguments: Vec<Array<'a>> = arguments;
        arguments.push(Array::new(position, &model.dim));
        arguments.extend(model.inputs.iter().map(|(input, shape)| input.array(shape)));
        arguments
    }
}

impl HasDims for Functions {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        self.model.dim_sizes.clone()
    }

    fn coords(&self) -> HashMap<String, Value> {
        let coords = self.model.coords.iter();
        coords.map(|(dim, c)| (dim.clone(), c.into())).collect()
    }
}

/// The values stored for a draw, in the order of the metadata's.
pub struct Draw(Vec<Option<Value>>);

impl Storable<Functions> for Draw {
    fn names(parent: &Functions) -> Vec<&str> {
        let values = parent.model.metadata.values.iter();
        values.map(|v| v.name.as_str()).collect()
    }

    fn item_type(parent: &Functions, item: &str) -> ItemType {
        let values = &parent.model.metadata.values;
        let k = values.iter().position(|v| v.name == item).expect("a stored value");
        item_type(parent.model.dtypes[k])
    }

    fn dims<'a>(parent: &'a Functions, item: &str) -> Vec<&'a str> {
        let values = &parent.model.metadata.values;
        let variable = values.iter().find(|v| v.name == item).expect("a stored value");
        variable.dims.iter().map(String::as_str).collect()
    }

    fn get_all<'a>(&'a mut self, parent: &'a Functions) -> Vec<(&'a str, Option<Value>)> {
        let values = parent.model.metadata.values.iter().zip(&mut self.0);
        values.map(|(v, value)| (v.name.as_str(), value.take())).collect()
    }
}

impl CpuLogpFunc for Functions {
    type LogpError = LogpFailed;
    type FlowParameters = ();
    type ExpandedVector = Draw;

    fn dim(&self) -> usize {
        self.model.dim[0] as usize
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, LogpFailed> {
        let model = &self.model;
        let mut logp = [0.0];
        let arguments = Functions::arguments(std::mem::take(&mut self.arguments), model, position);
        let mut outputs = [
            ArrayMut::new(&mut logp, &[]),
            ArrayMut::new(gradient, &model.dim),
        ];
        let result = self.logp.call(&arguments, &mut outputs);
        // Empty again, keeping the memory, so that a call allocates nothing: collecting
        // into a vector of a type of the same layout reuses the allocation.
        let mut arguments = arguments;
        arguments.clear();
        self.arguments = arguments.into_iter().map(|_| unreachable!()).collect();
        result?;
        Ok(logp[0])
    }

    fn expand_vector<R: Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        array: &[f64],
    ) -> Result<Draw, CpuMathError> {
        let arguments = Functions::arguments(vec![], &self.model, array);
        let values = self
            .expand
            .call_new(&arguments)
            .map_err(|e| CpuMathError::ExpandError(e.to_string()))?;
        Ok(Draw(values.iter().map(|v| Some(stored(v))).collect()))
    }
}

impl Model for ExportedModel {
    type Math = CpuMath<Functions>;

    fn math<R: Rng + ?Sized>(self: Arc<Self>, _rng: &mut R) -> Result<Self::Math> {
        Ok(CpuMath::new(Functions {
            logp: self.logp.session(),
            expand: self.expand.session(),
            arguments: vec![],
            model: self,
        }))
    }

    /// Uniform in (-2, 2), as PyMC's default jitter around zero.
    fn init_position<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        _chain_id: u64,
        position: &mut [f64],
    ) -> Result<(), InitPositionError> {
        position.fill_with(|| rng.random_range(-2.0..2.0));
        Ok(())
    }
}

/// Start sampling `model`, storing the draws after tuning. Without nuts-rs's `parallel`
/// feature, the chains only draw while the caller waits on the sampler
/// (`Sampler::wait_timeout`), on the calling thread, so a caller can draw in slices and
/// stop in between (`Sampler::abort`, which keeps the draws so far).
pub fn start(
    model: Arc<ExportedModel>,
    settings: impl Settings,
    progress: Option<ProgressCallback>,
) -> Result<Sampler<Vec<ArrowTrace>>> {
    let config = ArrowConfig::new().store_warmup(false);
    Sampler::new(model, settings, config, 1, progress)
}

/// Sample `model` to the end, storing the draws after tuning, reporting the chains'
/// progress to `progress`, if given. Every chain runs on the calling thread.
pub fn sample(
    model: Arc<ExportedModel>,
    settings: impl Settings,
    progress: Option<ProgressCallback>,
) -> Result<Vec<ArrowTrace>> {
    match start(model, settings, progress)?.wait_timeout(Duration::MAX) {
        SamplerWaitResult::Trace(traces) => Ok(traces),
        SamplerWaitResult::Timeout(_) => bail!("the sampler stopped before the end"),
        SamplerWaitResult::Err(err, _) => Err(err),
    }
}

/// The seed of chain `chain` of a sampling seeded `seed`, when each chain is a sampler
/// of its own (one per web worker): nuts-rs numbers the chains of a sampler from 0, and
/// derives their random streams from its seed and that number, so samplers of one chain
/// each need different seeds. SplitMix64's finalizer, of the seed and the chain.
pub fn chain_seed(seed: u64, chain: u64) -> u64 {
    let mut z = seed ^ chain.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// For benchmarks: the log density and its gradient at `position`, `calls` times, as the
/// sampler calls it, returning the log density.
pub fn logp_loop(model: Arc<ExportedModel>, position: &[f64], calls: u32) -> Result<f64> {
    let mut functions = Functions { logp: model.logp.session(), expand: model.expand.session(), arguments: vec![], model };
    let mut gradient = vec![0.0; position.len()];
    let mut logp = f64::NAN;
    for _ in 0..calls {
        logp = functions.logp(position, &mut gradient).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    }
    Ok(logp)
}
