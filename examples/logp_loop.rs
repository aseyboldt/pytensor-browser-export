//! The bike sharing model natively, on the data `bench/` writes (`bench/bike_data.json`):
//! the cost of one evaluation of its log density and gradient, as `bench/grad.mjs`
//! measures it in wasm, or, with `sample`, a sampling with the sampler's statistics.
//!
//!     python export_model.py model-native
//!     node bench/grad.mjs                    # writes bench/bike_data.json
//!     DEMO_MODELS=model-native cargo run --release --example logp_loop [sample [seed [low_rank]]]
use arrow::array::AsArray as _;
use arrow::datatypes::{Float64Type, UInt64Type};
use browser_demo::nuts::{Coords, Data, ExportedModel, sample};
use browser_demo::{LinkedModel, logp_loop_of, settings};
use nuts_rs::{DiagNutsSettings, LowRankNutsSettings};
use serde::Deserialize;
use std::collections::HashMap;
use std::time::Instant;

#[derive(Deserialize)]
struct Entry {
    name: String,
    shape: Vec<i64>,
    values: Vec<f64>,
}

#[derive(Deserialize)]
struct Dataset {
    data: Vec<Entry>,
    coords: HashMap<String, Vec<String>>,
}

fn main() -> anyhow::Result<()> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/bench/bike_data.json");
    let dataset: Dataset = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let linked = LinkedModel::find("bike_sharing")?;
    let order: serde_json::Value = serde_json::from_str(linked.metadata)?;
    let names: Vec<&str> =
        order["data"].as_array().unwrap().iter().map(|d| d["name"].as_str().unwrap()).collect();
    let data = || -> Vec<Data> {
        names
            .iter()
            .map(|name| {
                let e = dataset.data.iter().find(|e| e.name == *name).expect("the data");
                Data { values: e.values.clone(), shape: e.shape.clone() }
            })
            .collect()
    };
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("sample") {
        let seed = args.get(2).map_or(1, |s| s.parse().unwrap());
        let coords = (dataset.coords.iter())
            .map(|(d, c)| (d.clone(), Coords::Strings(c.clone())))
            .collect();
        let model = ExportedModel::new(linked.packages()?, linked.metadata, data(), coords)?;
        let t = Instant::now();
        let traces = if args.get(3).map(String::as_str) == Some("low_rank") {
            sample(model, settings(LowRankNutsSettings::default(), seed, 4, 500, 500), None)?
        } else {
            sample(model, settings(DiagNutsSettings::default(), seed, 4, 500, 500), None)?
        };
        let seconds = t.elapsed().as_secs_f64();
        let (mut gradients, mut depth, mut divergent, mut draws) = (0u64, 0u64, 0usize, 0usize);
        for trace in &traces {
            let stats = &trace.sample_stats;
            let column = |name| stats.column_by_name(name).unwrap();
            gradients += column("n_gradients").as_primitive::<UInt64Type>().values().iter().sum::<u64>();
            depth += column("depth").as_primitive::<UInt64Type>().values().iter().sum::<u64>();
            divergent += column("diverging").as_boolean().true_count();
            draws += stats.num_rows();
        }
        let mean = |name: &str| {
            let (mut sum, mut n) = (0.0, 0);
            for trace in &traces {
                let column = trace.posterior.column_by_name(name).unwrap();
                let values = column.as_primitive::<Float64Type>().values();
                sum += values.iter().sum::<f64>();
                n += values.len();
            }
            sum / n as f64
        };
        println!(
            "{seconds:.2} s, {:.1} gradients/draw, mean depth {:.2}, {divergent} divergent of {draws}; \
             total_sigma {:.3}, residual_sigma {:.3}, day_sigma {:.3}, hour_sigma {:.3}",
            gradients as f64 / draws as f64,
            depth as f64 / draws as f64,
            mean("total_sigma"),
            mean("residual_sigma"),
            mean("day_sigma"),
            mean("hour_sigma"),
        );
        return Ok(());
    }
    // A point in the unconstrained space, of the length the shapes give.
    let model = ExportedModel::new(linked.packages()?, linked.metadata, data(), HashMap::new())?;
    let size = model.dimension();
    let position: Vec<f64> = (0..size).map(|i| 0.1 * (i as f64).sin()).collect();
    let calls = 2000;
    logp_loop_of("bike_sharing", data(), &position, 100)?;
    let mut times: Vec<f64> = (0..5)
        .map(|_| {
            let t = Instant::now();
            logp_loop_of("bike_sharing", data(), &position, calls).unwrap();
            t.elapsed().as_secs_f64() / calls as f64 * 1e6
        })
        .collect();
    times.sort_by(f64::total_cmp);
    println!("pytensor-llvm (native): {:.2} / {:.2} µs per call ({size} parameters)", times[0], times[2]);
    Ok(())
}
