//! Samples the exported models natively (`cargo test --release`, with the models
//! exported for this machine); `web/` does the same in a browser.

use arrow::array::AsArray as _;
use arrow::datatypes::Float64Type;
use arrow::ipc::reader::StreamReader;
use browser_demo::nuts::{Coords, Data, ExportedModel, sample};
use browser_demo::{LinkedModel, settings};
use nuts_rs::{DiagNutsSettings, LowRankNutsSettings, Settings};
use std::collections::HashMap;
use std::sync::Arc;

/// The model of schools named after their position.
fn model(y: Vec<f64>, sigma: Vec<f64>) -> anyhow::Result<Arc<ExportedModel>> {
    let school = Coords::Strings((0..y.len()).map(|k| format!("s{k}")).collect());
    let data = vec![
        Data { shape: vec![y.len() as i64], values: y },
        Data { shape: vec![sigma.len() as i64], values: sigma },
    ];
    let linked = LinkedModel::find("eight_schools")?;
    let coords = HashMap::from([("school".into(), school)]);
    ExportedModel::new(linked.packages()?, linked.metadata, data, coords)
}

/// The posterior mean of the scalar `name` over the draws of `settings`, and the number
/// of divergences.
fn posterior_mean(model: Arc<ExportedModel>, settings: impl Settings, name: &str) -> (f64, usize) {
    let traces = sample(model, settings, None).expect("sampling works");
    assert_eq!(traces.len(), 4);
    let (mut sum, mut n, mut divergent) = (0.0, 0, 0);
    for trace in &traces {
        let values = trace.posterior.column_by_name(name).unwrap().as_primitive::<Float64Type>();
        sum += values.values().iter().sum::<f64>();
        n += values.len();
        let diverging = trace.sample_stats.column_by_name("diverging").unwrap();
        divergent += diverging.as_boolean().true_count();
    }
    (sum / n as f64, divergent)
}

#[test]
fn eight_schools_posterior() {
    let y = vec![28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
    let sigma = vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
    let model = model(y, sigma).unwrap();
    // The posterior mean of mu is about 4.4, its posterior sd about 3.3: 4000 draws, with
    // either mass matrix, put the estimate well within 1. The non-centered model barely
    // diverges.
    let diag = settings(DiagNutsSettings::default(), 42, 4, 1000, 1000);
    let low_rank = settings(LowRankNutsSettings::default(), 42, 4, 1000, 1000);
    for (mu, divergent) in
        [posterior_mean(model.clone(), diag, "mu"), posterior_mean(model, low_rank, "mu")]
    {
        assert!((mu - 4.4).abs() < 1.0, "posterior mean of mu: {mu}");
        assert!(divergent < 40, "{divergent} divergences");
    }
}

#[test]
fn other_numbers_of_schools() {
    // Precise schools that agree: mu is close to their effect.
    let (mu, _) = posterior_mean(
        model(vec![10.0, 11.0, 9.0], vec![1.0; 3]).unwrap(),
        settings(DiagNutsSettings::default(), 42, 4, 1000, 1000),
        "mu",
    );
    assert!((mu - 10.0).abs() < 1.0, "posterior mean of mu: {mu}");
    assert!(model(vec![1.0], vec![1.0, 2.0]).is_err());
}

#[test]
fn arrow_streams_carry_dims_and_coords() {
    let model = model(vec![1.0, 2.0], vec![1.0; 2]).unwrap();
    let traces = sample(model.clone(), settings(DiagNutsSettings::default(), 1, 2, 20, 10), None).unwrap();
    let read = |bytes: Vec<u8>| {
        let reader = StreamReader::try_new(bytes.as_slice(), None).unwrap();
        let schema = reader.schema();
        let rows: usize = reader.map(|b| b.unwrap().num_rows()).sum();
        (schema, rows)
    };
    let (posterior, rows) = read(model.ipc(traces.iter().map(|t| &t.posterior)).unwrap());
    assert_eq!(rows, 20, "the draws of both chains");
    let theta = posterior.field_with_name("theta").unwrap().metadata();
    assert_eq!((theta["dims"].as_str(), theta["shape"].as_str()), ("school", "2"));
    let coords: serde_json::Value = serde_json::from_str(&posterior.metadata()["coords"]).unwrap();
    assert_eq!(coords["school"], serde_json::json!(["s0", "s1"]));
    assert_eq!(
        coords["unconstrained_parameter"],
        serde_json::json!(["mu", "tau_log__", "z[s0]", "z[s1]"])
    );
    let (stats, _) = read(model.ipc(traces.iter().map(|t| &t.sample_stats)).unwrap());
    let gradient = stats.field_with_name("transformed_gradient").unwrap().metadata();
    assert_eq!(gradient["dims"], "unconstrained_parameter");
}

/// Bike sharing data of the model's ranks and dtypes, by name: `days` days of every
/// hour in two months, with rentals of about `mean` an hour that peak in the evening.
fn bike_data(days: usize, mean: f64) -> HashMap<&'static str, Data> {
    let hours = days * 24;
    let knots = 4;
    let data = |values: Vec<f64>, shape: Vec<usize>| Data {
        values,
        shape: shape.into_iter().map(|l| l as i64).collect(),
    };
    let per_hour = |f: &dyn Fn(usize, usize) -> f64| {
        (0..hours).map(|i| f(i / 24, i % 24)).collect::<Vec<_>>()
    };
    // A basis of rows that sum to 1, as a spline's.
    let basis = |rows: usize| {
        let mut values = vec![0.0; rows * knots];
        for r in 0..rows {
            let k = r % (knots - 1);
            values[r * knots + k] = 0.5;
            values[r * knots + k + 1] = 0.5;
        }
        values
    };
    HashMap::from([
        ("rentals", data(per_hour(&|_, h| (mean * (1.0 + 0.5 * (h == 18) as u8 as f64)).round()), vec![hours])),
        ("day_index", data(per_hour(&|d, _| d as f64), vec![hours])),
        ("hour_index", data(per_hour(&|_, h| h as f64), vec![hours])),
        ("weather_index", data(per_hour(&|d, _| (d % 3) as f64), vec![hours])),
        ("humidity", data(per_hour(&|_, h| ((h as f64) * 0.7).sin()), vec![hours])),
        ("wind", data(per_hour(&|_, h| ((h as f64) * 1.3).cos()), vec![hours])),
        ("temperature_basis", data(basis(hours), vec![hours, knots])),
        ("day_month", data((0..days).map(|d| (d >= days / 2) as u8 as f64).collect(), vec![days])),
        ("day_weekday", data((0..days).map(|d| (d % 7) as f64).collect(), vec![days])),
        ("day_workingday", data((0..days).map(|d| (d % 7 < 5) as u8 as f64).collect(), vec![days])),
        ("temperature_grid_basis", data(basis(10), vec![10, knots])),
        ("parametrization", data(vec![1.0; 7], vec![7])),
        ("month_number", data(vec![5.0, 6.0], vec![2])),
    ])
}

/// The bike sharing model of `data`, in the order of its metadata.
fn bike_model(mut data: HashMap<&'static str, Data>) -> anyhow::Result<Arc<ExportedModel>> {
    let linked = LinkedModel::find("bike_sharing")?;
    let metadata: serde_json::Value = serde_json::from_str(linked.metadata)?;
    let ordered = (metadata["data"].as_array().unwrap().iter())
        .map(|d| data.remove(d["name"].as_str().unwrap()).expect("every data"))
        .collect();
    ExportedModel::new(linked.packages()?, linked.metadata, ordered, HashMap::new())
}

#[test]
fn bike_sharing_finds_the_mean_rate() {
    let days = 14;
    let model = bike_model(bike_data(days, 100.0)).unwrap();
    let traces = sample(model, settings(DiagNutsSettings::default(), 3, 2, 300, 100), None).unwrap();
    let posterior = &traces[0].posterior;
    let shape = |name: &str| posterior.schema().field_with_name(name).unwrap().metadata()["shape"].clone();
    assert_eq!(shape("day_effect"), days.to_string());
    assert_eq!(shape("hour_profile"), "24,2");
    assert_eq!(shape("variance_share"), "7");
    // About 100 an hour, a little more at six: the intercept, the mean log rate, is
    // near log(100).
    let intercept = posterior.column_by_name("intercept").unwrap().as_primitive::<Float64Type>();
    let mean = intercept.values().iter().sum::<f64>() / intercept.len() as f64;
    assert!((mean - 100f64.ln()).abs() < 0.2, "posterior mean of the intercept: {mean}");
}

#[test]
fn bike_sharing_takes_a_single_month() {
    // One month: its zero-sum effect is 0, not a failure.
    let mut data = bike_data(7, 50.0);
    data.insert("day_month", Data { values: vec![0.0; 7], shape: vec![7] });
    data.insert("month_number", Data { values: vec![5.0], shape: vec![1] });
    let model = bike_model(data).unwrap();
    sample(model, settings(DiagNutsSettings::default(), 1, 1, 50, 10), None).unwrap();
}
