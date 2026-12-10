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

#[test]
fn stochastic_volatility_has_a_volatility_per_day() {
    let days = 50;
    let returns = (0..days).map(|t| 0.01 * ((t as f64) * 1.3).sin()).collect();
    let linked = LinkedModel::find("stochastic_volatility").unwrap();
    let data = vec![Data { values: returns, shape: vec![days] }];
    let model = ExportedModel::new(linked.packages().unwrap(), linked.metadata, data, HashMap::new())
        .unwrap();
    let traces = sample(model, settings(DiagNutsSettings::default(), 3, 1, 50, 20), None).unwrap();
    let volatility = traces[0].posterior.schema().field_with_name("volatility").unwrap().clone();
    assert_eq!(volatility.metadata()["shape"], days.to_string());
}
