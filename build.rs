//! Links the models' packages, exported by `export_model.py` into the directory
//! `DEMO_MODELS` (default `model` next to this file), and hands each model's metadata
//! to the crate, e.g. `EIGHT_SCHOOLS_METADATA` for `eight_schools.json`.
//!
//! Natively, each package is linked as a library of this crate, which the linker sees
//! before the runtime's code, whose functions the packages call. WebAssembly's linker
//! (lld) finds symbols whatever the order, and takes the objects as they are.

use std::path::PathBuf;

/// The models `src/lib.rs` links, by the name they were exported under.
const MODELS: [&str; 2] = ["eight_schools", "stochastic_volatility"];

fn main() {
    println!("cargo:rerun-if-env-changed=DEMO_MODELS");
    // Relative to this crate, as `include_str!` would take a relative path relative to
    // the source file.
    let directory = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join(std::env::var("DEMO_MODELS").unwrap_or_else(|_| "model".into()));
    let wasm =
        std::env::var("CARGO_CFG_TARGET_FAMILY").is_ok_and(|f| f.split(',').any(|f| f == "wasm"));
    if !wasm {
        println!("cargo:rustc-link-search=native={}", directory.display());
    }
    for model in MODELS {
        let metadata = directory.join(format!("{model}.json"));
        if !metadata.exists() {
            panic!(
                "no exported {model} in {}: run `python export_model.py {}` (with --wasm32 \
                 for the browser)",
                directory.display(),
                directory.display()
            );
        }
        println!("cargo:rerun-if-changed={}", metadata.display());
        println!(
            "cargo:rustc-env={}_METADATA={}",
            model.to_uppercase(),
            metadata.display()
        );
        for function in ["shapes", "logp", "expand"] {
            let package = format!("{model}_{function}");
            let object = directory.join(format!("{package}.o"));
            println!("cargo:rerun-if-changed={}", object.display());
            if wasm {
                println!("cargo:rustc-link-arg={}", object.display());
            } else {
                println!("cargo:rustc-link-lib=static:-bundle,+verbatim={package}.o");
            }
        }
    }
}
