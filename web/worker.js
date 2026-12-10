// Samples chains in the background, one at a time, so that the page stays responsive;
// the page runs a worker per chain it samples at once (`app.js`). A chain draws in
// slices, posting its progress after each and answering messages in between, so that
// it can be stopped.
//
// In:  {module}: the compiled wasm module, once, before any chain;
//      {chain, model, data, shapes, coords, seed, tune, draws, mass_matrix}: sample the
//      chain `chain` of the linked model, by name, e.g. "eight_schools"; per data of the
//      model, by name, its values (a Float64Array) and, unless one-dimensional, its
//      shape; the coords of the data's dims, e.g. {school: ["A", ...]}; and the
//      sampler's settings, with mass_matrix "diag" or "low_rank";
//      {stop: true}: stop the chain sampling, keeping its draws so far.
// Out: {chain, progress: {finished, total, divergences, tuning, step_size, gradients,
//      log_fisher}} (`Run::progress` in src/lib.rs), then {chain, posterior,
//      sampleStats, stopped}, the draws as Arrow IPC streams, or {chain, error}.
import init, { metadata, Run } from "./pkg/browser_demo.js";

/// How long a chain draws before it looks at its messages, in milliseconds.
const SLICE = 100;

let ready = null;
let stopping = false;

/// Let the worker answer its messages: a message to itself queues behind them, without
/// the clamping of `setTimeout`.
const channel = new MessageChannel();
const pause = () => new Promise((resolve) => {
  channel.port1.onmessage = resolve;
  channel.port2.postMessage(null);
});

onmessage = async ({ data: { module, stop, chain, model, data, shapes = {}, ...config } }) => {
  if (module) {
    ready = init({ module_or_path: module });
    return;
  }
  if (stop) {
    stopping = true;
    return;
  }
  stopping = false;
  let run;
  try {
    await ready;
    /// The data the model takes, in order: [{name: "y", dims: ["school"]}, ...].
    const inputs = JSON.parse(metadata(model)).data;
    const arrays = inputs.map(({ name }) => {
      if (!(name in data)) throw new Error(`the model takes the data ${name}`);
      return data[name];
    });
    const shapesInOrder = inputs.map(({ name }) => shapes[name] ?? [data[name].length]);
    run = new Run(model, arrays, JSON.stringify({ ...config, chain, shapes: shapesInOrder }));
    let done = false;
    while (!stopping && !done) {
      done = run.advance(SLICE);
      const progress = JSON.parse(run.progress());  // null if done in the first slice
      if (progress) postMessage({ chain, progress });
      if (!done) await pause();
    }
    const trace = run.finish();
    const [posterior, sampleStats] = [trace.posterior, trace.sample_stats];
    trace.free();
    postMessage({ chain, posterior, sampleStats, stopped: !done },
                [posterior.buffer, sampleStats.buffer]);
  } catch (error) {
    postMessage({ chain, error: String(error) });
  } finally {
    run?.free();
  }
};
