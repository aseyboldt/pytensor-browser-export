// Samples in the background, so that the page stays responsive: in one call, which
// posts the progress as it goes.
//
// In:  {model, data, shapes, coords, seed, chains, tune, draws, mass_matrix}: the linked model, by
//      name, e.g. "eight_schools"; per data of the model, by name, its values (a Float64Array) and, unless one-dimensional, its shape; the
//      coords of the data's dims, e.g. {school: ["A", ...]}; and the sampler's settings,
//      with mass_matrix "diag" or "low_rank"
// Out: {progress: {elapsed, chains: [{finished, total, divergences, tuning, step_size,
//      gradients, log_fisher}, ...]}} (`sample` in src/lib.rs), then
//      {posterior, sampleStats, ms}, the draws as Arrow IPC streams, or {error}.
import init, { metadata, sample } from "./pkg/browser_demo.js";

const ready = init();

onmessage = async ({ data: { model, data, shapes = {}, ...config } }) => {
  try {
    await ready;
    /// The data the model takes, in order: [{name: "y", dims: ["school"]}, ...].
    const inputs = JSON.parse(metadata(model)).data;
    const arrays = inputs.map(({ name }) => {
      if (!(name in data)) throw new Error(`the model takes the data ${name}`);
      return data[name];
    });
    const start = performance.now();
    const trace = sample(
      model,
      arrays,
      JSON.stringify({ ...config, shapes: inputs.map(({ name }) => shapes[name] ?? [data[name].length]) }),
      (report) => postMessage({ progress: JSON.parse(report) }),
    );
    const [posterior, sampleStats] = [trace.posterior, trace.sample_stats];
    trace.free();
    postMessage({ posterior, sampleStats, ms: performance.now() - start },
                [posterior.buffer, sampleStats.buffer]);
  } catch (error) {
    postMessage({ error: String(error) });
  }
};
