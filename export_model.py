"""Export the demo's models as packages for the demo crate: PyMC's eight schools and
a regression of hourly bike rentals.

Three functions per model, of its data, for datasets of any length, e.g. any number
of schools or days, and of the model's unconstrained parameters, joined into one
vector `x`; for eight schools, of the data `y` and `sigma`:

* `eight_schools_shapes(y, sigma)`: the shape of each parameter's piece of `x`;
* `eight_schools_logp(x, y, sigma)`: the log density and its gradient, which the
  sampler calls;
* `eight_schools_expand(x, y, sigma)`: the values stored for a draw, one output per
  value: the parameters in their own space (`tau` positive) and the deterministics.

    python export_model.py model            # for this machine, e.g. for `cargo test`
    python export_model.py model --wasm32   # for the browser

The directory gets the packages' objects (with their headers) and per model its
metadata, e.g. `eight_schools.json`: the dims of the data and of the stored values, and
the coords that don't change with the data (`export_pymc_model`). `build.rs` links the
objects and reads the metadata.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pymc as pm
from pymc.logprob.utils import ParameterValueError

import pytensor
import pytensor.tensor as pt
from pytensor.compile.mode import get_mode
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.replace import graph_replace
from pytensor.link.llvm.export import export
from pytensor.tensor.random.type import RandomType


def export_pymc_model(model: pm.Model, name: str, directory: Path, target=None) -> None:
    """Export `model` for a host that samples it, without Python, for any data of the
    `pm.Data`'s ranks and dtypes. Three packages in `directory`, of the data (`data`, the
    model's `pm.Data` in the order of `model.data_vars`) and of the unconstrained
    parameters `x`, the value variables raveled one after the other:

    * `<name>_shapes(*data)`: the shape of each value variable's piece of `x`, one int64
      vector per value variable, in the order of `parameters`;
    * `<name>_logp(x, *data)`: the log density and its gradient;
    * `<name>_expand(x, *data)`: the values stored for a draw, one output per value,
      each free variable in its own space and the deterministics.

    And `<name>.json`, the metadata of the packages' arguments, e.g. for eight schools:

        {"data": [{"name": "y", "dims": ["school"]}, ...],
         "values": [{"name": "mu", "dims": []}, {"name": "theta", "dims": ["school"]}, ...],
         "parameters": [{"name": "mu", "dims": []}, {"name": "tau_log__", "dims": []}, ...],
         "coords": {}}

    `data` and `values`: the data and the outputs of expand, in order, with the dims of
    their axes, `<name>_dim_<k>` where the model names none. `parameters`: the value
    variables in `x`, in order, with the dims of their random variables, to label the
    entries of `x` by the dims' coords where a piece has their length, which a
    transform such as to a simplex changes. `coords`: the model's
    coords of the dims no data has, whose lengths are fixed; the coords of the data's
    dims come with each dataset, as their lengths do.

    A dim of a `pm.Data` takes its length from the data, and every other dim keeps
    the length it has in the model.

    `target` is passed to `export`, e.g. `ir.Target.wasm32()` for the browser."""
    # The data as explicit inputs, after `x`: as shared variables, they would be inputs
    # too, but in an order of the function's choosing.
    data = {
        d: pt.tensor(d.name, dtype=d.type.dtype, shape=(None,) * d.type.ndim)
        for d in model.data_vars
    }

    def dims_of(var) -> list[str]:
        dims = model.named_vars_to_dims.get(var.name) or (None,) * var.ndim
        return [d or f"{var.name}_dim_{k}" for k, d in enumerate(dims)]

    data_dims = {
        dim: d_in.shape[axis]
        for d, d_in in data.items()
        for axis, dim in enumerate(dims_of(d))
    }
    lengths = {
        length: data_dims[dim] if dim in data_dims else pt.constant(length.get_value())
        for dim, length in model.dim_lengths.items()
        if isinstance(length, SharedVariable)
    }
    replacements = {**data, **lengths}

    x = pt.vector("x")
    pieces, shapes, offset = {}, [], 0
    for value in model.value_vars:
        # The value variable's shape: the random variable's, unless its transform
        # changes it, as to a simplex, one shorter.
        rv = model.values_to_rvs[value]
        transform = model.rvs_to_transforms.get(rv)
        transformed = transform.forward(rv, *rv.owner.inputs) if transform else rv
        shape = graph_replace(transformed.shape, replacements, strict=False)
        size = pt.prod(shape)
        pieces[value] = x[offset : offset + size].reshape(shape, ndim=value.ndim)
        shapes.append(shape.astype("int64"))
        offset = offset + size
    # Without the transformed values PyMC samples, named `<name>_<transform>__`.
    values = [v for v in model.unobserved_value_vars if not v.name.endswith("__")]
    logp, *expanded = graph_replace(
        [model.logp(), *values], {**replacements, **pieces}, strict=False
    )

    # A point outside the support, e.g. a negative scale, is a divergence, not an error.
    mode = get_mode("LLVM").clone(
        link_kwargs={"recoverable_exceptions": (ParameterValueError,)}
    )
    inputs = [x, *data.values()]
    functions = {
        "shapes": ([*data.values()], shapes),
        "logp": (inputs, [logp, pytensor.grad(logp, x)]),
        "expand": (inputs, expanded),
    }
    for kind, (ins, outs) in functions.items():
        fn = pytensor.function(ins, outs, mode=mode, on_unused_input="ignore")
        # Other shared variables would be inputs the host doesn't know of.
        hidden = [
            i.variable
            for i in fn.maker.inputs[len(ins) :]
            if not isinstance(i.variable.type, RandomType)
        ]
        if hidden:
            raise ValueError(f"{kind} depends on shared variables other than data: {hidden}")
        export(fn, f"{name}_{kind}", directory, target=target)

    metadata = {
        "data": [{"name": d.name, "dims": dims_of(d)} for d in data],
        "values": [{"name": v.name, "dims": dims_of(v)} for v in values],
        "parameters": [
            {"name": v.name, "dims": dims_of(model.values_to_rvs[v])}
            for v in model.value_vars
        ],
        "coords": {
            dim: np.asarray(coords).tolist()
            for dim, coords in model.coords.items()
            if dim not in data_dims and coords is not None
        },
    }
    (directory / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n")


def eight_schools(y, sigma) -> pm.Model:
    """The eight schools of Rubin (1981), non-centered, for the data `y` and `sigma`
    (`pm.Data`, so that the number of schools can change)."""
    with pm.Model(coords={"school": range(len(y))}) as model:
        y = pm.Data("y", y, dims="school")
        sigma = pm.Data("sigma", sigma, dims="school")
        mu = pm.Normal("mu", 0.0, 5.0)
        tau = pm.HalfNormal("tau", 5.0)
        z = pm.Normal("z", 0.0, 1.0, dims="school")
        theta = pm.Deterministic("theta", mu + tau * z, dims="school")
        pm.Normal("obs", theta, sigma, observed=y, dims="school")
    return model


#: The sources of variance of the bike sharing model's log rate, in the order of its
#: `source` dim: each has a share of the effects' total variance (`variance_share`).
#: Only sources of several effects: a single slope says next to nothing about the
#: standard deviation it would be drawn from, so its share would be its prior.
SOURCES = [
    "month", "weekday", "day", "hour", "hour_workingday", "weather", "temperature",
]
#: The prior standard deviation of the slopes of the standardized covariates, the
#: change of the log rate per standard deviation: a factor of up to about e ≈ 2.7.
SLOPE_SIGMA = 0.5
HOURS = [f"{h:02d}:00" for h in range(24)]
WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
DAY_TYPES = ["weekend or holiday", "working day"]
WEATHER = ["clear", "mist", "light rain or snow", "heavy rain or snow"]


def bike_sharing(data: dict) -> pm.Model:
    """Hourly rentals of Capital Bikeshare (Fanaee-T and Gama, 2013), a negative binomial
    regression of the counts on a log rate that adds up effects of the calendar month,
    the weekday, the day, the hour (by working day or not), the weather, the temperature
    (a spline), the humidity and the wind.

    The variance of the effects on the log rate is split between their sources:
    `total_sigma` is its standard deviation, `variance_share` the Dirichlet share of
    each source (dim `source`, `SOURCES`), and a source's standard deviation is
    `total_sigma * sqrt(share)`. Effects of categories without a natural reference are
    zero-sum normal, so that no category is the reference; their standard deviations are
    corrected by `n / (n - 1)` per zero-sum axis, so that the share is that of the
    effects' variance. The weather is relative to clear weather: clear has no effect,
    the other kinds a normal effect each (dim `weather_vs_clear`), so that the intercept
    is the log rate of a clear hour of average month, weekday, day and hour.

    The slopes of the standardized humidity and wind are not sources: one value each
    says next to nothing about the standard deviation it is drawn from, so their shares
    were their prior. They have a normal prior of their own (`SLOPE_SIGMA`).

    The residual, the overdispersion of the counts, has a prior of its own:
    `residual_sigma` is the log-scale standard deviation `s` of the negative binomial's
    gamma mixing, as a lognormal's, `count_dispersion = 1 / expm1(s^2)`. It is not a
    share of `total_sigma`: with an hour per observation, the data pin it down far
    better than the effects' total, and as a share, it had to move inversely with
    `total_sigma ** 2`, a curved ridge for the sampler.

    Each source is parametrized between centered and non-centered by
    its entry of the data `parametrization` (1 centered, 0 non-centered): `<source>_raw`
    has the standard deviation `sd ** p`, and `<source>_effect = sd ** (1 - p) *
    <source>_raw`.

    `data` holds the arrays of `pm.Data` by name, e.g. from `web/bike.js`: per hour
    observed (dim `observation`) `rentals`, `day_index`, `hour_index`,
    `weather_index`, the standardized `humidity` and `wind`, and the rows of
    `temperature_basis` (dims `observation`, `temperature_knot`); per day (dim `day`)
    `day_month`, `day_weekday`, `day_workingday`; per month (dim `month`)
    `month_number`, the calendar month; `temperature_grid_basis` (dims
    `temperature_grid`, `temperature_knot`), the spline at the temperatures of
    `temperature_curve`; and `parametrization` (dim `source`)."""
    coords = {
        "hour": HOURS, "weekday": WEEKDAYS, "workingday": DAY_TYPES, "weather": WEATHER,
        "weather_vs_clear": WEATHER[1:],
    }
    with pm.Model(coords=coords) as model:
        def data_var(name, dims, dtype="float64"):
            return pm.Data(name, np.asarray(values[name], dtype=dtype), dims=dims)

        values = data
        rentals = data_var("rentals", "observation", "int64")
        day_index = data_var("day_index", "observation", "int64")
        hour_index = data_var("hour_index", "observation", "int64")
        weather_index = data_var("weather_index", "observation", "int64")
        humidity = data_var("humidity", "observation")
        wind = data_var("wind", "observation")
        temperature_basis = data_var("temperature_basis", ("observation", "temperature_knot"))
        day_month = data_var("day_month", "day", "int64")
        day_weekday = data_var("day_weekday", "day", "int64")
        day_workingday = data_var("day_workingday", "day", "int64")
        temperature_grid_basis = data_var(
            "temperature_grid_basis", ("temperature_grid", "temperature_knot")
        )
        parametrization = data_var("parametrization", "source")
        # The calendar month (1 to 12) of each month modelled: what gives `month` its
        # length.
        month_number = data_var("month_number", "month", "int64")
        months = month_number.shape[0]

        total_sigma = pm.HalfNormal("total_sigma", 2.0)
        variance_share = pm.Dirichlet(
            "variance_share", a=pt.ones(len(SOURCES)), dims="source"
        )

        def source_sigma(source):
            share = variance_share[SOURCES.index(source)]
            return pm.Deterministic(f"{source}_sigma", total_sigma * pt.sqrt(share))

        def effect(source, dims, levels=(), reference=None):
            """The effect of `source` over `dims`, zero-sum over the axes of `levels`
            (their numbers of levels), else normal, between centered and non-centered.
            With `reference`, the dim of the categories but the first of `dims`, the
            first has no effect and the others are normal, relative to it."""
            sd = source_sigma(source)
            for n in levels:
                # One level is no effect (a zero sum of one is 0), whatever the scale.
                sd = sd * pt.sqrt(pt.switch(pt.gt(n, 1), n / pt.maximum(n - 1.0, 1.0), 1.0))
            power = parametrization[SOURCES.index(source)]
            if levels:
                raw = pm.ZeroSumNormal(
                    f"{source}_raw", sigma=sd**power, n_zerosum_axes=len(levels), dims=dims
                )
            else:
                raw = pm.Normal(f"{source}_raw", 0.0, sd**power, dims=reference or dims or None)
            value = sd ** (1.0 - power) * raw
            if reference:
                value = pt.concatenate([pt.zeros(1), value])
            return pm.Deterministic(f"{source}_effect", value, dims=dims or None)

        intercept = pm.Normal("intercept", 5.0, 2.0)
        month_effect = effect("month", "month", [months])
        weekday_effect = effect("weekday", "weekday", [7])
        day_effect = effect("day", "day", [day_month.shape[0]])
        hour_effect = effect("hour", "hour", [24])
        hour_workingday_effect = effect(
            "hour_workingday", ("hour", "workingday"), [24, 2]
        )
        weather_effect = effect("weather", "weather", reference="weather_vs_clear")
        knots = temperature_basis.shape[1]
        temperature_effect = effect("temperature", "temperature_knot", [knots])
        humidity_effect = pm.Normal("humidity_effect", 0.0, SLOPE_SIGMA)
        wind_effect = pm.Normal("wind_effect", 0.0, SLOPE_SIGMA)
        pm.Deterministic(
            "hour_profile",
            hour_effect[:, None] + hour_workingday_effect,
            dims=("hour", "workingday"),
        )
        pm.Deterministic(
            "temperature_curve", temperature_grid_basis @ temperature_effect, dims="temperature_grid"
        )

        # The log rate: what varies by day, then by hour.
        by_day = (
            month_effect[day_month] + weekday_effect[day_weekday] + day_effect
        )
        log_rate = (
            intercept
            + by_day[day_index]
            + hour_workingday_effect[hour_index, day_workingday[day_index]]
            + hour_effect[hour_index]
            + weather_effect[weather_index]
            + temperature_basis @ temperature_effect
            + humidity_effect * humidity
            + wind_effect * wind
        )
        residual_sigma = pm.HalfNormal("residual_sigma", 1.0)
        count_dispersion = pm.Deterministic(
            "count_dispersion", 1.0 / pt.expm1(pt.sqr(residual_sigma))
        )
        pm.NegativeBinomial(
            "rentals_observed", mu=pt.exp(log_rate), alpha=count_dispersion,
            observed=rentals, dims="observation",
        )
    return model


def synthetic_bike_data(days: int = 14, knots: int = 6, seed: int = 0) -> dict:
    """Data for `bike_sharing` of the right ranks and dtypes, e.g. to export it, which
    any data would do for: `days` days of every hour, in two months."""
    rng = np.random.default_rng(seed)
    n = days * 24
    basis = rng.dirichlet(np.ones(knots), size=n)
    return {
        "rentals": rng.poisson(100, size=n),
        "day_index": np.repeat(np.arange(days), 24),
        "hour_index": np.tile(np.arange(24), days),
        "weather_index": rng.integers(0, 4, size=n),
        "humidity": rng.normal(size=n),
        "wind": rng.normal(size=n),
        "temperature_basis": basis,
        "day_month": (np.arange(days) >= days // 2).astype(int),
        "day_weekday": np.arange(days) % 7,
        "day_workingday": (np.arange(days) % 7 < 5).astype(int),
        "month_number": np.array([4, 5]),
        "temperature_grid_basis": rng.dirichlet(np.ones(knots), size=20),
        "parametrization": np.ones(len(SOURCES)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--wasm32", action="store_true", help="export for the browser")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
    sigma = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
    target = None
    if args.wasm32:
        from pytensor_llvm import ir

        target = ir.Target.wasm32()
    export_pymc_model(eight_schools(y, sigma), "eight_schools", args.directory, target)
    export_pymc_model(bike_sharing(synthetic_bike_data()), "bike_sharing", args.directory, target)
