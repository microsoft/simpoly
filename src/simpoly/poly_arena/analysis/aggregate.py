# SPDX-License-Identifier: MIT

import typing as ty
from collections.abc import Mapping

import numpy as np
import pandas as pd


def aggregate_cooling_history(
    history: pd.DataFrame,
    *,
    poly_id: str,
    stage_base_step: int,
    steps_per_stage: int,
    tail_steps: int,
    highest_temperature_k: float | Mapping[ty.Any, float],
    lowest_temperature_k: float | Mapping[ty.Any, float],
    temperature_step_k: float = 20.0,
    model: str = "MD",
    min_points: int = 10,
    seed_col: str = "seed",
    step_col: str = "timesteps",
    temperature_col: str = "temperature",
    density_col: str = "density",
) -> pd.DataFrame:
    """Average the exact physical tail of each authored cooling stage."""
    required = {seed_col, step_col, temperature_col, density_col}
    missing = required - set(history.columns)
    if missing:
        raise ValueError(f"Missing cooling-history columns: {sorted(missing)}")
    if not 0 < tail_steps <= steps_per_stage:
        raise ValueError("tail_steps must be in (0, steps_per_stage]")
    if temperature_step_k <= 0:
        raise ValueError("temperature_step_k must be positive")

    frame = (
        history[[seed_col, step_col, temperature_col, density_col]]
        .dropna()
        .drop_duplicates([seed_col, step_col])
        .sort_values([seed_col, step_col])
        .copy()
    )
    seeds = frame[seed_col].drop_duplicates()

    def _schedule_values(
        value: float | Mapping[ty.Any, float], name: str
    ) -> pd.Series:
        if isinstance(value, Mapping):
            mapped = frame[seed_col].map(value)
            missing_seeds = frame.loc[mapped.isna(), seed_col].unique()
            if len(missing_seeds):
                raise ValueError(f"{name} is missing seeds: {missing_seeds.tolist()}")
            return mapped.astype(float)
        return pd.Series(float(value), index=frame.index)

    highest = _schedule_values(highest_temperature_k, "highest_temperature_k")
    lowest = _schedule_values(lowest_temperature_k, "lowest_temperature_k")
    frame["stage_index"] = (
        (frame[step_col] - stage_base_step) // steps_per_stage
    ).astype(int)
    frame["target_temperature_k"] = (
        highest - temperature_step_k * frame["stage_index"]
    )
    frame = frame[
        (frame["stage_index"] >= 0)
        & (frame["target_temperature_k"] >= lowest)
    ].copy()
    frame["stage_start_step"] = (
        stage_base_step + frame["stage_index"] * steps_per_stage
    )
    frame["stage_end_step"] = frame["stage_start_step"] + steps_per_stage
    frame["tail_start_step"] = frame["stage_end_step"] - tail_steps
    frame = frame[frame[step_col] >= frame["tail_start_step"]]

    keys = [seed_col, "stage_index", "target_temperature_k"]
    stages = (
        frame.groupby(keys, as_index=False)
        .agg(
            retained_points=(step_col, "size"),
            stage_start_step=("stage_start_step", "first"),
            stage_end_step=("stage_end_step", "first"),
            tail_start_step=("tail_start_step", "first"),
            first_retained_step=(step_col, "min"),
            last_retained_step=(step_col, "max"),
            temperature_mean=(temperature_col, "mean"),
            temperature_std=(temperature_col, "std"),
            density_mean=(density_col, "mean"),
            density_std=(density_col, "std"),
        )
        .sort_values([seed_col, "stage_index"])
        .reset_index(drop=True)
    )
    if stages.empty:
        raise ValueError("No authored cooling stages were found")

    schedule = pd.DataFrame(
        {
            seed_col: seeds,
            "highest": seeds.map(highest_temperature_k)
            if isinstance(highest_temperature_k, Mapping)
            else float(highest_temperature_k),
            "lowest": seeds.map(lowest_temperature_k)
            if isinstance(lowest_temperature_k, Mapping)
            else float(lowest_temperature_k),
        }
    ).set_index(seed_col)
    expected_counts = (
        ((schedule["highest"] - schedule["lowest"]) / temperature_step_k)
        .round()
        .astype(int)
        + 1
    )
    counts = stages.groupby(seed_col).size().reindex(seeds, fill_value=0)
    bad_counts = counts[counts != expected_counts]
    too_short = stages[stages["retained_points"] < min_points]
    if not bad_counts.empty or not too_short.empty:
        raise ValueError(
            "Incomplete cooling history: "
            f"stage counts={bad_counts.to_dict()}, "
            f"short stages={len(too_short)}"
        )

    stages.insert(0, "model", model)
    stages.insert(1, "poly_id", poly_id)
    stages["delta_T"] = stages["target_temperature_k"]
    return stages


def aggregate_measurements(values, stds):
    """
    Aggregate measurements using inverse variance weighting: more precise measurements (smaller std) get higher weight.
    """
    values = np.array(values)
    stds = np.array(stds)

    # weights are inverse of variance (1/σ²)
    weights = 1 / (stds**2)

    # weighted average
    combined_value = np.sum(weights * values) / np.sum(weights)

    # combined standard deviation
    combined_std = 1 / np.sqrt(np.sum(weights))

    return combined_value, combined_std


def aggregate_simulations(
    df: pd.DataFrame,
    cols: ty.Sequence[tuple[str, str | None]],
    by: ty.Sequence[str] | None = None,
):
    """
    Aggregate measurements in a DataFrame, optionally grouped by specified columns.
    """

    def _aggregate(df: pd.DataFrame, cols: ty.Sequence[tuple[str, str | None]]) -> pd.Series:
        result: dict[str, int | float] = {"n": len(df)}  # count of elements aggregated

        for val_col, std_col in cols:
            # case: no weights provided, just compute mean and std
            if std_col is None:
                result[val_col] = df[val_col].mean()
                result[f"{val_col}_std"] = df[val_col].std()

            # case: weights provided, use inverse variance weighting
            else:
                # measurement values and associated noise
                values = df[val_col].to_numpy()
                stds = df[std_col].to_numpy()

                # remove NaNs
                mask = ~(np.isnan(values) | np.isnan(stds))
                values = values[mask]
                stds = stds[mask]

                # combine measurements
                if len(values) == 0:
                    result.update({val_col: np.nan, std_col: np.nan})
                elif len(values) == 1:
                    result.update({val_col: values[0], std_col: stds[0]})
                else:
                    combined_val, combined_std = aggregate_measurements(values, stds)
                    result.update(
                        {
                            val_col: combined_val,
                            std_col: combined_std,
                        }
                    )

        return pd.Series(result)

    if by is None:
        return _aggregate(df, cols=cols)

    return df.groupby(by=by).apply(_aggregate, cols=cols, include_groups=False).reset_index()  # type: ignore
