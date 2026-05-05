"""
This file contains some useful functions for
processing the batch results
"""

import pickle
from typing import Literal, TypedDict, Optional
from pandas import DataFrame, Series
from data.modeling.outputs import load_east_river_batch_paths
import potions as pt


class BatchItem(TypedDict):
    """An individual item produced by the batch run"""

    hydro_obj: Series  # The objective functions of the hydrology simulation
    hydro_sim: DataFrame  # The complete hydrology simulation
    rt_obj: DataFrame  # The objective functions of the reactive transport simulation, with the columns being the objective function name and index being the species
    rt_sim: DataFrame  # The complete reactive transport simulation results


class SimResults(TypedDict):
    """
    The inputs (params) and outputs (sim) for the batch results to keep the parameters and results together.
    The simulation will be none if the objective functions are not good enough
    """

    params: Series
    sim: Optional[BatchItem]


class BatchMeta(TypedDict):
    """
    The parts of the batch run that are not the simulations, including the inputs (parameters) and the objective
    functions
    """

    params: DataFrame
    hydro_objectives: DataFrame
    rt_objectives: DataFrame


def aggregate_batch_meta(
    model_config: Literal["hbv", "potions"], which: Literal["calibration", "testing"]
) -> BatchMeta:
    """
    Get the batch metadata for the batch run.
    """
    batch_file_path: list[str]
    if model_config == "hbv":
        batch_file_path = load_east_river_batch_paths("traditional", which)
    else:
        batch_file_path = load_east_river_batch_paths("lateral", which)

    param_rows: list[Series] = []
    hydro_rows: list[Series] = []
    rt_rows: list[Series] = []
    for file_path in batch_file_path:
        with open(file_path, "rb") as f:
            batch_res: list[SimResults] = pickle.load(f)

        for x in batch_res:
            param_rows.append(x["params"])

            if x["sim"] is not None:
                hydro_rows.append(x["sim"]["hydro_obj"])
                rt_rows.append(x["sim"]["rt_obj"].T["DOC"])
            else:
                hydro_rows.append(Series())
                rt_rows.append(Series())

    param_df: DataFrame = DataFrame(param_rows).reset_index(drop=True)
    hydro_df: DataFrame = DataFrame(hydro_rows).reset_index(drop=True)
    rt_df: DataFrame = DataFrame(rt_rows).reset_index(drop=True)

    return {"hydro_objectives": hydro_df, "params": param_df, "rt_objectives": rt_df}


def get_batch_hydro_column(
    model_config: Literal["traditional", "lateral"],
    column: str,
    which: Literal["calibration", "testing"],
) -> DataFrame:
    """
    Get all realizations of a hydrological simulation variable. Select between the HBV simulation and the
    Potions configurations and select the column name. Returns a DataFrame with the columns being each sample
    column and the index being the datetime of the simulation. For example, passing column='q_lat_surface' will get all
    of the lateral surface flow columns.
    """
    file_paths: list[str]
    if model_config == "traditional":
        file_paths = load_east_river_batch_paths("traditional", which=which)
    elif model_config == "lateral":
        file_paths = load_east_river_batch_paths("lateral", which=which)
    else:
        raise ValueError(f"Unknown model configuration {model_config}")

    # Get the columns
    cols: dict[int, Series] = {}

    counter: int = 0
    for file_path in file_paths:
        with open(file_path, "rb") as f:
            model_res: list[SimResults] = pickle.load(f)

        for x in model_res:
            if x["sim"]:
                cols[counter] = x["sim"]["hydro_sim"][column]

            counter += 1

    return DataFrame(cols)


def get_batch_rt_column(
    model_config: Literal["traditional", "lateral"],
    column: str,
    which: Literal["calibration", "testing"],
) -> DataFrame:
    """
    Get all realizations of a reactive transport variable. Select between the HBV simulation and the
    Potions configurations and select the column name. Returns a DataFrame with the columns being each sample
    column and the index being the datetime of the simulation. For example, column='DOC_riv' will get all of the
    simulated DOC time series in the river.
    """
    file_paths: list[str]
    if model_config == "traditional":
        file_paths = load_east_river_batch_paths("traditional", which=which)
    elif model_config == "lateral":
        file_paths = load_east_river_batch_paths("lateral", which=which)
    else:
        raise ValueError(f"Unknown model configuration {model_config}")

    # Get the columns
    cols: dict[int, Series] = {}

    counter: int = 0
    for file_path in file_paths:
        with open(file_path, "rb") as f:
            model_res: list[SimResults] = pickle.load(f)

        for x in model_res:
            if x["sim"]:
                cols[counter] = x["sim"]["rt_sim"][column]

            counter += 1

    return DataFrame(cols)


def aggregate_batch(batch: list[DataFrame], column: str) -> DataFrame:
    """Aggregate all of the simulations"""
    cols: list[Series] = [x[column] for x in batch]

    df: DataFrame = DataFrame(cols)

    return DataFrame(
        data={
            "mean": df.mean().rename("mean"),
            "median": df.median().rename("median"),
            "std": df.std().rename("std"),
            "min": df.min().rename("min"),
            "max": df.max().rename("max"),
            "pctl_25": df.quantile(0.25).rename("pctl_25"),
            "pctl_75": df.quantile(0.75).rename("pctl_75"),
            "pctl_10": df.quantile(0.10).rename("pctl_10"),
            "pctl_20": df.quantile(0.20).rename("pctl_20"),
            "pctl_30": df.quantile(0.30).rename("pctl_30"),
            "pctl_40": df.quantile(0.40).rename("pctl_40"),
            "pctl_50": df.quantile(0.50).rename("pctl_50"),
            "pctl_60": df.quantile(0.60).rename("pctl_60"),
            "pctl_70": df.quantile(0.70).rename("pctl_70"),
            "pctl_80": df.quantile(0.80).rename("pctl_80"),
            "pctl_90": df.quantile(0.90).rename("pctl_90"),
        }
    )
