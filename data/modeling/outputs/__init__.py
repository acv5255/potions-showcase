from dataclasses import dataclass
import os
from typing import Any, Final, Literal, TypedDict
from glob import glob
import pickle
from emcee import EnsembleSampler, State  # type: ignore
import numpy as np
from scipy.optimize import OptimizeResult  # type: ignore
from pandas import DataFrame, Series
import pandas as pd
import potions as pt


# ==== Types ==== #
ModelConfig = Literal["traditional", "lateral"]
DataPeriod = Literal["calibration", "testing"]


class CalibrationData(TypedDict):
    network: pt.ReactionNetwork
    zone_configs: dict[str, pt.RtZoneConfiguration]
    forc: pt.ForcingData
    precip_conc: np.ndarray
    q_meas: Series
    conc_df: DataFrame
    model_type: type[pt.Model]


class McmcSiteResult(TypedDict):
    param_df: DataFrame
    obj_func_df: DataFrame
    sampler: EnsembleSampler
    model_steps: State


class DeOptimizeResults(TypedDict):
    param_df: DataFrame
    fitness: DataFrame
    final_res: OptimizeResult


class ModelInputs(TypedDict):
    cal_forc: pt.ForcingData
    cal_q_meas: Series
    test_forc: pt.ForcingData
    test_q_meas: Series
    cal_conc_df: DataFrame
    test_conc_df: DataFrame


class DeConfigOutputs(TypedDict):
    de_outputs: DeOptimizeResults
    config: CalibrationData
    inputs: ModelInputs
    bounds: dict[str, tuple[float, float]]


@dataclass
class DeOutputs:
    traditional: DeConfigOutputs
    lateral: DeConfigOutputs


@dataclass
class BatchConfigResults:
    hydro_df: DataFrame
    rt_df: DataFrame
    param_df: DataFrame
    hydro_simulations: list[DataFrame]
    rt_simulations: list[DataFrame]


@dataclass
class EastRiverBatch:
    trad_cal: BatchConfigResults
    trad_test: BatchConfigResults
    lat_cal: BatchConfigResults
    lat_test: BatchConfigResults


# =============== #

# ==== Constants ==== #
CURRENT_DIR: Final[str] = os.path.dirname(__file__)
# =================== #


def _get_file_path(*path_strings: str) -> str:
    """Get the path to a file in this directory without having to deal with absolute paths.

    This function joins the current directory (the directory containing this module)
    with the provided path components to construct a full file path. This is useful
    for accessing files relative to the location of this script without needing to
    manage absolute paths manually.

    Args:
        *path_strings: A variable-length argument list of path components to join.

    Returns:
        str: The full file path constructed by joining the current directory with
             the provided path components.
    """
    return os.path.join(CURRENT_DIR, *path_strings)


def load_east_river_de_outputs() -> DeOutputs:
    data_dir: str = _get_file_path("east_river", "differential_evolution_outputs")

    trad_file_path: str = os.path.join(
        data_dir, "hbv_differential_evolution_output.pickle"
    )
    lat_file_path: str = os.path.join(
        data_dir, "potions_differential_evolution_output.pickle"
    )

    with open(trad_file_path, "rb") as f:
        trad_res: DeConfigOutputs = pickle.load(f)

    with open(lat_file_path, "rb") as f:
        lat_res: DeConfigOutputs = pickle.load(f)

    return DeOutputs(traditional=trad_res, lateral=lat_res)


def load_east_river_batch_paths(
    model_config: ModelConfig, which: DataPeriod
) -> list[str]:
    """
    Load the file paths to the pickled files for the batch results.

    This function returns the sorted file paths to batch result files containing
    model outputs for the East River basin. The batch results are split into
    individual pickle files, each containing 96 model realizations, due to the
    large size of the complete dataset which cannot be loaded together as one file.

    For traditional HBV model configurations, batch results are stored in the 'hbv'
    subdirectory. For other model configurations (e.g., potions), batch results are
    stored in the 'potions' subdirectory.

    Args:
        model_config (ModelConfig): The model configuration type to load batch paths for.
            Must be either "traditional" for HBV model or other values for potions model.

    Returns:
        list[str]: A sorted list of file paths to the pickled batch result files.
            Each file contains 96 model realizations and is too large to load entirely
            into memory at once.

    Example:
        >>> paths = load_east_river_batch_paths("traditional")
        >>> print(paths[0])
        '/path/to/east_river/batch_results/hbv/batch_001.pickle'

    Note:
        The returned file paths are sorted in ascending order to ensure consistent
        processing order when iterating through batch results.
    """
    batch_folder_name: str = "hbv" if model_config == "traditional" else "potions"
    batch_folder: str = os.path.join(
        _get_file_path(
            "east_river", "batch_results", batch_folder_name, which, "*.pickle"
        )
    )

    return sorted(glob(batch_folder))


def _load_east_river_batch_item(
    model_config: ModelConfig, which: DataPeriod
) -> BatchConfigResults:
    batch_path: str = _get_file_path(
        "east_river", "batch_results", model_config, which, "batch.pickle"
    )
    with open(batch_path, "rb") as f:
        batch_res: list[dict[str, Any]] = pickle.load(f)

    hydro_sims: list[DataFrame] = [x["sim"]["hydro_sim"] for x in batch_res]
    rt_sims: list[DataFrame] = [x["sim"]["rt_sim"] for x in batch_res]

    meta_dir: str = _get_file_path("east_river", "batch_results", model_config)

    param_path: str = os.path.join(meta_dir, f"{model_config}_parameters.csv")
    hydro_obj_path: str = os.path.join(
        meta_dir, f"{model_config}_{which}_hydro_obj.csv"
    )
    rt_obj_path: str = os.path.join(meta_dir, f"{model_config}_{which}_rt_obj.csv")

    param_df: DataFrame = pd.read_csv(param_path, index_col=0)
    hydro_obj_df: DataFrame = pd.read_csv(hydro_obj_path, index_col=0)
    rt_obj_df: DataFrame = pd.read_csv(rt_obj_path, index_col=0)

    return BatchConfigResults(
        hydro_df=hydro_obj_df,
        rt_df=rt_obj_df,
        param_df=param_df,
        hydro_simulations=hydro_sims,
        rt_simulations=rt_sims,
    )


def load_east_river_batch_results() -> EastRiverBatch:
    return EastRiverBatch(
        trad_cal=_load_east_river_batch_item("traditional", "calibration"),
        trad_test=_load_east_river_batch_item("traditional", "testing"),
        lat_cal=_load_east_river_batch_item("lateral", "calibration"),
        lat_test=_load_east_river_batch_item("lateral", "testing"),
    )
