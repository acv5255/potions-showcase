from dataclasses import dataclass
import os
from typing import Final, Literal, TypedDict
import pickle
from emcee import EnsembleSampler, State  # type: ignore
from pandas import DataFrame, Series
import pandas as pd
import potions as pt

from utils.calibration import CalibrationData


# ==== Types ==== #
class SiteData(TypedDict):
    forcing: pt.ForcingData
    meas_streamflow: Series


# =============== #

# ==== Constants ==== #
CURRENT_DIR: Final[str] = os.path.dirname(__file__)
# =================== #


def _get_file_path(*path_strings: str) -> str:
    """Get the path to a file in this directory"""
    return os.path.join(CURRENT_DIR, *path_strings)


@dataclass
class EastRiverData:
    hbv: CalibrationData
    potions: CalibrationData


@dataclass
class EastRiverBounds:
    hbv: dict[str, tuple[float, float]]
    potions: dict[str, tuple[float, float]]

def load_input_series() -> DataFrame:
    file_path: str = _get_file_path("east_river", "input_series.csv")

    return pd.read_csv(file_path, index_col=0, parse_dates=True)


def load_east_river_data(
    which: Literal["calibration", "testing"] = "calibration",
) -> EastRiverData:

    hbv_path: str = _get_file_path("east_river", f"hbv_{which}.pickle")
    potions_path: str = _get_file_path("east_river", f"potions_{which}.pickle")

    with open(hbv_path, "rb") as f:
        hbv_data: CalibrationData = pickle.load(f)

    with open(potions_path, "rb") as f:
        potions_data: CalibrationData = pickle.load(f)

    return EastRiverData(hbv_data, potions_data)


def load_east_river_bounds() -> EastRiverBounds:
    hbv_path: str = _get_file_path("east_river", "hbv_bounds.pickle")
    potions_path: str = _get_file_path("east_river", "potions_bounds.pickle")

    with open(hbv_path, "rb") as f:
        hbv_data: dict[str, tuple[float, float]] = pickle.load(f)

    with open(potions_path, "rb") as f:
        potions_data: dict[str, tuple[float, float]] = pickle.load(f)

    return EastRiverBounds(hbv_data, potions_data)
