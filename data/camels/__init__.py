import os
from typing import Final
import pandas as pd
from pandas import DataFrame

# ==== Constants ==== #
CURRENT_DIR: Final[str] = os.path.dirname(__file__) # The absolute path to the directory this file is in
# =================== #

# ==== Functions ==== #
def _get_file_path(file_name: str) -> str:
    """
    Get the file relative to this directory
    """
    file_path: str = os.path.join(CURRENT_DIR, file_name)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Cannot find the file at {os.path.abspath(file_path)}")
    else:
        return file_path


def load_camels_hydrology() -> DataFrame:
    """
    Load the dataframe of the camels hydrology
    """
    file_path: str = _get_file_path("combined_streamflow_meteo.csv")

    df: DataFrame = (
        pd.read_csv(
            file_path, index_col="date", parse_dates=True, dtype={"site_no": str}
        )
        .reset_index()
        .set_index(["site_no", "date"])
    )
    return df


def load_camels_catchment_attributes() -> DataFrame:
    """Load the dataframe of the camels attributes"""
    file_path: str = _get_file_path("combined_attributes.csv")

    df: DataFrame = pd.read_csv(file_path, index_col="site_no", dtype={"site_no": str})
    return df


# =================== #
