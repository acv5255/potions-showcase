import os
from typing import Literal
import pandas as pd
from pandas import DataFrame, Series
from geopandas import GeoDataFrame  # type: ignore

# ==== Constants and types ==== #
CURRENT_DIR: str = os.path.dirname(os.path.abspath(__file__))
# ============================= #


# ==== Functions ==== #
def _get_file(file_name: str, *file_names: str) -> str:
    return os.path.join(CURRENT_DIR, file_name, *file_names)


def load_east_river_sub_basins() -> GeoDataFrame:
    file_path: str = _get_file("east_river_gis", "data", "subbasins.shp")

    return GeoDataFrame.from_file(file_path)


# =================== #
