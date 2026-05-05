import os
from typing import Final, Literal
import pandas as pd
from pandas import DataFrame

# ==== Constants and types ==== #
CURRENT_DIR: Final[str] = os.path.dirname(os.path.abspath(__file__))
ColoradoSite = Literal[
    "EastRiver",
    "CoalCreek",
    "ComoCreek",
    "CopperCreek",
]
# ============================= #


def _get_file(file_name: str, *file_names: str) -> str:
    return os.path.join(CURRENT_DIR, *([file_name] + list(file_names)))


def load_site_data(site: ColoradoSite) -> DataFrame:
    file_dir: str = _get_file(site.lower())

    ptq_path: str = os.path.join(file_dir, "PTQ.txt")
    evap_path: str = os.path.join(file_dir, "EVAP.txt")

    ptq_df: DataFrame = pd.read_csv(
        ptq_path,
        sep=r"\s+",
        skiprows=1,
        index_col=0,
        parse_dates=True,
        date_format="%Y%m%d",
    )

    pet_df: DataFrame = pd.read_csv(
        evap_path,
        sep=r"\s+",
    )

    pet_df.index = ptq_df.index

    comb_df = ptq_df.merge(pet_df, left_index=True, right_index=True, how="inner")
    comb_df.rename(
        columns={
            comb_df.columns[0]: "ppt",
            comb_df.columns[1]: "temp",
            comb_df.columns[2]: "q_meas",
            comb_df.columns[3]: "pet",
        },
        inplace=True,
    )

    return comb_df[["ppt", "temp", "pet", "q_meas"]].copy()
