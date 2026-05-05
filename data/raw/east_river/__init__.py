from glob import glob
import os
from typing import Final, Literal
import pandas as pd
from pandas import DataFrame

# ==== Constants and types ==== #
CURRENT_DIR: Final[str] = os.path.dirname(os.path.abspath(__file__))
METEO_PATH: Final[list[str]] = ["meteo", "data"]
StreamflowLocations = Literal[
    "Bradley",
    "Cement",
    "Copper",
    "EAQ",
    "EBC",
    "GSB",
    "Lottis",
    "NL",
    "PH",
    "Rock",
    "Rustlers",
    "TrailCreek",
    "UpperFlume",
]

STREAMFLOW_DATA_FOLDERS: Final[dict[StreamflowLocations, str]] = {
    "Bradley": "ER-BRD1",
    "Cement": "CE_CMT0",
    "Copper": "ER_CPR1",
    "EAQ": "ER-EAQ1",
    "EBC": "ER-EBC1",
    "GSB": "SR-GSB1",
    "Lottis": "LO-LOC1",
    "NL": "SR-NLA1",
    "PH": "ER-PHF0",
    "Rock": "ER-RCK1",
    "Rustlers": "ER-RUS1",
    "UpperFlume": "SG-SUF1",
    "TrailCreek": "TR-TCG1",
}
WaterChemistryAcronym = Literal["er_phf0", "coal_11", "er_ebc1", "er_cpr1", "er_iny1"]
WaterChemistryStation = Literal["Pumphouse", "CoalCreek"]
CHEMISTRY_STATION_MAP: dict[WaterChemistryAcronym, WaterChemistryStation] = {
    "er_phf0": "Pumphouse",
    "coal_11": "CoalCreek",
}
# ============================= #


def _get_file(file_name: str, *file_names: str) -> str:
    return os.path.join(CURRENT_DIR, *([file_name] + list(file_names)))


def load_monthly_pet() -> DataFrame:
    """
    Load potential evapotranspiration data for each of the
    gages in East River with units of millimeters of water per month
    """
    file_path: Final[str] = _get_file("meteo", "data", "All_sites_PET_PM.csv")

    return pd.read_csv(file_path, skiprows=[1], index_col=0)


def load_streamflow_file(file_path: str) -> DataFrame:
    try:
        with open(file_path, "r") as f:
            first_line: str = f.readline()

        num_header = int(first_line.split("_")[1].split(",")[0]) - 1

        df: DataFrame = pd.read_csv(
            file_path,
            index_col=0,
            skip_blank_lines=True,
            skiprows=num_header,
        ).dropna(how="all")

        df.index = pd.to_datetime(df.index.str[:10], format="%Y-%m-%d")

        df.rename(
            columns={"Daily_Mean_Q": "discharge_cms", "Mean_Daily_Q": "discharge_cms"},
            inplace=True,
        )

        return df
    except Exception as e:
        print(f"Failed to load file {file_path}")
        raise e


def load_streamflow_cms(site: StreamflowLocations) -> DataFrame:
    """Load streamflow for a given location"""
    folder_name: str = STREAMFLOW_DATA_FOLDERS[site]

    file_dir = _get_file(
        "streamflow_2019_2025",
        "data",
        "Stream_Discharge_Data_WY19_WY24",
        "Stream_Discharge_Data_WY19-WY24",
        folder_name,
    )

    data_file_search: str = os.path.join(file_dir, "**", "WY20*_Mean_Daily.csv")

    data_files: list[str] = glob(
        data_file_search, recursive=True
    )  # Find all of the mean daily files

    # Load each dataframe
    year_dfs: list[DataFrame] = [
        load_streamflow_file(file_path) for file_path in data_files
    ]

    out = pd.concat(year_dfs).sort_index()
    good_cols: list[str] = [c for c in out.columns if "Unnamed" not in c]
    return out[good_cols].copy()


def load_all_dic_data() -> DataFrame:
    data_dir: str = _get_file(
        "water_chemistry", "data", "dic_npoc_data_2014_2024", "dic_npoc_data"
    )

    dic_search: str = os.path.join(data_dir, "*_dic.csv")

    file_paths: list[str] = glob(dic_search, recursive=False)

    data_dfs: list[DataFrame] = []

    for fp in file_paths:
        df = pd.read_csv(fp, index_col=0, parse_dates=True)
        file_name: str = os.path.basename(fp)
        tokens = file_name.split("_")
        station_name: str = f"{tokens[0]}_{tokens[1]}"
        df["station"] = station_name
        data_dfs.append(df)

    return pd.concat(data_dfs)


def load_all_doc_data() -> DataFrame:
    data_dir: str = _get_file(
        "water_chemistry", "data", "dic_npoc_data_2014_2024", "dic_npoc_data"
    )

    dic_search: str = os.path.join(data_dir, "*_npoc.csv")

    file_paths: list[str] = glob(dic_search, recursive=False)

    data_dfs: list[DataFrame] = []

    for fp in file_paths:
        df = pd.read_csv(fp, index_col=0, parse_dates=True)
        file_name: str = os.path.basename(fp)
        tokens = file_name.split("_")
        station_name: str = f"{tokens[0]}_{tokens[1]}"
        df["station"] = station_name
        data_dfs.append(df)

    return pd.concat(data_dfs)


def load_pumphouse_discharge_cms() -> DataFrame:
    dfs: list[DataFrame] = []
    dir_1: str = _get_file("streamflow_2015_2019", "data")
    file_path_1: str = os.path.join(
        dir_1, "EastRiver_2014-08_2016-10", "PH_discharge.xlsx"
    )

    df: DataFrame = pd.read_excel(file_path_1, sheet_name="Corrected")
    sub_df: DataFrame = df[df.columns[1:3]]
    old_colnames = sub_df.columns
    new_df = sub_df.rename(
        columns={old_colnames[0]: "date", old_colnames[1]: "discharge_cms"}
    ).copy()

    dfs.append(new_df)

    file_path_2: str = os.path.join(
        dir_1,
        "EastRiver_2017-10_2018-10",
        "2018resssfadmadischargedata",
        "Pumphouse_Streamflow_Temperature_wy2018.xlsx",
    )

    df = pd.read_excel(file_path_2, sheet_name="Corrected")
    sub_df = df[df.columns[1:3]]
    old_colnames = sub_df.columns
    new_df = sub_df.rename(
        columns={old_colnames[0]: "date", old_colnames[1]: "discharge_cms"}
    ).copy()

    dfs.append(new_df)

    dir_2: str = _get_file(
        "streamflow_2019_2025",
        "data",
        "Stream_Discharge_Data_WY19_WY24",
        "Stream_Discharge_Data_WY19-WY24",
        "ER-PHF0",
    )
    q_files: list[str] = glob(os.path.join(dir_2, "**", "*Daily.csv"), recursive=True)
    for file_path in q_files:
        with open(file_path, "r") as f:
            first_line = f.readline()

        num_headers: int = int(first_line.split("_")[-1].strip().strip(","))

        df = pd.read_csv(
            file_path,
            skiprows=num_headers,
        )
        sub_df = df[df.columns[0:2]].copy()

        old_colnames = sub_df.columns

        new_df = sub_df.rename(
            columns={old_colnames[0]: "date", old_colnames[1]: "discharge_cms"}
        ).copy()

        new_df["date"] = pd.to_datetime(new_df["date"])

        dfs.append(new_df.copy())

    return pd.concat(dfs).set_index("date").sort_index().copy()


# def load_daymet_data() ->
