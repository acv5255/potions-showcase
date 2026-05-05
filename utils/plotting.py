import os 
from typing import Final
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from pandas import DataFrame, Series

from utils import LateralZoneNames, TraditionalZoneName

TRADITIONAL_MODEL_COLORS: dict[TraditionalZoneName, str] = {
    "snow": "#477998",
    "surface": "#F64740",
    "shallow": "#FFB20F",
    "deep": "#76B041",
}

LATERAL_MODEL_COLORS: dict[LateralZoneNames, str] = {
    "snow_hs": "#598DB1",
    "surface_hs": "#F64740",
    "shallow_hs": "#FFB20F",
    "deep_hs": "#76B041",
    "snow_rp": "#2E4D61",
    "surface_rp": "#750906",
    "shallow_rp": "#8F6200",
    "deep_rp": "#466827",
}

Q_SIM_COLOR: Final[str] = "cornflowerblue"
Q_MEAS_SCATTER_COLOR: Final[str] = "black"


def set_rc_params() -> None:
    """Set the matplotlib RC Params"""
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["axes.spines.left"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.bottom"] = False
    plt.rcParams["axes.titlelocation"] = "left"
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["figure.titlesize"] = 18
    plt.rcParams["figure.titleweight"] = "bold"
    plt.rcParams["legend.frameon"] = False


def get_figure_dir() -> str:
    cur_dir: str = os.path.dirname(__file__)
    return os.path.abspath(os.path.join(cur_dir, "..", "figures"))


def plot_hbv_discharge_components(sim_df: DataFrame) -> tuple[Figure, Axes]:
    """
    Plot the streamflow components for an HBV-style simulation

    :param sim_df: A dataframe in the format of Potions outputs
    :type sim_df: DataFrame
    :return: The Figure and Axes objects created during the plotting
    :rtype: tuple[Figure, Axes]
    """
    set_rc_params()

    fig: Figure = plt.figure(figsize=(8, 3))
    ax: Axes = fig.gca()

    ax.plot(
        sim_df.index,
        sim_df["q_lat_surface_1"],
        color=TRADITIONAL_MODEL_COLORS["surface"],
        label="Surface",
    )

    ax.plot(
        sim_df.index,
        sim_df["q_lat_shallow_2"],
        color=TRADITIONAL_MODEL_COLORS["shallow"],
        label="Shallow",
    )

    ax.plot(
        sim_df.index,
        sim_df["q_lat_deep_3"],
        color=TRADITIONAL_MODEL_COLORS["deep"],
        label="Deep",
    )

    ax.plot(
        sim_df.index,
        sim_df["sim_streamflow_mmd"],
        color=Q_SIM_COLOR,
        label="Q (sim)",
    )

    ax.scatter(
        sim_df.index,
        sim_df["meas_streamflow_mmd"],
        color=Q_MEAS_SCATTER_COLOR,
        s=3,
        label="Q (obs)",
        zorder=10,
    )

    ax.legend()
    ax.set_ylabel("Water flux (mm/d)")
    ax.set_title("Discharge components for HBV model")
    ax.set_xlim(sim_df.index.min(), sim_df.index.max())
    max_y_val: float = max(
        sim_df["sim_streamflow_mmd"].max(), sim_df["meas_streamflow_mmd"].max()
    )
    ax.set_ylim(0, 1.5 * max_y_val)

    return fig, ax


def plot_hbv_storages(sim_df: DataFrame) -> tuple[Figure, Axes]:
    """
    Plot the storages for each zone of a Potions-style simulation

    :param sim_df: A dataframe in the format of Potions outputs
    :type sim_df: DataFrame
    :return: The Figure and Axes objects created during the plotting
    :rtype: tuple[Figure, Axes]
    """
    set_rc_params()

    fig: Figure = plt.figure(figsize=(8, 3))
    ax: Axes = fig.gca()

    ax.plot(
        sim_df.index,
        sim_df["s_snow_0"],
        color=TRADITIONAL_MODEL_COLORS["snow"],
        label="Snow",
    )
    ax.plot(
        sim_df.index,
        sim_df["s_surface_1"],
        color=TRADITIONAL_MODEL_COLORS["surface"],
        label="Surface",
    )
    ax.plot(
        sim_df.index,
        sim_df["s_shallow_2"],
        color=TRADITIONAL_MODEL_COLORS["shallow"],
        label="Shallow",
    )
    ax.plot(
        sim_df.index,
        sim_df["s_deep_3"],
        color=TRADITIONAL_MODEL_COLORS["deep"],
        label="Deep",
    )

    ax2 = ax.twinx()
    ax2.scatter(
        sim_df.index,
        sim_df["meas_streamflow_mmd"],
        color=Q_MEAS_SCATTER_COLOR,
        s=3,
        label="Q (obs)",
        zorder=10,
    )

    ax.legend()
    ax.set_ylabel("Water storage (mm)")
    ax2.set_ylabel("Discharge (mm/d)")
    ax.set_title("Water storage for Potions model")
    ax.set_xlim(sim_df.index.min(), sim_df.index.max())
    ax.set_ylim(0, 1.25 * sim_df["s_surface_1"].max())
    ax2.set_ylim(0, 1.25 * sim_df["meas_streamflow_mmd"].max())

    return fig, ax


def plot_potions_discharge_components(sim_df: DataFrame) -> tuple[Figure, Axes]:
    """
    Plot the storages for each zone of a Potions-style simulation

    :param sim_df: A dataframe in the format of Potions outputs
    :type sim_df: DataFrame
    :return: The Figure and Axes objects created during the plotting
    :rtype: tuple[Figure, Axes]
    """
    set_rc_params()

    fig: Figure = plt.figure(figsize=(8, 3))
    ax: Axes = fig.gca()

    # Hillslope zone
    ax.plot(
        sim_df.index,
        sim_df["q_lat_soil_hs_2"],
        color=LATERAL_MODEL_COLORS["surface_hs"],
        label="Surface (HS)",
    )
    ax.plot(
        sim_df.index,
        sim_df["q_lat_shallow_hs_4"],
        color=LATERAL_MODEL_COLORS["shallow_hs"],
        label="Shallow (HS)",
    )
    ax.plot(
        sim_df.index,
        sim_df["q_lat_deep_hs_6"],
        color=LATERAL_MODEL_COLORS["deep_hs"],
        label="Deep (HS)",
    )

    # Riparian zone
    ax.plot(
        sim_df.index,
        sim_df["q_lat_soil_rp_3"],
        color=LATERAL_MODEL_COLORS["surface_rp"],
        label="Surface (RP)",
    )
    ax.plot(
        sim_df.index,
        sim_df["q_lat_shallow_rp_5"],
        color=LATERAL_MODEL_COLORS["shallow_rp"],
        label="Shallow (RP)",
    )
    ax.plot(
        sim_df.index,
        sim_df["q_lat_deep_rp_7"],
        color=LATERAL_MODEL_COLORS["deep_rp"],
        label="Deep (RP)",
    )

    ax.scatter(
        sim_df.index,
        sim_df["meas_streamflow_mmd"],
        color=Q_MEAS_SCATTER_COLOR,
        s=3,
        label="Q (obs)",
        zorder=10,
    )

    ax.legend()
    ax.set_ylabel("Water Flux (mm/d)")
    ax.set_title("Discharge components for Potions model")
    ax.set_xlim(sim_df.index.min(), sim_df.index.max())
    max_y_val: float = max(
        sim_df["meas_streamflow_mmd"].max(), sim_df["sim_streamflow_mmd"].max()
    )
    ax.set_ylim(0, 1.25 * max_y_val)

    return fig, ax


def plot_potions_storages(sim_df: DataFrame) -> tuple[Figure, Axes]:
    """
    Plot the storages for each zone of a Potions-style simulation

    :param sim_df: A dataframe in the format of Potions outputs
    :type sim_df: DataFrame
    :return: The Figure and Axes objects created during the plotting
    :rtype: tuple[Figure, Axes]
    """
    set_rc_params()

    fig: Figure = plt.figure(figsize=(8, 3))
    ax: Axes = fig.gca()

    ax.plot(
        sim_df.index,
        sim_df["s_snow_hs_0"],
        color=LATERAL_MODEL_COLORS["snow_hs"],
        label="Snow (HS)",
    )
    ax.plot(
        sim_df.index,
        sim_df["s_soil_hs_2"],
        color=LATERAL_MODEL_COLORS["surface_hs"],
        label="Surface (HS)",
    )
    ax.plot(
        sim_df.index,
        sim_df["s_shallow_hs_4"],
        color=LATERAL_MODEL_COLORS["shallow_hs"],
        label="Shallow (HS)",
    )
    ax.plot(
        sim_df.index,
        sim_df["s_deep_hs_6"],
        color=LATERAL_MODEL_COLORS["deep_hs"],
        label="Deep (HS)",
    )
    ax.plot(
        sim_df.index,
        sim_df["s_snow_rp_1"],
        color=LATERAL_MODEL_COLORS["snow_rp"],
        label="Snow (RP)",
    )
    ax.plot(
        sim_df.index,
        sim_df["s_soil_rp_3"],
        color=LATERAL_MODEL_COLORS["surface_rp"],
        label="Surface (RP)",
    )
    ax.plot(
        sim_df.index,
        sim_df["s_shallow_rp_5"],
        color=LATERAL_MODEL_COLORS["shallow_rp"],
        label="Shallow (RP)",
    )
    ax.plot(
        sim_df.index,
        sim_df["s_deep_rp_7"],
        color=LATERAL_MODEL_COLORS["deep_rp"],
        label="Deep (RP)",
    )

    ax2 = ax.twinx()
    ax2.scatter(
        sim_df.index,
        sim_df["meas_streamflow_mmd"],
        color=Q_MEAS_SCATTER_COLOR,
        s=3,
        label="Q (obs)",
        zorder=10,
    )

    ax.legend()
    ax.set_ylabel("Water storage (mm)")
    ax2.set_ylabel("Discharge (mm/d)")
    ax.set_title("Water storage for Potions model")
    ax.set_xlim(sim_df.index.min(), sim_df.index.max())
    max_y_val: float = max(sim_df["s_soil_hs_2"].max(), sim_df["s_soil_rp_3"].max())
    ax.set_ylim(0, 1.25 * max_y_val)
    ax2.set_ylim(0, 1.25 * sim_df["meas_streamflow_mmd"].max())

    return fig, ax
