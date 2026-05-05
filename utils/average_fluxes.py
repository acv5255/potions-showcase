from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional, TypedDict
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.patches import Polygon, FancyArrowPatch, ArrowStyle
from pandas import Series


# ==== Constants ==== #
Direction = Literal["up", "down", "left", "right"]
Season = Literal["all", "winter", "spring", "summer", "fall"]
SEASON_LIST: list[Season] = ["all", "winter", "spring", "summer", "fall"]


class SeasonalAverages(TypedDict):
    all: float
    spring: float
    summer: float
    fall: float
    winter: float


flux_dir_map: dict[str, Direction] = {
    "q_lat": "right",
    "q_vert": "down",
    "q_vap": "up",
    "lat_mass": "right",
    "vert_mass": "down",
}

# =================== #


@dataclass
class Box:
    """
    Represents a single rectangular zone defined by its four corner vertices.
    Used to model lateral heterogeneity in vertical layers of a catchment.

    Attributes:
        lower_left: Bottom-left corner coordinates (x, y).
        lower_right: Bottom-right corner coordinates (x, y).
        upper_left: Top-left corner coordinates (x, y).
        upper_right: Top-right corner coordinates (x, y).
    """

    lower_left: tuple[float, float]
    lower_right: tuple[float, float]
    upper_left: tuple[float, float]
    upper_right: tuple[float, float]

    def xs(self) -> list[float]:
        """
        Returns the x-coordinates of all four corners in order.
        Order: lower_left_x, lower_right_x, upper_left_x, upper_right_x.
        """
        return [
            self.lower_left[0],
            self.lower_right[0],
            self.upper_left[0],
            self.upper_right[0],
        ]

    def ys(self) -> list[float]:
        return [
            self.lower_left[1],
            self.lower_right[1],
            self.upper_left[1],
            self.upper_right[1],
        ]

    def to_points(self) -> list[tuple[float, float]]:
        return [self.lower_left, self.lower_right, self.upper_right, self.upper_left]

    def scale(self, riv_height: float) -> Box:
        """
        Scales the box such that:
        - The top-right corner converges to 'riv_height'.
        - The bottom-right corner converges to 0.
        - The left side (top and bottom corners) retains its original Y-coordinates.

        This creates a linear interpolation between the original left-side heights
        and the new right-side heights (riv_height / 0).

        Args:
            riv_height: The target height for the top-right corner.
                        The bottom-right corner is fixed at y=0.

        Returns:
            A new Box with adjusted coordinates.
        """

        # Extract original X coordinates
        x_left: float = self.lower_left[0]
        x_right: float = self.lower_right[0]
        y_lower: float = self.lower_left[1]
        y_upper: float = self.upper_left[1]

        f_l: float = x_left * riv_height + (1 - x_left)
        f_r: float = x_right * riv_height + (1 - x_right)

        # Construct the new Box using these four points
        return Box(
            lower_left=(x_left, y_lower * f_l),
            lower_right=(x_right, y_lower * f_r),
            upper_left=(x_left, y_upper * f_l),
            upper_right=(x_right, y_upper * f_r),
        )

    def left_midpoint(self) -> tuple[float, float]:
        return self.lower_left[0], 0.5 * (self.lower_left[1] + self.upper_left[1])

    def right_midpoint(self) -> tuple[float, float]:
        return self.lower_right[0], 0.5 * (self.lower_right[1] + self.upper_right[1])

    def bottom_midpoint(self) -> tuple[float, float]:
        return 0.5 * (self.lower_left[0] + self.lower_right[0]), 0.5 * (
            self.lower_left[1] + self.lower_right[1]
        )

    def top_midpoint(self) -> tuple[float, float]:
        return 0.5 * (self.upper_left[0] + self.upper_right[0]), 0.5 * (
            self.upper_left[1] + self.upper_right[1]
        )

    def draw_arrow(
        self: Box,
        direction: Literal["up", "down", "left", "right"],
        scale: float,
        ax: Axes,
        cmap_name: str = "Blues",
        text: str = "",
    ) -> FancyArrowPatch:
        """
        Draws an arrow pointing outward from a specific side of the box.

        Args:
            self: The Box object defining the boundaries and midpoint of the starting point.
            direction: One of 'up', 'down', 'left', or 'right' indicating which
                       edge the arrow originates from and the direction it points.
            scale: A float between 0.0 (smallest) and 1.0 (largest). The actual
                   length is calculated as a fraction of the box's height/width.
            axes_axes: The Matplotlib Axes object onto which to add the arrow patch.

        Returns:
            The created FancyArrowPatch instance, though it should typically be returned
            for inspection or if further modification is needed before adding to axes.

        Note:
            The function modifies the provided Axes object by adding the patch.
        """

        # Determine start (midpoint of edge) and end coordinates based on direction
        dx: float = 0.0
        dy: float = 0.0

        # Define offset magnitude based on scale and box dimension
        max_len: float = 0.15
        min_len: float = 0.1

        arrow_length: float = min_len * (1 - scale) + max_len * scale

        cmap: Colormap = plt.get_cmap(cmap_name)

        color = cmap(scale)

        # Refined Dynamic Calculation Block
        x_start: float
        y_start: float
        x_text: float
        y_text: float
        if direction == "left":
            dx = -arrow_length
            x_start, y_start = self.left_midpoint()
            x_start += 0.5 * dx
            x_text = x_start - dx
            y_text = y_start

        elif direction == "right":
            dx = arrow_length
            x_start, y_start = self.right_midpoint()
            x_start -= 0.5 * dx
            x_text = x_start - 0.3 * abs(dx)
            y_text = y_start

        elif direction == "up":
            dy = arrow_length
            x_start, y_start = self.top_midpoint()
            y_start -= 0.5 * dy
            x_text = x_start + 0.075
            y_text = y_start + 0.075

        elif direction == "down":
            dy = -arrow_length
            x_start, y_start = self.bottom_midpoint()
            y_start -= 0.5 * dy
            x_text = x_start
            y_text = y_start + 0.03

        else:
            raise ValueError(f"Don't know direction {direction}")

        # Create the arrow style
        min_length: float = 5.0
        max_length: float = 10.0
        aspect: float = 0.25
        head_dim: float = min_length * (1 - scale) + max_length * scale
        tail_dim: float = 2.5 + 2.5 * scale

        arrow_style: ArrowStyle = ArrowStyle(
            "simple",
            head_length=head_dim,
            head_width=head_dim,
            tail_width=tail_dim,
        )  # type: ignore

        arrow_patch = FancyArrowPatch(
            posA=(x_start, y_start),
            posB=(x_start + dx, y_start + dy),
            arrowstyle=arrow_style,
            facecolor=color,
            edgecolor="black",
            lw=1.0,
        )

        # Add to the axes
        ax.add_patch(arrow_patch)
        ax.text(x_text, y_text, s=text, ha="center", va="center")

        return arrow_patch


def get_averages(
    fluxes: dict[str, dict[str, Series]],
) -> dict[str, dict[str, SeasonalAverages]]:
    avg: dict[str, dict[str, SeasonalAverages]] = {}

    for zone_name, zone_data in fluxes.items():
        zone_avg: dict[str, SeasonalAverages] = {}
        for flux_name, flux_data in zone_data.items():
            all_val: float = flux_data.mean()
            winter_val: float = flux_data.loc[flux_data.index.month.isin((12, 1, 2))].mean()  # type: ignore
            spring_val: float = flux_data.loc[flux_data.index.month.isin((3, 4, 5))].mean()  # type: ignore
            summer_val: float = flux_data.loc[flux_data.index.month.isin((6, 7, 8))].mean()  # type: ignore
            fall_val: float = flux_data.loc[flux_data.index.month.isin((9, 10, 11))].mean()  # type: ignore
            zone_avg[flux_name] = {
                "all": all_val,
                "fall": fall_val,
                "spring": spring_val,
                "summer": summer_val,
                "winter": winter_val,
            }

        avg[zone_name] = zone_avg

    return avg


def select_season(
    avgs: dict[str, dict[str, SeasonalAverages]],
    season: Literal["all", "winter", "spring", "summer", "fall"],
) -> dict[str, dict[str, float]]:
    seasonal: dict[str, dict[str, float]] = {}
    for zone_name, zone_data in avgs.items():
        season_flux: dict[str, float] = {}
        for flux_name, seas in zone_data.items():
            season_flux[flux_name] = seas[season]
        seasonal[zone_name] = season_flux

    return seasonal


def _flatten(x: dict[str, dict[str, float]]) -> list[float]:
    return sum((list(y.values()) for y in x.values()), start=[])


def generate_layer_boxes(
    zone_counts_per_layer: list[int], zone_widths: list[list[float]]
) -> list[list[Box]]:
    """
    Generates a grid of Box objects representing vertical layers with lateral zones.

    Each index in `zone_counts_per_layer` corresponds to a layer depth, specifying
    the number of horizontal sub-zones for that layer. Layers are stacked downwards,
    and boxes within each layer divide the width equally based on the count.

    Args:
        zone_counts_per_layer: List where index i defines the lateral subdivision count
            for layer i (count=0 skips the layer).
        total_depth: Total vertical height to distribute across all non-zero layers.

    Returns:
        A nested list of Box instances, where each inner list contains the boxes for one layer.
    """

    num_layers: int = len(zone_counts_per_layer)
    if num_layers == 0:
        return []

    # Equal distribution of depth among active layers
    ys: np.ndarray = np.linspace(1, 0, num_layers + 1)

    generated_boxes: list[list[Box]] = []

    i: int
    for i, (num_zones, layer_props) in enumerate(
        zip(zone_counts_per_layer, zone_widths)
    ):
        if num_zones == 0:
            continue

        layer: list[Box] = []
        upper_y: float = ys[i]
        lower_y: float = ys[i + 1]

        # Subdivide the width of this layer
        props: np.ndarray = np.array([0] + layer_props)
        xs: np.ndarray = np.cumsum(props)

        for i in range(num_zones):
            left_x: float = xs[i]
            right_x: float = xs[i + 1]

            box = Box(
                lower_left=(left_x, lower_y),
                lower_right=(right_x, lower_y),
                upper_left=(left_x, upper_y),
                upper_right=(right_x, upper_y),
            )
            layer.append(box)

        generated_boxes.append(layer)

    return generated_boxes


def scale_boxes(boxes: list[list[Box]], riv_height: float) -> list[list[Box]]:
    new_boxes: list[list[Box]] = []
    for layer in boxes:
        new_layer = [x.scale(riv_height=riv_height) for x in layer]
        new_boxes.append(new_layer)

    return new_boxes


def plot_boxes(
    boxes: list[list[Box]], ax: Optional[Axes] = None
) -> tuple[Figure, Axes]:
    """
    Plots all boxes on a single matplotlib figure and returns the figure and axes.

    Args:
        boxes: A nested list where each inner list contains Box objects for one layer.

    Returns:
        A tuple containing the created matplotlib Figure and Axes objects.

    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig: Figure = ax.figure  # type: ignore

    ax.spines[:].set_visible(False)

    # Ensure aspect ratio is equal so boxes aren't distorted
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)

    for layer_boxes in boxes:
        for box in layer_boxes:
            rect = Polygon(
                xy=box.to_points(),
                closed=True,
                linewidth=1.0,
                edgecolor="black",
                facecolor="none",
            )
            ax.add_patch(rect)

    return fig, ax


@dataclass
class PlotData:
    fig: Figure
    ax: Axes
    x_min: float
    x_max: float


def plot_averages(
    flux: dict[str, dict[str, SeasonalAverages]],
    layers: list[int],
    prop: float = 1.0,
    season: Literal["all", "winter", "spring", "summer", "fall"] = "all",
    which: Literal["q", "doc"] = "q",
    norm_to_season: bool = True,
    include_text: bool = True,
    ax: Optional[Axes] = None,
) -> PlotData:
    # Create the boxes
    props: list[list[float]] = []
    for layer in layers:
        if layer == 1:
            props.append([prop])
        elif layer == 2:
            props.append([prop, 1 - prop])
        else:
            raise ValueError(f"Don't know how to deal with layer of size {layer}")

    zones: list[str] = list(flux.keys())
    cmap = "Blues" if which == "q" else "Oranges"

    boxes = generate_layer_boxes(layers, props)
    scaled_boxes = scale_boxes(boxes, 0.5)
    linear_boxes: list[Box] = sum(scaled_boxes, start=[])
    season_fluxes = select_season(flux, season=season)
    all_fluxes_list: list[float] = _flatten(season_fluxes)
    x_min: float = 0
    x_max: float
    if norm_to_season:
        x_max = max(all_fluxes_list)
    else:
        all_fluxes: list[list[float]] = [
            _flatten(select_season(flux, season=s)) for s in SEASON_LIST
        ]

        all_fluxes_flattened = sum(all_fluxes, start=[])

        x_max = max(all_fluxes_flattened)

    def scale_q_val(mean_val: float) -> float:
        return (mean_val - x_min) / (x_max - x_min)

    # Create the figure
    fig, ax = plot_boxes(scaled_boxes, ax=ax)

    for zone_name, box in zip(zones, linear_boxes):
        zone_fluxes: dict[str, float] = season_fluxes[zone_name]
        unit: str = "mm/d" if which == "q" else "mmol/d"

        fluxes: list[str] = (
            ["q_lat", "q_vert", "q_vap"] if which == "q" else ["lat_mass", "vert_mass"]
        )

        for flux_name in fluxes:
            f_i = zone_fluxes[flux_name]

            if f_i > 1e-20:
                lat_text: str = f"{f_i:.1e}\n({unit})" if include_text else ""
                box.draw_arrow(
                    flux_dir_map[flux_name],
                    scale=scale_q_val(f_i),
                    text=lat_text,
                    ax=ax,
                    cmap_name=cmap,
                )

    ax.set_xlim(-0.01, 1.075)
    ax.set_ylim(-0.01, 1.01)

    return PlotData(fig, ax, x_min=x_min, x_max=x_max)
