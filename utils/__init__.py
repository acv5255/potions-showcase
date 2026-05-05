from typing import Final, Literal


TraditionalZoneName = Literal["snow", "surface", "shallow", "deep"]
LateralZoneNames = Literal[
    "snow_hs",
    "snow_rp",
    "surface_hs",
    "surface_rp",
    "shallow_hs",
    "shallow_rp",
    "deep_hs",
    "deep_rp",
]

FIGURE_DIRECTORY: Final[str] = (
    "/home/andrew/Documents/Research/Projects/potions-showcase/figures"
)
