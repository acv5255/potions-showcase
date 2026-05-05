import os
import pickle
from typing import Final
from pandas import DataFrame, Series
import potions as pt  # type: ignore


# ==== Types ==== #


# =============== #

# ==== Constants ==== #
CURRENT_DIR: Final[str] = os.path.dirname(__file__)
# =================== #


# ==== Functions ==== #
def _get_file_path(file_name: str) -> str:
    """Get the path to a file in this directory"""
    return os.path.join(CURRENT_DIR, file_name)


def load_camels_train_inputs() -> dict[str, tuple[pt.ForcingData, Series]]:
    """Load the training inputs"""
    with open(_get_file_path("inputs/camels_train_inputs.pickle"), "rb") as f:
        return pickle.load(f)  # type: ignore


def load_camels_val_inputs() -> dict[str, tuple[pt.ForcingData, Series]]:
    """Load the validation inputs"""
    with open(_get_file_path("inputs/camels_train_inputs.pickle"), "rb") as f:
        return pickle.load(f)  # type: ignore


def load_camels_test_inputs() -> dict[str, tuple[pt.ForcingData, Series]]:
    """Load the testing inputs"""
    with open(_get_file_path("inputs/camels_train_inputs.pickle"), "rb") as f:
        return pickle.load(f)  # type: ignore


# =================== #
