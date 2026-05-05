import os
from typing import Final


# ==== Constants ==== #
CURRENT_DIR: Final[str] = os.path.dirname(__file__)
# =================== #


def get_data_dir() -> str:
    return os.path.dirname(__file__)
