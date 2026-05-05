import os
from typing import Literal
import pandas as pd
from pandas import DataFrame, Series

# ==== Constants and types ==== #
CURRENT_DIR: str = os.path.dirname(os.path.abspath(__file__))
JemezPeriod = Literal["prefire", "postfire"]
JemezCatchment = Literal["LaJara", "UpperJaramillo", "HistoryGrove"]

# ============================= #


# ==== Functions ==== #
def _get_file(file_name: str, *file_names: str) -> str:
    return os.path.join(CURRENT_DIR, *file_names)


# =================== #
