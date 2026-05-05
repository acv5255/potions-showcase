from typing import Final 
import pandas as pd
from pandas import Timestamp

# ==== HJ Andrews modeling ==== #
HJ_ANDREWS_CALIB_START: Final[Timestamp] = pd.to_datetime("2002-10-01")
HJ_ANDREWS_CALIB_END: Final[Timestamp] = pd.to_datetime("2010-09-30")
HJ_ANDREWS_TEST_START: Final[Timestamp] = pd.to_datetime("2009-10-01")
HJ_ANDREWS_TEST_END: Final[Timestamp] = pd.to_datetime("2017-09-30")
HJ_ANDREWS_NUM_SPINUP: Final[int] = 365
# ============================= #