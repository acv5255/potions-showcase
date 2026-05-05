# %% Download PRISM meteorological data
import os
from typing import Final 
from datetime import date, timedelta
from prismdata import download_prism
from data import get_data_dir

# %% Constants 
data_dir: Final[str] = os.path.join(get_data_dir(), "raw", "east_river", "prism")
variables: Final[list[str]] = ["ppt", "tmax", "tmin"]
start_date: Final[date] = date(year=2013, month=10, day=1)
end_date: Final[date] = date(year=2024, month=9, day=30)
num_dates = (end_date - start_date).days
dates: list[date] = [start_date + timedelta(days=i) for i in range(num_dates + 1)]
date_strs: list[str] = [x.strftime("%Y%m%d") for x in dates]

# %% Define functions f
def download_date_range(start_date: date, end_date: date, var: str) -> bool:
    try:
        start_date_str: str = start_date.strftime("%Y%m%d")
        end_date_str: str = end_date.strftime("%Y%m%d")
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
        download_prism(start=start_date_str, end=end_date_str, variable=var, unzip=False, download_dir=data_dir)
        return True 
    except Exception as e:
        print(e)
        return False  

# %% Example code
ppt_success = download_date_range(start_date=start_date, end_date=end_date, var="tmin")

