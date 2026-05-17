#!/usr/bin/env python
# coding: utf-8

# # Calibrate Colorado Site

# In[1]:


import os
import sys
import pickle
import shutil
from copy import deepcopy
from datetime import datetime
import logging
import importlib
from functools import partial
import multiprocessing as mp
import numpy as np
import pandas as pd
from pandas import DataFrame, Series, Timestamp, Timedelta
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from scipy.optimize import differential_evolution, approx_fprime, line_search, minimize
import scipy.linalg as la
import data
from data import get_data_dir
from data.raw import east_river
from data.raw.east_river import hbv_data
import potions as pt
import potions.reactive_transport.common_networks as cn
import utils.calibration as cal
import warnings

warnings.filterwarnings("ignore")
os.environ["RUST_BACKTRACE"] = "full"


# ## Load data

# In[2]:


site_data = hbv_data.load_site_data("EastRiver")
all_doc_df = east_river.load_all_doc_data()
ph_data = (
    (all_doc_df.loc[all_doc_df.station == "er_phf0"]["npoc"].rename("DOC").to_frame())
    / 1000
    / 12.01
)
ph_data = ph_data.groupby(ph_data.index).mean()

# site_data = pd.read_csv("/home/andrew/Documents/Research/Projects/potions-showcase/data/modeling/inputs/east_river/input_series.csv", index_col=0, parse_dates=True)
# ph_data = site_data["DOC"].to_frame()


# In[3]:


cal_start_wy: int = 2018
cal_end_wy: int = 2021
test_start_wy: int = 2015
test_end_wy: int = 2017
num_spinup_years: int = 2
num_spinup_days = num_spinup_years * 365
spinup_timedelta: Timedelta = Timedelta(days=num_spinup_days)

cal_start_date: Timestamp = Timestamp(year=cal_start_wy-1, month=10, day=1)
cal_end_date: Timestamp = Timestamp(year=cal_end_wy, month=9, day=30)
test_start_date: Timestamp = Timestamp(test_start_wy-1, month=10, day=1)
test_end_date: Timestamp = Timestamp(year=test_end_wy, month=9, day=30)

cal_pre_df = site_data[cal_start_date:cal_end_date].copy()
cal_spinup = cal_pre_df.iloc[0:num_spinup_days].copy()
new_index = cal_spinup.index - pd.Timedelta(days=num_spinup_days)  # type: ignore
cal_spinup.index = new_index  # type: ignore
cal_spinup["q_meas"] = np.nan
cal_df = pd.concat([cal_spinup, cal_pre_df])
cal_conc_df = ph_data[cal_start_date:cal_end_date]

test_pre_df = site_data[test_start_date:test_end_date]
test_spinup = test_pre_df.iloc[0:num_spinup_days].copy()
new_index = test_spinup.index - pd.Timedelta(days=num_spinup_days)  # type: ignore
test_spinup.index = new_index  # type: ignore
test_spinup["q_meas"] = np.nan
test_df = pd.concat([test_spinup, test_pre_df])
test_conc_df = ph_data[test_start_date:test_end_date]


cal_forc: pt.ForcingData = pt.ForcingData(
    precip=cal_df["ppt"], temp=cal_df["temp"], pet=cal_df["pet"]
)
cal_q_meas: Series = cal_df["q_meas"]

test_forc: pt.ForcingData = pt.ForcingData(
    precip=test_df["ppt"], temp=test_df["temp"], pet=test_df["pet"]
)
test_q_meas: Series = test_df["q_meas"]


# ## Set up the reactive transport section

# In[4]:


# network = cn.get_simple_carbon_network()
network = cn.get_carbon_network()
const_zone_bounds: dict[str, tuple[float, float]] = dict(
    porosity=(0.5, 0.5),
    depth=(10_000, 10_000),
    passive_water_storage=(0, 0),
)

surf_zone_bounds = dict(
    porosity=(0.3, 0.6),
    depth=(500, 5_000),
    passive_water_storage=(0, 0),
    sw_threshold=(0, 1),
    sw_exp=(0.5, 3.5),
    q_10=(1.0, 5.0),
    ssa=(-3, 5),
)

shallow_zone_bounds = dict(
    porosity=(0.15, 0.45),
    depth=(500, 5_000),
    passive_water_storage=(0, 0),
    sw_threshold=(1, 1),
    sw_exp=(0.5, 2.5),
    q_10=(1.0, 1.0),
    ssa=(-3, 4),
)

deep_zone_bounds = dict(
    porosity=(0.1, 0.25),
    depth=(1_000, 10_000),
    passive_water_storage=(0, 0),
    sw_threshold=(0, 1),
    sw_exp=(0.5, 3.5),
    q_10=(1.0, 1.0),
    ssa=(-3, 4),
)

river_zone_bounds = dict(
    bed_depth=(10, 1_000),
    passive_water_storage=(1, 1_000),
    sw_threshold=(0, 1),
    sw_exp=(0.5, 2.5),
    q_10=(1.0, 5.0),
    ssa=(-3, 4),
)

hbv_min_conc_bounds: dict[str, tuple[float, float]] = dict(
    surface_soc=(-1, 2),
    surface_x=(-10, -1),
    shallow_soc=(-2, 1),
    shallow_x=(-10, -2),
    deep_soc=(-3, -1),
    deep_x=(-10, -3),
)

potions_min_conc_bounds: dict[str, tuple[float, float]] = dict(
    surface_hs_soc=(-1, 2),
    surface_hs_x=(-5, -1),
    surface_rp_soc=(-1, 1),
    surface_rp_x=(-5, -1),
    shallow_hs_soc=(-2, 0),
    shallow_hs_x=(-6, -2),
    shallow_rp_soc=(-2, 0),
    shallow_rp_x=(-6, -2),
    deep_hs_soc=(-3, -1),
    deep_hs_x=(-7, -3),
    deep_rp_soc=(-3, -1),
    deep_rp_x=(-7, -3),
)

river_min_conc_bounds: dict[str, tuple[float, float]] = {
    "SOC(s)": (0.01, 10.0),
    "X-": (1e-7, 0.1),
}

hbv_rt_param_bounds = [
    const_zone_bounds,
    surf_zone_bounds,
    shallow_zone_bounds,
    deep_zone_bounds,
    # river_zone_bounds,
    hbv_min_conc_bounds,
]
potions_rt_param_bounds = [
    const_zone_bounds,
    const_zone_bounds,
    surf_zone_bounds,
    surf_zone_bounds,
    shallow_zone_bounds,
    shallow_zone_bounds,
    deep_zone_bounds,
    deep_zone_bounds,
    # river_zone_bounds,
    potions_min_conc_bounds,
]

hbv_bounds_prefixes: list[str] = [
    "snow",
    "surface",
    "shallow",
    "deep",
    # "river",
    "mineral_concentration",
]

potions_bounds_prefixes: list[str] = [
    "snow_hs",
    "snow_rp",
    "surface_hs",
    "surface_rp",
    "shallow_hs",
    "shallow_rp",
    "deep_hs",
    "deep_rp",
    # "river",
    "mineral_concentration",
]

hbv_rt_bounds: dict[str, tuple[float, float]] = {}
for prefix, b_i in zip(hbv_bounds_prefixes, hbv_rt_param_bounds):
    new_b = {f"{prefix}.{key}": val for key, val in b_i.items()}
    hbv_rt_bounds.update(new_b)


potions_rt_bounds: dict[str, tuple[float, float]] = {}
for prefix, b_i in zip(potions_bounds_prefixes, potions_rt_param_bounds):
    new_b = {f"{prefix}.{key}": val for key, val in b_i.items()}
    potions_rt_bounds.update(new_b)

# Add the river bounds
# hbv_rt_bounds["river.SOC(s).conc"] = river_min_conc_bounds["SOC(s)"]
# hbv_rt_bounds["river.X-.conc"] = river_min_conc_bounds["X-"]
# potions_rt_bounds["river.SOC(s).conc"] = river_min_conc_bounds["SOC(s)"]
# potions_rt_bounds["river.X-.conc"] = river_min_conc_bounds["X-"]

# Complete boundaries
hbv_bounds: dict[str, tuple[float, float]] = (
    pt.HbvModel.default_parameter_ranges() | hbv_rt_bounds
)
potions_bounds: dict[str, tuple[float, float]] = (
    pt.HbvLateralModel.default_parameter_ranges() | potions_rt_bounds
)

hbv_bounds_list = list(hbv_bounds.values())
hbv_rt_bounds_list = list(hbv_rt_bounds.values())
potions_bounds_list = list(potions_bounds.values())
potions_rt_bounds_list = list(potions_rt_bounds.values())

hbv_min: np.ndarray = np.array([x[0] for x in hbv_bounds.values()])
hbv_max: np.ndarray = np.array([x[1] for x in hbv_bounds.values()])
potions_min: np.ndarray = np.array([x[0] for x in potions_bounds.values()])
potions_max: np.ndarray = np.array([x[1] for x in potions_bounds.values()])

hbv_x0 = 0.5 * (hbv_min + hbv_max)
potions_x0 = 0.5 * (potions_min + potions_max)


# In[5]:


do_speciation: bool = True

hbv_zone_configs = {
    "snow": pt.RtZoneConfiguration(do_reactions=False, do_speciation=False),
    "surface": pt.RtZoneConfiguration(do_reactions=True, do_speciation=do_speciation),
    "shallow": pt.RtZoneConfiguration(do_reactions=True, do_speciation=do_speciation),
    "deep": pt.RtZoneConfiguration(do_reactions=True, do_speciation=do_speciation),
    # "river": pt.RtZoneConfiguration(do_reactions=True, do_speciation=do_speciation),
}
potions_zone_configs = {
    "snow_hs": pt.RtZoneConfiguration(do_reactions=False, do_speciation=False),
    "snow_rp": pt.RtZoneConfiguration(do_reactions=False, do_speciation=False),
    "surface_hs": pt.RtZoneConfiguration(do_reactions=True, do_speciation=do_speciation),
    "surface_rp": pt.RtZoneConfiguration(do_reactions=True, do_speciation=do_speciation),
    "shallow_hs": pt.RtZoneConfiguration(do_reactions=True, do_speciation=do_speciation),
    "shallow_rp": pt.RtZoneConfiguration(do_reactions=True, do_speciation=do_speciation),
    "deep_hs": pt.RtZoneConfiguration(do_reactions=True, do_speciation=do_speciation),
    "deep_rp": pt.RtZoneConfiguration(do_reactions=True, do_speciation=do_speciation),
    # "river": pt.RtZoneConfiguration(do_reactions=True, do_speciation=do_speciation),
}


# ## Do some calibration

# ### Define functions for calibration

# In[6]:


hbv_precip_conc: np.ndarray = np.full(
    (1, len(cal_forc.precip), network.num_species),
    fill_value=1e-20,
    dtype=np.float64,
)

potions_precip_conc: np.ndarray = np.full(
    (2, len(cal_forc.precip), network.num_species),
    fill_value=1e-20,
    dtype=np.float64,
)


# In[7]:


hbv_config: cal.CalibrationData = {
    "conc_df": cal_conc_df,
    "forc": cal_forc,
    "model_type": pt.HbvModel,
    "network": network,
    "precip_conc": hbv_precip_conc,
    "q_meas": cal_q_meas,
    "zone_configs": hbv_zone_configs,
}

potions_config: cal.CalibrationData = {
    "conc_df": cal_conc_df,
    "forc": cal_forc,
    "model_type": pt.HbvLateralModel,
    "network": network,
    "precip_conc": potions_precip_conc,
    "q_meas": cal_q_meas,
    "zone_configs": potions_zone_configs,
}

# Test data
hbv_precip_conc_test: np.ndarray = hbv_precip_conc[:, : len(test_forc.precip), :]
potions_precip_conc_test: np.ndarray = potions_precip_conc[
    :, : len(test_forc.precip), :
]

hbv_test_config = deepcopy(hbv_config)
hbv_test_config["forc"] = test_forc
hbv_test_config["q_meas"] = test_q_meas
hbv_test_config["conc_df"] = test_conc_df
hbv_test_config["precip_conc"] = hbv_precip_conc_test

potions_test_config = deepcopy(potions_config)
potions_test_config["forc"] = test_forc
potions_test_config["q_meas"] = test_q_meas
potions_test_config["conc_df"] = test_conc_df
potions_test_config["precip_conc"] = potions_precip_conc_test

# hbv_config, hbv_test_config = hbv_test_config, hbv_config
# potions_config, potions_test_config = potions_test_config, potions_config

input_data_path = os.path.join(
    get_data_dir(),
    "modeling",
    "inputs",
    "east_river",
)


def save_inputs(data: cal.CalibrationData, file_name: str) -> None:
    file_path: str = os.path.join(input_data_path, f"{file_name}.pickle")

    with open(file_path, "wb") as f:
        pickle.dump(data, f)


save_inputs(hbv_config, "hbv_calibration")
save_inputs(hbv_test_config, "hbv_testing")
save_inputs(potions_config, "potions_calibration")
save_inputs(potions_test_config, "potions_testing")

with open(os.path.join(input_data_path, "hbv_bounds.pickle"), "wb") as f:
    pickle.dump(hbv_bounds, f)

with open(os.path.join(input_data_path, "potions_bounds.pickle"), "wb") as f:
    pickle.dump(potions_bounds, f)


# In[8]:


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(processName)s - %(message)s",
    stream=sys.stdout,  # Force output to standard out
    force=True, # Ensure configuration is applied even if notebook has a default
)
logging.info("Logger configured. Initializing Manager...")
# pool = None

de_options: cal.DeOptions = {
    "maxiter": 2,
    "polish": False,
    "popsize": 3,
    "workers": 1,
    "recombination": 0.5,
    "mutation": (0.5, 1.5),
}

model_inputs = {
    "cal_forc": cal_forc,
    "cal_q_meas": cal_q_meas,
    "test_forc": test_forc,
    "test_q_meas": test_q_meas,
    "cal_conc_df": cal_conc_df,
    "test_conc_df": test_conc_df,
}

output_dir: str = os.path.join(
    get_data_dir(),
    "modeling",
    "outputs",
    "east_river",
    "differential_evolution_outputs",
)
hbv_output_file: str = "hbv_differential_evolution_output.pickle"
potions_output_file: str = "potions_differential_evolution_output.pickle"

if not os.path.exists(output_dir):
    os.makedirs(output_dir, exist_ok=True)


# ### Run the calibration

# In[9]:


hydro_criteria = {
    "nse": 0.4,
    "log_nse": 0.4,
    "kge": 0.4,
}

with mp.Manager() as manager:
    lock = manager.Lock()
    shared_cache = manager.dict()

    hbv_full_de_output = cal.optimize_site(
        config=hbv_config, 
        bounds=hbv_bounds, 
        de_options=de_options, 
        shared_cache=shared_cache,
        lock=lock,
        hydro_criteria=hydro_criteria
    )

full_hbv_outputs = {
    "de_outputs": hbv_full_de_output,
    "config": hbv_config,
    "inputs": model_inputs,
    "bounds": hbv_bounds,
}

hbv_output_file_path: str = os.path.join(output_dir, hbv_output_file)

# if os.path.exists(hbv_output_file_path):
#     cur_time = datetime.now()
#     new_file_name = hbv_output_file_path + f".{cur_time.strftime('%Y%m%d%H%M%S')}"
#     print(f"Renaming older file {hbv_output_file_path} to {new_file_name}")
#     shutil.move(hbv_output_file_path, new_file_name)

# with open(hbv_output_file_path, "wb") as f:
#     pickle.dump(full_hbv_outputs, f)

# print(f"Saved HBV outputs to {hbv_output_file_path}")


# In[10]:


params = np.round(hbv_full_de_output["param_df"].to_numpy(), decimals=4)


# In[10]:


f_df = hbv_full_de_output["fitness"]


# In[12]:


f_df.value_counts("iteration")


# In[18]:


vals=  [x.tobytes() for x in params]
len(vals)


# In[20]:


x = vals[0]


# In[21]:


x not in vals


# In[ ]:


# potions_full_de_output = cal.optimize_site(
#     potions_config,
#     bounds=potions_bounds,
#     de_options=de_options,
#     shared_cache=shared_cache,
#     lock=lock,
#     hydro_criteria=hydro_criteria,
# )

# full_potions_outputs = {
#     "de_outputs": potions_full_de_output,
#     "config": potions_config,
#     "inputs": model_inputs,
#     "bounds": potions_bounds,
# }

# pt_output_file_path: str = os.path.join(output_dir, potions_output_file)

# if os.path.exists(pt_output_file_path):
#     cur_time = datetime.now()
#     new_file_name = pt_output_file_path + f".{cur_time.strftime('%Y%m%d%H%M%S')}"
#     print(f"Renaming older file {pt_output_file_path} to {new_file_name}")
#     shutil.move(pt_output_file_path, new_file_name)

# with open(pt_output_file_path, "wb") as f:
#     pickle.dump(full_potions_outputs, f)

# print(f"Saved potions outputs to {pt_output_file_path}")


# with open(os.path.join(output_dir, "file_completed"), "w") as f:
#     f.write("Done")

