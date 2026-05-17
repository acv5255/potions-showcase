import os
from datetime import datetime
from functools import partial
import gc
from multiprocessing import Pool
import operator
from typing import Any, Callable, Optional, TypedDict
import pandas as pd
from scipy.optimize import OptimizeResult, minimize, differential_evolution, root_scalar  # type: ignore
import numpy as np
from pandas import DataFrame, Series
import potions as pt
from data import get_data_dir

_best_val = None
_lock = None
__parameters: list[np.ndarray]
__obj_vals: list[np.ndarray]
__iteration: int
__start_time: datetime

OBJECTIVE_COMPARISONS: dict[str, Callable[[float, float], bool]] = {
    "kge": operator.gt,
    "log_kge": operator.gt,
    "nse": operator.gt,
    "log_nse": operator.gt,
    "bias": lambda x, y: abs(x) < y,
}


import numpy as np
from multiprocessing import Manager
from functools import partial

class CalibrationData(TypedDict):
    network: pt.ReactionNetwork
    zone_configs: dict[str, pt.RtZoneConfiguration]
    forc: pt.ForcingData
    precip_conc: np.ndarray
    q_meas: Series
    conc_df: DataFrame
    model_type: type[pt.Model]


def arr_to_model(
    arr: np.ndarray, config: CalibrationData, natural_scales: bool = True
) -> tuple[pt.Model, np.ndarray]:
    arr = arr.copy()
    num_zones: int = config["model_type"].get_num_zones()
    has_exchange: bool = config["network"].has_exchange
    num_react_zones: int = sum(
        True for val in config["zone_configs"].values() if val.do_reactions
    )
    num_spec_zones: int = sum(
        True for val in config["zone_configs"].values() if val.do_speciation
    )
    num_init_states: int = (
        config["network"].num_minerals * num_react_zones + num_spec_zones * has_exchange
    )

    model_params: np.ndarray = arr[:-num_init_states]
    min_conc_params: np.ndarray = arr[-num_init_states:]

    mod: pt.Model = config["model_type"].from_array(
        model_params,
        network=config["network"],
        config=config["zone_configs"],
        natural_scales=natural_scales,
    )

    return mod, min_conc_params


def hydro_arr_to_model(
    arr: np.ndarray, config: CalibrationData, natural_scales: bool = True
) -> pt.Model:
    arr = arr.copy()
    mod: pt.Model = config["model_type"].hydro_from_array(
        arr,
    )  # type: ignore

    return mod


def arr_to_results(
    arr: np.ndarray,
    config: CalibrationData,
    hydro_criteria: Optional[
        dict[str, float]
    ] = None,  # Optional criteria for the model
    init_aq_conc: float = 1e-3,
    verbose: bool = False,
) -> pt.ModelResults:
    model: pt.Model
    conc_params: np.ndarray
    model, conc_params = arr_to_model(arr, config)

    num_min: int = config["network"].num_minerals
    conc_params_original = conc_params.copy()

    mean_doc: float = config["conc_df"][
        "DOC"
    ].mean()  # Initialize each zone with the mean concentration

    # Construct the initial state
    init_state: dict[str, pt.ChemicalState] = dict()
    for zone_name, zone_config in config["zone_configs"].items():
        init_i: pt.ChemicalState = pt.ChemicalState()

        for prim_name in config["network"].primary_names:
            if prim_name == "DOC":
                init_i.primary[prim_name] = mean_doc
            else:
                init_i.primary[prim_name] = init_aq_conc

        for sec_name in config["network"].secondary_names:
            init_i.primary[sec_name] = init_aq_conc

        if zone_config.do_reactions:
            mins_i: np.ndarray = conc_params[:num_min]
            conc_params = conc_params[num_min:]
            if len(mins_i) != num_min:
                raise ValueError(
                    f"Error when constructing initial conditions from parameter array {conc_params_original}"
                )
            for min_name, log_min_conc_i in zip(
                config["network"].mineral_names, mins_i
            ):
                init_i.mineral[min_name] = 10**log_min_conc_i

        if zone_config.do_speciation and config["network"].has_exchange:
            log_tot_exchange_sites: float
            log_tot_exchange_sites, conc_params = conc_params[0], conc_params[1:]
            tot_exchange_sites: float = 10**log_tot_exchange_sites
            k_eq: float = 10 ** (config["network"].exchange_species[0].log10_k_eq)

            # Need to do a small rootfinding step when initializing the concentrations
            def residual(x_conc: float) -> float:
                return k_eq * (tot_exchange_sites - x_conc) - x_conc * mean_doc

            x_init: float = root_scalar(residual, x0=1e-5).root
            xdoc_init: float = tot_exchange_sites - x_init

            init_i.exchange["X-"] = x_init
            init_i.exchange["XDOC"] = xdoc_init

        init_state[zone_name] = init_i

    # ==== Run the hydrological model ==== #
    hydro_res: pt.HydroModelResults = model.run_hydro_model(
        forc=config["forc"], meas_streamflow=config["q_meas"]
    )

    hydro_obj: dict[str, float] = hydro_res.objective_functions.to_dict()  # type: ignore

    if hydro_criteria:
        for key, meas_val in hydro_criteria.items():
            if not OBJECTIVE_COMPARISONS[key](hydro_obj[key], meas_val):
                return hydro_res  # type: ignore

    # ==================================== #

    # ==== Run the reactive transport model ==== #
    model_res = model.run_both_models(
        forc=config["forc"],
        precip_conc=config["precip_conc"],
        init_conc=init_state,
        meas_streamflow=config["q_meas"],
        meas_river_conc=config["conc_df"],
        verbose=verbose,
    )
    gc.collect()

    return model_res
    # ========================================== #


def hydro_arr_to_results(
    arr: np.ndarray, config: CalibrationData
) -> pt.HydroModelResults:
    mod: pt.Model = hydro_arr_to_model(arr, config)

    hydro_res = mod.run_hydro_model(
        forc=config["forc"], meas_streamflow=config["q_meas"]
    )

    return hydro_res


class BatchItem(TypedDict):
    hydro_obj: Series
    hydro_sim: DataFrame
    rt_obj: DataFrame
    rt_sim: DataFrame


def batch_function(
    arr: np.ndarray,
    config: CalibrationData,
    hydro_criteria: Optional[dict[str, float]] = None,
) -> Optional[BatchItem]:
    try:
        model_res: pt.ModelResults | pt.HydroModelResults = arr_to_results(
            arr, config, hydro_criteria=hydro_criteria
        )
    except pt.WaterVolumeError:
        return None

    if isinstance(model_res, pt.HydroModelResults):
        return None
    elif isinstance(model_res, pt.ModelResults):
        return {
            "hydro_obj": model_res.hydro.objective_functions,
            "hydro_sim": model_res.hydro.simulation,
            "rt_obj": model_res.reactive_transport.objective_functions,  # type: ignore
            "rt_sim": model_res.reactive_transport.simulation,
        }
    else:
        raise ValueError(f"Unknown type: {type(model_res)}")


def hydro_minimize_func(
    arr: np.ndarray, config: CalibrationData, natural_scales: bool = True
) -> float:
    try:
        mod: pt.Model = config["model_type"].hydro_from_array(arr)  # type: ignore

        mod_res: pt.HydroModelResults = mod.run_hydro_model(
            forc=config["forc"], meas_streamflow=config["q_meas"]
        )

        q_sim: Series = mod_res.simulation["sim_streamflow_mmd"]
        q_meas: Series = mod_res.simulation["meas_streamflow_mmd"]

        numer: float = (q_meas * (q_sim - q_meas).pow(2)).sum()
        denom: float = (q_meas * (q_meas - q_meas.mean()).pow(2)).sum()

        q_nse: float = 1 - mod_res["hydro_obj_funcs"]["nse"]  # type: ignore
        q_log_nse: float = 1 - mod_res["hydro_obj_funcs"]["log_nse"]  # type: ignore
        q_kge: float = 1 - mod_res["hydro_obj_funcs"]["kge"]  # type: ignore
        q_log_kge: float = 1 - mod_res["hydro_obj_funcs"]["log_kge"]  # type: ignore
        q_val: float = q_nse**2 + q_kge**2 + q_log_kge**2 + q_log_nse**2

        return q_val
    except Exception as e:
        # print(e)
        # return np.inf
        raise e


def minimize_func(
    arr: np.ndarray,
    config: CalibrationData,
    hydro_criteria: Optional[dict[str, float]] = None,
) -> float:
    try:
        mod_res: pt.ModelResults | pt.HydroModelResults = arr_to_results(
            arr, config, hydro_criteria=hydro_criteria
        )

        q_nse: float
        q_log_nse: float
        q_kge: float

        if isinstance(mod_res, pt.ModelResults):
            q_nse = 1 - mod_res.hydro.objective_functions["nse"]
            q_log_nse = 1 - mod_res.hydro.objective_functions["log_nse"]
            q_kge = 1 - mod_res.hydro.objective_functions["kge"]
            # q_log_kge: float = 1 - mod_res["hydro_obj_funcs"]["log_kge"]
        elif isinstance(mod_res, pt.HydroModelResults):
            q_nse = 1 - mod_res.objective_functions["nse"]
            q_log_nse = 1 - mod_res.objective_functions["log_nse"]
            q_kge = 1 - mod_res.objective_functions["kge"]
            # q_log_kge: float = 1 - mod_res["hydro_obj_funcs"]["log_kge"]
        else:
            raise TypeError(f"Unknown type of `mod_res`: {type(mod_res)}")

        doc_nse: float = 1000
        doc_log_nse: float = 1000
        doc_kge: float = 1000

        if isinstance(mod_res, pt.ModelResults):
            doc_nse = (
                1 - mod_res.reactive_transport.objective_functions["nse"]["DOC"]  # type: ignore
            )
            doc_log_nse = (
                1 - mod_res.reactive_transport.objective_functions["log_nse"]["DOC"]  # type: ignore
            )
            doc_kge = 1 - mod_res.reactive_transport.objective_functions["kge"]["DOC"]  # type: ignore

        obj_val: float = (
            q_nse**2
            + q_kge**2
            + q_log_nse**2
            + doc_nse**2
            + doc_kge**2
            + doc_log_nse**2
        )

        return obj_val
    except pt.RtNumericalError:
        # print("got RT Numerical error")
        # global rt_errors
        # rt_errors.append(rt_err)  # type: ignore
        return np.inf
    # except pt.HydrologyNumericalError as hydro_err:
    # print("got hydrology numerical error")
    # return 1234
    except Exception as e:
        with open("rt_bad_parameter_sets.txt", "a+") as f:
            f.write(str(arr) + "\n")
        return np.inf
    # finally:
    #     return -999.0


def minimize_func_callback(intermediate_result: OptimizeResult) -> bool:
    global __parameters
    global __obj_vals
    global __iteration
    global __start_time

    cur_time = datetime.now()
    time_diff = cur_time - __start_time
    __start_time = cur_time

    print(
        f"Finished iteration {__iteration} in {round(time_diff.total_seconds())} seconds with optimal value {round(intermediate_result.fun,2)}"
    )

    __parameters.append(intermediate_result.population.copy())
    __obj_vals.append(intermediate_result.population_energies.copy())
    __iteration += 1

    # ==== Check to see if we should stop early ==== #
    early_stop_file: str = os.path.join(get_data_dir(), "..", "scripts", "stop_early.txt")
    should_stop: bool = False
    if os.path.exists(early_stop_file):
        with open(early_stop_file, "r") as f:
            stop_iter: int = -1
            try:
                stop_iter = int(f.read().strip())
                # print(f"Stopping after {stop_iter} iterations")
                if __iteration >= stop_iter and stop_iter > 0:
                    should_stop = True
            except Exception as e:
                print(f"Failed to read early stop file: {e}")
                pass

    # ============================================== #

    return should_stop

class DeOptimizeResults(TypedDict):
    param_df: DataFrame
    fitness: DataFrame
    final_res: OptimizeResult


class DeOptions(TypedDict):
    maxiter: int
    popsize: int
    polish: bool
    workers: int
    recombination: float
    mutation: float | tuple[float, float]


def optimize_site(
    config: CalibrationData,
    bounds: dict[str, tuple[float, float]],
    de_options: DeOptions,
    hydro_criteria: Optional[dict[str, float]] = None,
) -> DeOptimizeResults:

    # Initialize the intermediate saving options

    global __parameters
    global __obj_vals
    global __iteration
    global __start_time
    __parameters = []
    __obj_vals = []
    __iteration = 0
    __start_time = datetime.now()
 
    param_names: list[str] = list(bounds.keys())
    bounds_list: list[tuple[float, float]] = list(bounds.values())

    def polish_func(*args, **kwargs) -> OptimizeResult:  # type: ignore
        print("Starting polishing")
        return minimize(
            fun=args[0],
            x0=args[1],
            args=(config,),
            bounds=bounds_list,
            method="Powell",
            options=dict(ftol=0.01, return_all=True),
        )

    if de_options["polish"] == True:
        de_options["polish"] = polish_func  # type: ignore

    f = partial(minimize_func, config=config, hydro_criteria=hydro_criteria)

    # Run the differential evolution
    res: OptimizeResult = differential_evolution(
        func=f,
        bounds=list(bounds.values()),
        updating="deferred",
        callback=minimize_func_callback,
        seed=0,  # pyright: ignore[reportCallIssue]
        tol=0,
        atol=0,
        **de_options,
    )

    # Construct the outputs
    param_dfs: list[DataFrame] = [
        DataFrame(data=x, columns=param_names) for x in __parameters
    ]
    obj_dfs: list[DataFrame] = []
    for i, obj_i in enumerate(__obj_vals):
        df_i = Series(obj_i).to_frame(name="fitness").assign(iteration=i)

        obj_dfs.append(df_i)

    full_param_df = pd.concat(param_dfs).reset_index(drop=True)
    obj_df = pd.concat(obj_dfs).reset_index(drop=True)

    # Return the fit populations
    return {"final_res": res, "fitness": obj_df, "param_df": full_param_df}


def polish_func(*args, **kwargs) -> OptimizeResult:  # type: ignore
    print("Starting polishing")
    return minimize(minimize_func, *args, **kwargs)


def init_worker(shared_val, lock) -> None:  # type: ignore
    """Assigns shared objects to the worker's global scope."""
    global _best_val, _lock
    _best_val = shared_val
    _lock = lock


# ==== MCMC ==== #
DEFAULT_AUX_VALUES: list[float] = [np.nan] * 10
AUX_VALUE_NAMES: list[str] = [
    "q_nse",
    "q_kge",
    "q_log_nse",
    "q_log_kge",
    "q_bias",
    "doc_nse",
    "doc_kge",
    "doc_log_nse",
    "doc_log_kge",
    "doc_bias",
]


def log_prior(params: np.ndarray, bounds: dict[str, tuple[float, float]]) -> float:
    """
    Computes the log prior probability for a given set of parameters.
    """
    for param, (min_val, max_val) in zip(params, bounds.values(), strict=True):
        if param < min_val or param > max_val:
            return -np.inf
    return 0.0


def metric(
    hydro_objectives: dict[str, float],
    rt_objectives: dict[str, float],
) -> float:
    # print(hydro_objectives)
    # print(rt_objectives)
    try:
        hydro_val = (
            hydro_objectives["nse"]
            + hydro_objectives["kge"]
            # + hydro_objectives["log_nse"]
            # + hydro_objectives["log_kge"]
        )
        doc_val = (
            rt_objectives["nse"]
            + rt_objectives["kge"]
            # + rt_objectives["log_nse"]
            # + rt_objectives["log_kge"]
        )

        return hydro_val + doc_val
    except KeyError:
        return -np.inf


def log_probability(
    parameters: np.ndarray,
    bounds: dict[str, tuple[float, float]],
    hydro_thresholds: dict[str, float],
    config: CalibrationData,
) -> tuple[float, list[float]]:
    """
    Computes the log probability for a given set of parameters.
    """
    try:
        lp = log_prior(parameters, bounds)
        if not np.isfinite(lp):
            return -np.inf, DEFAULT_AUX_VALUES

        mod: pt.Model
        min_params: np.ndarray
        mod, min_params = arr_to_model(parameters, config)

        hydro_res: pt.HydroModelResults = mod.run_hydro_model(
            forc=config["forc"], meas_streamflow=config["q_meas"]
        )

        hydro_objectives: dict[str, float] = hydro_res["objective_functions"].to_dict()  # type: ignore

        hydro_aux_values = [
            hydro_objectives["kge"] if "kge" in hydro_objectives else np.nan,
            hydro_objectives["nse"] if "nse" in hydro_objectives else np.nan,
            hydro_objectives["log_kge"] if "log_kge" in hydro_objectives else np.nan,
            hydro_objectives["log_nse"] if "log_nse" in hydro_objectives else np.nan,
            hydro_objectives["bias"] if "bias" in hydro_objectives else np.nan,
        ]

        # for key, val in hydro_objectives.items():
        #     if hydro_thresholds[key] <= val:
        #         return -np.inf, DEFAULT_AUX_VALUES

        # ==== Run reactive transport model ==== #
        # Construct the initial state
        init_conc: dict[str, pt.ChemicalState] = {}
        for zone_name in mod.zone_names:

            raise NotImplementedError

        try:
            rt_res = mod.run_rt_model(
                #  Hydrology
                hydro_res=hydro_res,
                # Inputs for reactive transport
                precip_conc=config["precip_conc"],
                initial_state=init_conc,
                # Calibration
                meas_river_conc=config["conc_df"],
            )
        except Exception:
            return -np.inf, hydro_aux_values + [np.nan] * 5
        # print(rt_res["objective_functions"])
        rt_obj_funcs: dict[str, float] = (
            rt_res["objective_functions"].T["DOC"].to_dict()  # type: ignore
        )

        rt_aux_values: list[float] = [
            rt_obj_funcs["kge"] if "kge" in hydro_objectives else np.nan,
            rt_obj_funcs["nse"] if "nse" in hydro_objectives else np.nan,
            rt_obj_funcs["log_kge"] if "log_kge" in hydro_objectives else np.nan,
            rt_obj_funcs["log_nse"] if "log_nse" in hydro_objectives else np.nan,
            rt_obj_funcs["bias"] if "bias" in hydro_objectives else np.nan,
        ]

        obj_val = lp + metric(hydro_objectives, rt_obj_funcs)
        # print(obj_val)
        return obj_val, hydro_aux_values + rt_aux_values
    except Exception as e:
        # raise e
        return -np.inf, DEFAULT_AUX_VALUES


def batch_run(args: list[tuple[np.ndarray, dict]]) -> list[pt.ModelResults]:  # type: ignore
    with Pool() as pool:
        batch_res: list[pt.ModelResults] = pool.starmap(arr_to_results, args)
        return batch_res


# def mcmc()
# ============== #
