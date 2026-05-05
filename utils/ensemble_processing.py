from typing import Iterable, Callable, Iterator, Literal
import pandas as pd
from pandas import DataFrame
from pandas import Series
import numpy as np


def _mean(cols: Iterable[Series]) -> Series:
    """
    Compute the element-wise mean of multiple pandas Series.

    This function takes an iterable of pandas Series and returns a new Series
    containing the mean of corresponding elements across all input Series.
    All input Series must have the same length and index.

    Parameters
    ----------
    cols : Iterable[Series]
        An iterable of pandas Series to be averaged. All Series must have
        the same length and index.

    Returns
    -------
    Series
        A pandas Series containing the element-wise mean of the input Series.

    Examples
    --------
    >>> import pandas as pd
    >>> s1 = pd.Series([1, 2, 3])
    >>> s2 = pd.Series([4, 5, 6])
    >>> s3 = pd.Series([7, 8, 9])
    >>> _mean([s1, s2, s3])
    0    4.0
    1    5.0
    2    6.0
    dtype: float64
    """
    # Convert to list for easier handling
    series_list = list(cols)

    # Handle empty input
    if not series_list:
        raise ValueError("At least one Series must be provided")

    # Stack all series into a DataFrame
    df = pd.DataFrame(series_list).T

    # Compute mean across rows (axis=1)
    return df.mean(axis=1)


def _median(cols: Iterable[Series]) -> Series:
    """
    Compute the element-wise median of multiple pandas Series.

    This function takes an iterable of pandas Series and returns a new Series
    containing the median of corresponding elements across all input Series.
    All input Series must have the same length and index.

    Parameters
    ----------
    cols : Iterable[Series]
        An iterable of pandas Series to be averaged. All Series must have
        the same length and index.

    Returns
    -------
    Series
        A pandas Series containing the element-wise median of the input Series.

    Examples
    --------
    >>> import pandas as pd
    >>> s1 = pd.Series([1, 2, 3])
    >>> s2 = pd.Series([4, 5, 6])
    >>> s3 = pd.Series([7, 8, 9])
    >>> _median([s1, s2, s3])
    0    4.0
    1    5.0
    2    6.0
    dtype: float64
    """
    # Convert to list for easier handling
    series_list = list(cols)

    # Handle empty input
    if not series_list:
        raise ValueError("At least one Series must be provided")

    # Stack all series into a DataFrame
    df = pd.DataFrame(series_list).T

    # Compute median across rows (axis=1)
    return df.median(axis=1)


def _std(cols: Iterable[Series]) -> Series:
    """
    Compute the element-wise standard deviation of multiple pandas Series.

    This function takes an iterable of pandas Series and returns a new Series
    containing the standard deviation of corresponding elements across all input Series.
    All input Series must have the same length and index.

    Parameters
    ----------
    cols : Iterable[Series]
        An iterable of pandas Series to compute standard deviation for. All Series
        must have the same length and index.

    Returns
    -------
    Series
        A pandas Series containing the element-wise standard deviation of the input Series.

    Examples
    --------
    >>> import pandas as pd
    >>> s1 = pd.Series([1, 2, 3])
    >>> s2 = pd.Series([4, 5, 6])
    >>> s3 = pd.Series([7, 8, 9])
    >>> _std([s1, s2, s3])
    0    2.44949
    1    2.44949
    2    2.44949
    dtype: float64
    """
    # Convert to list for easier handling
    series_list = list(cols)

    # Handle empty input
    if not series_list:
        raise ValueError("At least one Series must be provided")

    # Stack all series into a DataFrame
    df = pd.DataFrame(series_list).T

    # Compute standard deviation across rows (axis=1)
    return df.std(axis=1)


def aggregate_ensemble(
    sim_dfs: Iterable[DataFrame],
    agg_func: Literal["mean", "std", "median"] | Callable[[Iterable[Series]], Series],
) -> DataFrame:
    """Take the dataframes from an ensemble run, each with the same structure and aggregate using the function

    This function takes an iterable of pandas DataFrames from an ensemble run and aggregates
    their corresponding columns using the specified aggregation function. All input DataFrames
    must have the same structure (same columns and index).

    Parameters
    ----------
    sim_dfs : Iterable[DataFrame]
        An iterable of pandas DataFrames to be aggregated. All DataFrames must have
        the same columns and index structure.
    agg_func : Literal["mean", "std", "median"] | Callable[[Iterable[Series]], Series]
        The aggregation function to apply. Can be one of:
        - "mean": Compute element-wise mean across all DataFrames
        - "std": Compute element-wise standard deviation across all DataFrames
        - "median": Compute element-wise median across all DataFrames
        - A custom callable that takes an iterable of Series and returns a Series

    Returns
    -------
    DataFrame
        A pandas DataFrame containing the aggregated results. The resulting DataFrame
        has the same structure (columns and index) as the input DataFrames.

    Examples
    --------
    >>> import pandas as pd
    >>> df1 = pd.DataFrame({'A': [1, 2], 'B': [3, 4]})
    >>> df2 = pd.DataFrame({'A': [2, 3], 'B': [4, 5]})
    >>> df3 = pd.DataFrame({'A': [3, 4], 'B': [5, 6]})
    >>> result = aggregate_ensemble([df1, df2, df3], "mean")
    >>> print(result)
         A    B
    0  2.0  4.0
    1  3.0  5.0

    >>> result = aggregate_ensemble([df1, df2, df3], "std")
    >>> print(result)
         A         B
    0  1.0  1.0
    1  1.0  1.0
    """
    agg: Callable[[Iterable[Series]], Series]
    if isinstance(agg_func, str):
        match agg_func:
            case "mean":
                agg = _mean
            case "std":
                agg = _std
            case "median":
                agg = _median
            case _:
                raise ValueError(f"Unknown aggregation function '{agg_func}'")
    else:
        agg = agg_func

    dfs: list[DataFrame] = list(sim_dfs)

    def get_cols(col_name: str) -> Iterator[Series]:
        return map(lambda x: x[col_name], dfs)

    col_names: list[str] = dfs[0].columns.tolist()

    agg_cols: list[DataFrame] = [
        agg(get_cols(col)).to_frame(name=col) for col in dfs[0].columns
    ]

    return pd.concat(agg_cols, axis=1, names=col_names)
