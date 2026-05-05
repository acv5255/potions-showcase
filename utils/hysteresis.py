from pandas import Series
import numpy as np


def calculate_hysteresis_index(x: Series, y: Series, num_steps: int = 11) -> float:
    """
    Calculate the hysteresis index
    """
    mask = x.notna() & y.notna()
    x = x[mask]
    y = y[mask]

    x_norm: Series = (x - x.min()) / (x.max() - x.min())
    y_norm: Series = (y - y.min()) / (y.max() - y.min())

    x_max_idx = x_norm.idxmax()
    x_rising = x_norm[:x_max_idx]  # type: ignore
    x_falling = x_norm[x_max_idx:]  # type: ignore
    y_rising = y_norm[:x_max_idx]  # type: ignore
    y_falling = y_norm[x_max_idx:]  # type: ignore

    x_steps = np.linspace(0, 1, num_steps)

    c_rising = np.interp(x_steps, x_rising, y_rising)
    c_falling = np.interp(x_steps, x_falling, y_falling)

    return float((c_rising - c_falling).mean())
