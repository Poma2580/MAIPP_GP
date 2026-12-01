import numpy as np
from typing import Dict, Union

from .gp_model import GPExactRegressor, GPParams


def build_team_metric_gp(payload: Dict, gp_params: Union[Dict, GPParams], grid_N: int = 100):
    """
    用 payload['X'], payload['y'] 构造 centralized oracle GP。

    返回：
    - regressor
    - mean_grid
    - var_grid
    - mean_flat
    - var_flat
    """
    regressor = GPExactRegressor(payload, gp_params=gp_params, grid_N=grid_N)
    mean_grid, var_grid, _ = regressor.predict_on_eval_grid()

    mean_flat = np.asarray(mean_grid, dtype=np.float32).reshape(-1)
    var_flat = np.asarray(var_grid, dtype=np.float32).reshape(-1)

    return regressor, mean_grid, var_grid, mean_flat, var_flat
