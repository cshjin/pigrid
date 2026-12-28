from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


@lru_cache(maxsize=None)
def load_nn_array(n_bus, name):
    """Load Data_File/<n_bus>/<name>.csv once, backed by a binary .npy cache."""
    csv_path = Path("Data_File") / str(n_bus) / f"{name}.csv"
    cache_path = csv_path.parent / ".cache" / f"{name}.npy"

    try:
        if cache_path.stat().st_mtime >= csv_path.stat().st_mtime:
            array = np.load(cache_path)
            return array
    except (OSError, ValueError):
        pass

    array = pd.read_csv(csv_path).to_numpy()
    try:
        cache_path.parent.mkdir(exist_ok=True)
        tmp_path = cache_path.with_suffix(".tmp.npy")
        np.save(tmp_path, array)
        tmp_path.replace(cache_path)
    except OSError:
        pass
    return array
