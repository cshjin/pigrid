"""Static description of a power system: network model and operating limits.

A case is stored as a directory of CSV files (``bus.csv``, ``gen.csv``,
``y_bus.csv`` ...) and loaded into an immutable :class:`PowerSystem`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

V_MIN = 0.94
"""Default lower voltage-magnitude limit in per unit."""
V_MAX = 1.06
"""Default upper voltage-magnitude limit in per unit."""


@dataclass(frozen=True)
class PowerSystem:
    """Network matrices and limits of one case, all in per unit.

    Voltage vectors stack real parts over imaginary parts, so a state is
    ``[Re(V_1..V_n), Im(V_1..V_n)]`` and the matrices below act on that layout.
    With ``n`` buses, ``G`` generators, ``D`` load buses and ``L`` lines:

    Attributes:
        n_bus: Number of buses ``n``.
        gen_bus: ``(G,)`` 1-based ids of buses that host a generator.
        load_bus: ``(D,)`` 1-based ids of buses that host a load.
        gen_max: ``(2G,)`` upper limits ``[P_max, Q_max]``.
        gen_min: ``(2G,)`` lower limits ``[P_min, Q_min]``.
        gen_cost: ``(G,)`` linear cost coefficient of active generation.
        gen_cost_quad: ``(G,)`` quadratic cost coefficient of active generation.
        line_limit: ``(L,)`` current limit of every line; ``0`` means unconstrained.
        y_bus: ``(2n, 2n)`` real-valued nodal admittance matrix.
        y_conj: ``(2n, 2n)`` conjugate nodal admittance matrix.
        y_branch: ``(2L, 2L)`` branch admittance matrix.
        incidence: ``(2L, 2n)`` branch-to-bus incidence matrix.
        gen_map: ``(2G, 2n)`` placing generator ``[P; Q]`` onto buses.
        load_map: ``(2D, 2n)`` placing load ``[P; Q]`` onto buses.
        v_min: Lower voltage-magnitude limit.
        v_max: Upper voltage-magnitude limit.
    """

    n_bus: int
    gen_bus: np.ndarray  # (G,) 1-based ids of buses with a generator
    load_bus: np.ndarray  # (D,) 1-based ids of buses with a load
    gen_max: np.ndarray  # (2G,) [P_max, Q_max]
    gen_min: np.ndarray  # (2G,) [P_min, Q_min]
    gen_cost: np.ndarray  # (G,) linear active-power cost
    gen_cost_quad: np.ndarray  # (G,) quadratic active-power cost
    line_limit: np.ndarray  # (L,) squared-current limit, 0 means unconstrained
    y_bus: np.ndarray  # (2n, 2n) nodal admittance
    y_conj: np.ndarray  # (2n, 2n) conjugate nodal admittance
    y_branch: np.ndarray  # (2L, 2L) branch admittance
    incidence: np.ndarray  # (2L, 2n) branch-bus incidence
    gen_map: np.ndarray  # (2G, 2n) generator injections to bus injections
    load_map: np.ndarray  # (2D, 2n) load vector to bus injections
    v_min: float = V_MIN
    v_max: float = V_MAX

    @property
    def n_gen(self) -> int:
        """Number of generators ``G``."""
        return len(self.gen_bus)

    @property
    def n_load(self) -> int:
        """Number of load buses ``D``."""
        return len(self.load_bus)

    @property
    def n_line(self) -> int:
        """Number of lines ``L``."""
        return len(self.line_limit)

    @classmethod
    def load(
        cls,
        case: int | str,
        data_dir: str | Path = "data",
        *,
        v_min: float | None = None,
        v_max: float | None = None,
    ) -> PowerSystem:
        """Read a case directory into a :class:`PowerSystem`.

        Voltage limits come from the case's ``meta.json`` when present and
        default to ``0.94`` / ``1.06`` per unit otherwise.

        Args:
            case: Case name or number of buses, see :func:`case_path`.
            data_dir: Directory containing the case folders.
            v_min: Override of the lower voltage-magnitude limit in per unit.
            v_max: Override of the upper voltage-magnitude limit in per unit.

        Returns:
            The loaded system.

        Raises:
            FileNotFoundError: If the case directory or one of its files is missing.
        """
        case_dir = case_path(case, data_dir)
        meta = read_meta(case_dir)

        gen = pd.read_csv(case_dir / "gen.csv", index_col=0)
        gen_bus = gen.index.to_numpy()
        load_bus = pd.read_csv(case_dir / "bus.csv")["Node"].to_numpy()

        def matrix(name: str) -> np.ndarray:
            return pd.read_csv(case_dir / name, header=None).to_numpy()

        incidence = matrix("incidence.csv")
        n_line = incidence.shape[0] // 2
        n_bus = incidence.shape[1] // 2
        gen_cost_quad = (
            gen["C2_Pg"].to_numpy(dtype=float) if "C2_Pg" in gen else np.zeros(len(gen))
        )

        return cls(
            n_bus=n_bus,
            gen_bus=gen_bus,
            load_bus=load_bus,
            gen_max=np.concatenate([gen["Pg_max"], gen["Qg_max"]]).astype(float),
            gen_min=np.concatenate([gen["Pg_min"], gen["Qg_min"]]).astype(float),
            gen_cost=gen["C_Pg"].to_numpy(dtype=float),
            gen_cost_quad=gen_cost_quad,
            line_limit=matrix("line_limit.csv").reshape(n_line),
            y_bus=matrix("y_bus.csv"),
            y_conj=matrix("y_conj.csv"),
            y_branch=matrix("y_branch.csv"),
            incidence=incidence,
            gen_map=selection_map(gen_bus, n_bus),
            load_map=selection_map(load_bus, n_bus),
            v_min=meta.get("v_min", V_MIN) if v_min is None else v_min,
            v_max=meta.get("v_max", V_MAX) if v_max is None else v_max,
        )

    def save(self, case_dir: str | Path, meta: dict | None = None) -> None:
        """Write the system as a case directory that :meth:`load` can read back.

        Args:
            case_dir: Directory to create (existing files are overwritten).
            meta: Extra metadata stored in ``meta.json``; the voltage limits are
                always included.
        """
        case_dir = Path(case_dir)
        case_dir.mkdir(parents=True, exist_ok=True)

        gen = pd.DataFrame(
            {
                "Pg_max": self.gen_max[: self.n_gen],
                "Pg_min": self.gen_min[: self.n_gen],
                "Qg_max": self.gen_max[self.n_gen :],
                "Qg_min": self.gen_min[self.n_gen :],
                "C_Pg": self.gen_cost,
                "C2_Pg": self.gen_cost_quad,
            },
            index=pd.Index(self.gen_bus, name=""),
        )
        gen.to_csv(case_dir / "gen.csv", float_format="%.10g", encoding="utf-8-sig")
        pd.DataFrame({"Node": self.load_bus}).to_csv(
            case_dir / "bus.csv", index=False, encoding="utf-8-sig"
        )
        for name, matrix in {
            "y_bus": self.y_bus,
            "y_conj": self.y_conj,
            "y_branch": self.y_branch,
            "incidence": self.incidence,
            "line_limit": self.line_limit,
        }.items():
            np.savetxt(case_dir / f"{name}.csv", matrix, fmt="%.10g", delimiter=",")

        full_meta = {**(meta or {}), "v_min": self.v_min, "v_max": self.v_max}
        (case_dir / "meta.json").write_text(json.dumps(full_meta, indent=2) + "\n")


def case_name(case: int | str) -> str:
    """Directory name of a case.

    Args:
        case: A number of buses (``39`` or ``"39"``) or a full case name such as
            ``"case118_ieee"``.

    Returns:
        ``"case39"`` for bus counts, the name unchanged otherwise.
    """
    text = str(case)
    return f"case{text}" if text.isdigit() else text


def read_meta(case_dir: Path) -> dict:
    """Contents of ``meta.json`` in a case directory (empty if absent)."""
    meta_path = Path(case_dir) / "meta.json"
    return json.loads(meta_path.read_text()) if meta_path.exists() else {}


def case_path(case: int | str, data_dir: str | Path = "data") -> Path:
    """Locate the directory of a case.

    Args:
        case: Number of buses or case name, see :func:`case_name`.
        data_dir: Directory containing the case folders.

    Returns:
        Path of ``<data_dir>/<case name>``.

    Raises:
        FileNotFoundError: If the directory does not exist; the message lists
            the cases that are available.
    """
    case_dir = Path(data_dir) / case_name(case)
    if not case_dir.is_dir():
        available = sorted(
            p.name for p in Path(data_dir).glob("*") if (p / "gen.csv").exists()
        )
        raise FileNotFoundError(
            f"No data for case {case} under '{data_dir}' "
            f"(available: {', '.join(available) or 'none'}). "
            "Pass --data-dir to point at the dataset, or create the case with "
            "`pigrid generate`."
        )
    return case_dir


def selection_map(buses: np.ndarray, n_bus: int) -> np.ndarray:
    """0/1 matrix placing element ``i`` of a stacked ``[P; Q]`` vector on its bus.

    Args:
        buses: 1-based bus id of every element.
        n_bus: Total number of buses.

    Returns:
        ``(2 * len(buses), 2 * n_bus)`` matrix.
    """
    count = len(buses)
    mapping = np.zeros((2 * count, 2 * n_bus))
    rows = np.arange(count)
    mapping[rows, buses - 1] = 1
    mapping[count + rows, n_bus + buses - 1] = 1
    return mapping
