"""Reading MATPOWER / PGLib case files and converting them to a :class:`PowerSystem`.

PGLib-OPF (https://github.com/power-grid-lib/pglib-opf) distributes its benchmark
cases as MATPOWER ``.m`` files. This module parses those files without needing
MATLAB or Octave and builds the matrices the PINN works with.
"""

from __future__ import annotations

import re
import urllib.error
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pigrid.system import PowerSystem, selection_map

PGLIB_REPO = "power-grid-lib/pglib-opf"
PGLIB_REF = "v19.05"
"""Release of PGLib-OPF used by default; matches the datasets shipped with pigrid."""

_MATRIX = re.compile(r"mpc\.(\w+)\s*=\s*\[(.*?)\]\s*;", re.DOTALL)
_SCALAR = re.compile(r"mpc\.(\w+)\s*=\s*([-+0-9.eE]+)\s*;")


@dataclass(frozen=True)
class MatpowerCase:
    """Numeric tables of a MATPOWER case, with MATPOWER's column conventions.

    Attributes:
        name: Case name, e.g. ``"case118_ieee"``.
        base_mva: System power base in MVA.
        bus: ``(n, 13)`` table ``bus_i type Pd Qd Gs Bs area Vm Va baseKV zone
            Vmax Vmin``.
        gen: ``(G, >=10)`` table ``bus Pg Qg Qmax Qmin Vg mBase status Pmax Pmin``.
        branch: ``(L, >=11)`` table ``f_bus t_bus r x b rateA rateB rateC ratio
            angle status``.
        gencost: ``(G, >=5)`` generator cost table.
    """

    name: str
    base_mva: float
    bus: np.ndarray
    gen: np.ndarray
    branch: np.ndarray
    gencost: np.ndarray


def parse_matpower(text: str, name: str = "case") -> MatpowerCase:
    """Parse the text of a MATPOWER case file.

    Args:
        text: Contents of the ``.m`` file.
        name: Name to record on the result.

    Returns:
        The parsed case.

    Raises:
        ValueError: If a required table is missing.
    """
    text = "\n".join(line.split("%", 1)[0] for line in text.splitlines())
    scalars = dict(_SCALAR.findall(text))
    tables = {key: _parse_table(body) for key, body in _MATRIX.findall(text)}
    for required in ("bus", "gen", "branch", "gencost"):
        if required not in tables:
            raise ValueError(f"MATPOWER file defines no 'mpc.{required}' table.")
    return MatpowerCase(
        name=name,
        base_mva=float(scalars.get("baseMVA", 100.0)),
        bus=tables["bus"],
        gen=tables["gen"],
        branch=tables["branch"],
        gencost=tables["gencost"],
    )


def _parse_table(body: str) -> np.ndarray:
    rows = [row.split() for row in body.replace("\n", ";").split(";")]
    return np.array([[float(v) for v in row] for row in rows if row], dtype=float)


def load_matpower(path: str | Path) -> MatpowerCase:
    """Read a MATPOWER ``.m`` file; the case is named after the file."""
    path = Path(path)
    name = path.stem.removeprefix("pglib_opf_")
    return parse_matpower(path.read_text(), name)


def fetch_pglib(
    name: str, ref: str = PGLIB_REF, cache_dir: str | Path | None = None
) -> Path:
    """Download one PGLib-OPF case (once) and return the local path.

    Args:
        name: PGLib case name with or without prefix, e.g. ``"case118_ieee"``.
        ref: Git tag or branch of the pglib-opf repository.
        cache_dir: Download directory; defaults to ``~/.cache/pigrid/pglib/<ref>``.

    Returns:
        Path of the cached ``pglib_opf_<name>.m`` file.

    Raises:
        FileNotFoundError: If the case does not exist in that release.
    """
    name = name.removeprefix("pglib_opf_").removesuffix(".m")
    cache_dir = Path(cache_dir or Path.home() / ".cache" / "pigrid" / "pglib" / ref)
    target = cache_dir / f"pglib_opf_{name}.m"
    if target.exists():
        return target

    url = f"https://raw.githubusercontent.com/{PGLIB_REPO}/{ref}/{target.name}"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise FileNotFoundError(
                f"PGLib case '{name}' not found in {PGLIB_REPO}@{ref} ({url})."
            ) from error
        raise
    cache_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


def to_power_system(
    case: MatpowerCase, reference_bus: int | None = None
) -> tuple[PowerSystem, dict]:
    """Build the PINN's per-unit network model from a MATPOWER case.

    Conventions (identical to the datasets shipped with pigrid):

    * buses are renumbered ``1..n`` in ascending order of their original id;
    * out-of-service generators and branches are dropped, and the generators at
      the reference bus come first, because the model fixes the angle there
      (the case's slack bus unless ``reference_bus`` is given);
    * ``y_bus`` is the full MATPOWER admittance matrix (taps, shifts, shunts),
      while ``y_branch`` and ``incidence`` describe the series branch current
      that the line limits apply to;
    * ``line_limit`` is ``rateA / baseMVA`` (0 when ``rateA`` is 0);
    * costs are divided by ``baseMVA``: ``C_Pg = c1`` and ``C2_Pg = c2 * baseMVA``;
    * load buses are those with a non-zero demand.

    Args:
        case: The parsed MATPOWER case.
        reference_bus: Original id of the bus whose voltage angle is fixed to
            zero; it must host a generator. Defaults to the slack bus.

    Returns:
        The system and a metadata dictionary describing its origin, including
        the nominal loads needed to sample new scenarios.

    Raises:
        ValueError: If the case has isolated buses, unsupported cost curves or
            no generator at the reference bus.
    """
    base = case.base_mva
    bus = case.bus[np.argsort(case.bus[:, 0], kind="stable")]
    n = len(bus)
    bus_ids = bus[:, 0].astype(int)
    index = {bus_id: i for i, bus_id in enumerate(bus_ids)}
    if (bus[:, 1] == 4).any():
        raise ValueError("Cases with isolated buses (type 4) are not supported.")
    ref_id = bus_ids[np.flatnonzero(bus[:, 1] == 3)[0]]
    if reference_bus is not None:
        ref_id = reference_bus

    in_service = case.gen[:, 7] > 0
    if ref_id not in case.gen[in_service][:, 0]:
        raise ValueError(f"Reference bus {ref_id} has no in-service generator.")
    order = np.argsort(case.gen[in_service][:, 0] != ref_id, kind="stable")
    gen = case.gen[in_service][order]
    c2, c1 = _polynomial_costs(case.gencost[in_service][order])
    gen_bus = np.array([index[int(b)] + 1 for b in gen[:, 0]])

    branch = case.branch[case.branch[:, 10] > 0]
    from_bus = np.array([index[int(b)] for b in branch[:, 0]])
    to_bus = np.array([index[int(b)] for b in branch[:, 1]])
    n_line = len(branch)

    is_load = (bus[:, 2] != 0) | (bus[:, 3] != 0)
    load_bus = np.flatnonzero(is_load) + 1

    incidence = np.zeros((2 * n_line, 2 * n))
    line = np.arange(n_line)
    for offset in (0, 1):
        incidence[offset * n_line + line, offset * n + from_bus] = 1
        incidence[offset * n_line + line, offset * n + to_bus] = -1

    series = 1.0 / (branch[:, 2] + 1j * branch[:, 3])
    y_complex = _admittance_matrix(bus, branch, from_bus, to_bus, base)
    v_min, v_max = _voltage_limits(bus)

    system = PowerSystem(
        n_bus=n,
        gen_bus=gen_bus,
        load_bus=load_bus,
        gen_max=np.r_[gen[:, 8], gen[:, 3]] / base,
        gen_min=np.r_[gen[:, 9], gen[:, 4]] / base,
        gen_cost=c1,
        gen_cost_quad=c2 * base,
        line_limit=branch[:, 5] / base,
        y_bus=_stack(y_complex.real, -y_complex.imag, y_complex.imag, y_complex.real),
        y_conj=_stack(
            -y_complex.imag, -y_complex.real, y_complex.real, -y_complex.imag
        ),
        y_branch=_stack(
            *(np.diag(a) for a in (series.real, -series.imag, series.imag, series.real))
        ),
        incidence=incidence,
        gen_map=selection_map(gen_bus, n),
        load_map=selection_map(load_bus, n),
        v_min=v_min,
        v_max=v_max,
    )
    meta = {
        "source": case.name,
        "base_mva": base,
        "bus_ids": bus_ids.tolist(),
        "reference_bus_id": int(ref_id),
        "load_bus_ids": bus_ids[is_load].tolist(),
        "nominal_load": np.r_[bus[is_load, 2], bus[is_load, 3]].tolist(),
        "v_min": v_min,
        "v_max": v_max,
    }
    return system, meta


def _stack(top_left, top_right, bottom_left, bottom_right) -> np.ndarray:
    """Assemble a 2x2 block matrix."""
    return np.block([[top_left, top_right], [bottom_left, bottom_right]])


def _admittance_matrix(bus, branch, from_bus, to_bus, base_mva) -> np.ndarray:
    """Complex bus admittance matrix (MATPOWER ``makeYbus``), dense."""
    n = len(bus)
    series = 1.0 / (branch[:, 2] + 1j * branch[:, 3])
    charging = branch[:, 4]
    ratio = np.where(branch[:, 8] == 0, 1.0, branch[:, 8])
    tap = ratio * np.exp(1j * np.deg2rad(branch[:, 9]))

    y_tt = series + 1j * charging / 2
    y_ff = y_tt / (tap * np.conj(tap))
    y_ft = -series / np.conj(tap)
    y_tf = -series / tap

    y = np.zeros((n, n), dtype=complex)
    np.add.at(y, (from_bus, from_bus), y_ff)
    np.add.at(y, (from_bus, to_bus), y_ft)
    np.add.at(y, (to_bus, from_bus), y_tf)
    np.add.at(y, (to_bus, to_bus), y_tt)
    y[np.diag_indices(n)] += (bus[:, 4] + 1j * bus[:, 5]) / base_mva
    return y


def _polynomial_costs(gencost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quadratic and linear coefficients ``(c2, c1)`` of polynomial cost curves."""
    c2, c1 = np.zeros(len(gencost)), np.zeros(len(gencost))
    for i, row in enumerate(gencost):
        model, n_coeff = int(row[0]), int(row[3])
        if model != 2 or n_coeff > 3:
            raise ValueError(
                "Only polynomial generator costs of degree <= 2 are supported "
                f"(row {i}: model {model}, {n_coeff} coefficients)."
            )
        coeffs = row[4 : 4 + n_coeff]
        c2[i] = coeffs[-3] if n_coeff >= 3 else 0.0
        c1[i] = coeffs[-2] if n_coeff >= 2 else 0.0
    return c2, c1


def _voltage_limits(bus: np.ndarray) -> tuple[float, float]:
    """Scalar voltage limits; the tightest bound if buses disagree."""
    v_max, v_min = bus[:, 11], bus[:, 12]
    if np.ptp(v_max) > 0 or np.ptp(v_min) > 0:
        warnings.warn(
            "Voltage limits differ between buses; using the tightest bounds "
            f"[{v_min.max():.3f}, {v_max.min():.3f}] everywhere.",
            stacklevel=3,
        )
    return float(v_min.max()), float(v_max.min())
