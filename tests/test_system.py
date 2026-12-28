import numpy as np
import pytest

from pigrid.system import PowerSystem, case_path

# case: (generators, load buses, lines)
DIMENSIONS = {
    14: (5, 11, 20),
    39: (10, 21, 46),
    118: (19, 99, 186),
    162: (12, 113, 284),
}


@pytest.mark.parametrize("case", DIMENSIONS)
def test_dimensions_are_consistent(case, data_dir):
    system = PowerSystem.load(case, data_dir)
    n_gen, n_load, n_line = DIMENSIONS[case]

    assert (system.n_gen, system.n_load, system.n_line) == (n_gen, n_load, n_line)
    assert system.y_bus.shape == system.y_conj.shape == (2 * case, 2 * case)
    assert system.incidence.shape == (2 * n_line, 2 * case)
    assert system.y_branch.shape == (2 * n_line, 2 * n_line)
    assert system.gen_map.shape == (2 * n_gen, 2 * case)
    assert system.load_map.shape == (2 * n_load, 2 * case)
    assert system.gen_max.shape == system.gen_min.shape == (2 * n_gen,)


def test_selection_maps_place_each_element_on_its_bus(system14):
    p_row = 1  # second generator
    bus = system14.gen_bus[p_row]
    assert system14.gen_map[p_row, bus - 1] == 1
    assert system14.gen_map[system14.n_gen + p_row, system14.n_bus + bus - 1] == 1
    assert system14.gen_map.sum() == 2 * system14.n_gen
    assert np.all(system14.load_map.sum(axis=1) == 1)


def test_missing_case_lists_available_ones(data_dir):
    with pytest.raises(FileNotFoundError, match="available: .*14"):
        case_path(7, data_dir)
