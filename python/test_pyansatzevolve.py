# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Smoke test for the installed PyAnsatzEvolve extension (pip install .)."""

import math
from pathlib import Path

import pytest

import PyAnsatzEvolve


def test_stub_installed_next_to_module():
    module_path = Path(PyAnsatzEvolve.__file__)
    assert (module_path.parent / "PyAnsatzEvolve.pyi").is_file()


@pytest.mark.parametrize("angle", [0.0, math.pi / 4, 1.0, math.pi / 2])
def test_single_excitation_energy(angle):
    # 4 qubits, initial state |0011> (index 3), one excitation moving orbital 1 to 3
    # (1-indexed), so the state is cos(angle)|0011> + sin(angle)|0110> up to sign.
    # With H = -1 on |0011> and 0 elsewhere, E = nuclearEnergy - cos(angle)^2.
    # The matrix is sized from the largest index given, so list every 2-particle state.
    two_particle_states = [3, 5, 6, 9, 10, 12]
    coeffs = [-1.0 if state == 3 else 0.0 for state in two_particle_states]
    nuclear_energy = 0.5
    manager = PyAnsatzEvolve.stateAnsatzManager()
    assert manager.storeInitial(4, [3], [1.0])
    manager.storeOperators([[1, 3, 0, 0]])
    assert manager.storeParameterDependencies([(0, 1.0)])
    assert manager.storeHamiltonian(two_particle_states, two_particle_states, coeffs)
    assert manager.storeNuclearEnergy(nuclear_energy)

    energy = manager.getExpectationValue([angle])
    assert energy == pytest.approx(nuclear_energy - math.cos(angle) ** 2, abs=1e-12)

    state = manager.getFinalState([angle])
    assert len(state) == 2**4
    assert abs(state[3]) == pytest.approx(abs(math.cos(angle)), abs=1e-12)
    assert abs(state[6]) == pytest.approx(abs(math.sin(angle)), abs=1e-12)
