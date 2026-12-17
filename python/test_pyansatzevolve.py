# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Smoke test for the installed PyAnsatzEvolve extension (pip install .)."""

import math
from pathlib import Path

import pytest

import PyAnsatzEvolve


def testStubInstalledNextToModule():
    modulePath = Path(PyAnsatzEvolve.__file__)
    assert (modulePath.parent / "PyAnsatzEvolve.pyi").is_file()


@pytest.mark.parametrize("angle", [0.0, math.pi / 4, 1.0, math.pi / 2])
def testSingleExcitationEnergy(angle):
    # 4 qubits, initial state |0011> (index 3), one excitation moving orbital 1 to 3
    # (1-indexed), so the state is cos(angle)|0011> + sin(angle)|0110> up to sign.
    # With H = -1 on |0011> and 0 elsewhere, E = nuclearEnergy - cos(angle)^2.
    nuclearEnergy = 0.5
    manager = PyAnsatzEvolve.stateAnsatzManager()
    assert manager.storeInitial(4, [3], [1.0])
    manager.storeOperators([[1, 3, 0, 0]])
    assert manager.storeParameterDependencies([(0, 1.0)])
    # Add an element for the largest possible index pair (15) to set the size of the matrix.
    assert manager.storeHamiltonian([3, 15], [3, 15], [-1.0, 0.0])
    assert manager.storeNuclearEnergy(nuclearEnergy)

    energy = manager.getExpectationValue([angle])
    assert energy == pytest.approx(nuclearEnergy - math.cos(angle) ** 2, abs=1e-12)

    state = manager.getFinalState([angle])
    assert len(state) == 2**4
    assert abs(state[3]) == pytest.approx(abs(math.cos(angle)), abs=1e-12)
    assert abs(state[6]) == pytest.approx(abs(math.sin(angle)), abs=1e-12)


def testMixedParticleNumberEnergy():
    # (|0011> + |0111>)/sqrt(2) mixes particle numbers, so the uncompressed path is used.
    # The excitation rotates |0011> into |0110> and leaves |0111> unchanged (orbital 3 is occupied).
    # With H = -1 on |0011> and -2 on |0111>, E = nuclearEnergy - cos(angle)^2 / 2 - 1.
    angle = math.pi / 3
    nuclearEnergy = 0.5
    amplitude = 1 / math.sqrt(2)
    manager = PyAnsatzEvolve.stateAnsatzManager()
    assert manager.storeInitial(4, [3, 7], [amplitude, amplitude])
    manager.storeOperators([[1, 3, 0, 0]])
    assert manager.storeParameterDependencies([(0, 1.0)])
    assert manager.storeHamiltonian([3, 7, 15], [3, 7, 15], [-1.0, -2.0, 0.0])
    assert manager.storeNuclearEnergy(nuclearEnergy)

    energy = manager.getExpectationValue([angle])
    assert energy == pytest.approx(nuclearEnergy - math.cos(angle) ** 2 / 2 - 1, abs=1e-12)
