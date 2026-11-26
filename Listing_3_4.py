"""Subsection 3.4: spherical, cylindrical, and plane-wave bases."""

import acoustotreams as at
import numpy as np

print("Two-center spherical-wave basis:")
print(at.ScalarSphericalWaveBasis.default(1, 2, [[0, 0, 0], [0, 0, 1]]))
print("Cylindrical-wave basis:")
print(at.ScalarCylindricalWaveBasis.default([-1, 1], 1))
print("One-dimensional diffraction orders:")
print(at.ScalarCylindricalWaveBasis.diffr_orders(1, 1, lattice=2 * np.pi, bmax=1.05))
lattice = at.Lattice.square(2 * np.pi)
print("Two-dimensional plane-wave diffraction orders:")
print(at.ScalarPlaneWaveBasisByComp.diffr_orders([0, 0], lattice, bmax=1))
