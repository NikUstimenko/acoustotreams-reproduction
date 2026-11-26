"""Subsection 3.5: rotation operators and annotated arrays."""

import acoustotreams as at
import numpy as np


rot = at.Rotate(np.pi / 2)
swb = at.ScalarSphericalWaveBasis.default(1)
print("Rotation operator in the spherical-wave basis:")
print(rot(basis=swb))
arr = at.AcousticsArray(np.eye(4), basis=swb)
explicit = rot @ arr @ rot.inv
wrapped = arr.rotate(np.pi / 2)
print("Explicitly rotated array:")
print(explicit)
print("Equivalent operator forms:", np.allclose(np.asarray(explicit), np.asarray(wrapped)))