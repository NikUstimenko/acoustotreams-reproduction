"""Subsection 3.2: AcousticMaterial and the default background parameters."""

import acoustotreams as at

mat = at.AcousticMaterial(rho=2230, c=5661, ct=3392)
print("Specified material:", mat)
print("Default air:", at.AcousticMaterial())
