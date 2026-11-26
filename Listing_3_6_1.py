"""Section 3.6.1: a multilayered sphere and a cone at 9.1 kHz."""

import acoustotreams as at
import numpy as np
import h5py

k0 = 2*np.pi*9100/at.AcousticMaterial().c

mat_1 = at.AcousticMaterial(
      rho=1050+50j, 
      c=2350-1100j
      )
mat_2 = at.AcousticMaterial(
     rho=2331+100j, 
     c=8490-1400j, 
     ct=5660-500j
     ) 
mat_3 = at.AcousticMaterial(
     rho=2230+80j, 
     c=5661-1200j, 
     ct=3392-1000j
     ) 
mat_b = at.AcousticMaterial(
     rho=1000, 
     c=np.sqrt(21)*100
     )
sphere = at.AcousticTMatrix.sphere(
     lmax=4,
     k0=k0,
     radii=[.005, .015, .02],
     materials=[mat_1, mat_2, mat_3, mat_b]
     ) 
print("Sphere (scattering, extinction) cross sections [m^2]:")
print(sphere.xs_sca_avg, sphere.xs_ext_avg)

with h5py.File("cone.hdf5", "r") as file:
     tm_set = file["tmatrix"][()]
cone = at.AcousticTMatrix(
     tm_set[41, :, :], 
     k0=k0, 
     material=mat_b
     )
inc = at.plane_wave_scalar(
     [0, 0, k0], 
     k0=k0, 
     material=mat_b
     )
print("Cone scattering cross section [m^2]:", cone.xs(inc)[0])
sca = cone.sca(inc)
print("Cone scattered pressure [Pa]:", sca.pfield([-.005, 0, .01]))
