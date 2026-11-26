"""Subsection 3.6.2: effective T-matrix and SSW/SCW lattice fields."""

import acoustotreams as at
import numpy as np
import h5py


k0 = 2*np.pi*9100/at.AcousticMaterial().c

mat_b = at.AcousticMaterial(
     rho=1000, 
     c=np.sqrt(21)*100
     )

with h5py.File("cone.hdf5", "r") as file:
     tm_set = file["tmatrix"][()]
cone = at.AcousticTMatrix(
     tm_set[41, :, :], 
     k0=k0, 
     material=mat_b
     )

mat_sphere = at.AcousticMaterial(
     rho=7000+150j,
     c=100-10j,
     ct=30-10j
     )
sphere = at.AcousticTMatrix.sphere(
     lmax=5,
     k0=k0,
     radii=[0.0065],
     materials=[mat_sphere, mat_b]
     )

positions = [
     [-0.0085, 0, -0.0075], 
     [0.0085, 0, 0.0075]
     ]
kz = 0.1 * k0
lattice = at.Lattice(0.035)
tm_diag = at.AcousticTMatrix.cluster(
     [sphere, cone], positions
     )
n = at.AcousticMaterial().c / mat_b.c
tm_eff = tm_diag.latticeinteraction.solve(
     lattice, kz * n
     )

inc = at.plane_wave_scalar(
     [np.sqrt(k0 * k0 - kz * kz), 0, kz], 
     k0=k0, 
     material=mat_b)
sca = tm_eff.sca(inc)
r = [0.02, 0, -0.01]
swb = at.ScalarSphericalWaveBasis.default(
     0, 
     positions=[r]
     )
pressure_ssw = sca.expandlattice(basis=swb).pfield(r)
print("SSW scattered pressure [Pa]:", pressure_ssw)

cwb = at.ScalarCylindricalWaveBasis.diffr_orders(
     kz=kz * n, 
     mmax=5, 
     lattice=lattice, 
     bmax=4.1 * lattice.reciprocal, 
     nmax=2, 
     positions=positions)
tmc = at.AcousticTMatrixC.from_array(
     tm_eff, 
     cwb
     )
sca_tmc = tmc.sca(inc)
pressure_scw = sca_tmc.pfield(r)
print("SCW scattered pressure [Pa]:", pressure_scw)
print("Absolute SSW/SCW difference [Pa]:", np.max(np.abs(pressure_ssw - pressure_scw)))