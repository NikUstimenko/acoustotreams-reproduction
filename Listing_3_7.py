"""Section 3.7: S-matrices of two identical square-lattice layers."""

import acoustotreams as at
import numpy as np
import h5py


k0 = 2*np.pi*9100/at.AcousticMaterial().c

mat_b = at.AcousticMaterial(
     rho=1000, 
     c=np.sqrt(21)*100
     )
n = at.AcousticMaterial().c / mat_b.c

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


kpar = np.array([0.1 * k0, 0])
period = 0.035
lattice = at.Lattice.square(period)

tm_diag = at.AcousticTMatrix.cluster(
     [sphere, cone], positions
     )
tm_eff = tm_diag.latticeinteraction.solve(
     lattice, kpar * n
     )
bmax = 3.1 * 2 * np.pi / period
spwb = at.ScalarPlaneWaveBasisByComp.diffr_orders(
     kpar * n, lattice, bmax
     )
sm = at.AcousticSMatrices.from_array(
     tm_eff, spwb
     )

propagation = at.AcousticSMatrices.propagation(
     r=[0, 0, 0.04], 
     basis=spwb, 
     k0=k0, 
     material=mat_b
     )
stack = at.AcousticSMatrices.stack(
     [sm, propagation, sm]
     )

inc = at.plane_wave_scalar(
     kpar * n, 
     k0=k0, 
     basis=spwb, 
     material=mat_b, 
     modetype="down")
coeffs = stack.tr(inc)

print("Transmission:", coeffs[0])
print("Reflection:", coeffs[1])
print("Absorption:", 1 - sum(coeffs))