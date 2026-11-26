"""Figure 7: square-lattice bands of rigid cylinders using acoustic S-matrices.

Run: python Figure_7.py --jobs n_jobs
n_jobs is the number of Joblib workers; -1 uses all available CPUs (default)

Reference: Chen and Ye, Phys. Rev. Lett. 87, 184301 (2001).
"""
from pathlib import Path

import acoustotreams as at
import matplotlib.pyplot as plt
import numpy as np

from common import options, parallel_map, save_figure

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,
                     "font.size": 11, "axes.labelsize": 12})

ROOT = Path(__file__).resolve().parent
C_REFERENCE = at.AcousticMaterial().c  # acoustotreams defines k0 = omega / (343 m/s).
PERIOD = .11
RADIUS = .015  # Manuscript: diameter a = 3 cm, lattice constant L = 11 cm.
MMAX = 2
N_DIFF = 3     # Seven plane-wave diffraction orders, n=-3,...,3.
IMAG_TOL = 1e-3
AIR = at.AcousticMaterial()
HARD = at.AcousticMaterial(np.inf, 0.0, 0.0)
# row period, tangential Bloch component, lateral step, normal step
SEGMENTS = {
    "GX": (PERIOD, 0, 0, PERIOD),
    "XM": (PERIOD, np.pi / PERIOD, 0, PERIOD),
    "MG": (np.sqrt(2) * PERIOD, 0, PERIOD / np.sqrt(2), PERIOD / np.sqrt(2)),
}


def calculate_frequency(frequency):
    k0 = 2 * np.pi * frequency / C_REFERENCE
    cylinder = at.AcousticTMatrixC.cylinder(
        [0], MMAX, k0, RADIUS, materials=[HARD, AIR])
    result = []
    for row_period, k_tangent, shift, distance in SEGMENTS.values():
        row = cylinder.latticeinteraction.solve(row_period, k_tangent)
        orders = np.arange(-N_DIFF, N_DIFF + 1)
        k_row = k_tangent + orders * 2 * np.pi / row_period
        # from_array permutes SCW axes: in the resulting S-matrix, x is the
        # cylinder axis, y the row direction, and z the stacking direction.
        basis = at.ScalarPlaneWaveBasisByComp.default(
            np.column_stack([np.zeros(k_row.size), k_row]))
        sm = at.AcousticSMatrices.from_array(row, basis)
        half_step = at.AcousticSMatrices.propagation(
            .5 * np.array([0, shift, distance]), basis, k0, AIR)
        # The diagonal path uses laterally shifted rows. Keeping this phase is
        # essential for the primitive square-lattice period along [110].
        cell = at.AcousticSMatrices.stack([half_step, sm, half_step])
        kn, _ = cell.bands_kz(distance)
        result.append(np.asarray(kn * distance / np.pi, dtype=complex))
    return result


def main():
    args = options(__doc__)
    intervals = [(50, 1400, 900), (1400, 1450, 100), (1450, 1635, 100),
                    (1635, 1680, 100), (1680, 1980, 100), (1980, 2040, 100),
                    (2040, 2440, 400), (2440, 2460, 100), (2460, 2700, 200)]
    frequencies = np.unique(np.concatenate([np.linspace(a, b, n) for a, b, n in intervals]))
    # Grazing diffraction thresholds may make a transfer matrix ill-conditioned.
    # The saved complex values allow inspection of the propagating-mode filter.
    raw = np.array(parallel_map(calculate_frequency, frequencies, args.jobs))
    #np.savez_compressed(args.output / "Figure_7_bands.npz", frequency_hz=frequencies,
    #                    q_GX=raw[:, 0], q_XM=raw[:, 1], q_MG=raw[:, 2],
    #                    lattice_constant_m=PERIOD, radius_m=RADIUS,
    #                    mmax=MMAX, diffraction_orders_each_side=N_DIFF, imag_tol=IMAG_TOL)
    path, fplot, segment_ids = [], [], []
    for i, frequency in enumerate(frequencies):
        for segment in range(3):
            q = raw[i, segment]
            q = np.abs(q[np.isfinite(q) & (np.abs(q.imag) < IMAG_TOL)].real)
            # Principal logarithms give +/- BZ-edge representatives; reciprocal
            # +/- partners are folded onto the irreducible path.
            q = np.unique(np.round(q[q <= 1.0001], 10))
            s = q if segment == 0 else (1 + q if segment == 1 else 3 - q)
            path.extend(s)
            fplot.extend(np.full(q.size, frequency))
            segment_ids.extend(np.full(q.size, segment))
    path, fplot = np.asarray(path), np.asarray(fplot)

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.scatter(path, fplot / 1000, s=2, color="C0", rasterized=True)
    for x in (1, 2):
        ax.axvline(x, color="0.4", lw=.8)
    ax.set(xlim=(0, 3), ylim=(.05, 2.7), xlabel=r"$\mathbf{k}_{\parallel}$",
           ylabel="Frequency (kHz)")
    ax.set_xticks([0, 1, 2, 3], [r"$\Gamma$", "$X$", "$M$", r"$\Gamma$"])
    diameter = 2 * RADIUS
    right = ax.secondary_yaxis("right", functions=(
        lambda f_khz: 2 * np.pi * f_khz * 1000 * diameter / C_REFERENCE,
        lambda ka: ka * C_REFERENCE / (2 * np.pi * diameter) / 1000))
    right.set_ylabel(r"Size parameter $ka$")
    ax.grid(alpha=.2)
    plt.show()
    #save_figure(fig, args.output, "Figure_7")


if __name__ == "__main__":
    main()
