"""Figure 4: spheroid benchmark using precomputed FEM and PSWF inputs.

Run: python Figure_4.py --jobs n_jobs
n_jobs is the number of Joblib workers; -1 uses all available CPUs (default)

This script does not generate a PSWF solution or reconstruct its T-matrix.
"""
from pathlib import Path

import acoustotreams as at
import matplotlib.pyplot as plt
import numpy as np

from common import (enforce_constraints,
                    load_tmatrices, options, parallel_map, relative_difference,
                    save_figure, top_frequency_axis)

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, 
                     "font.size": 11, "axes.labelsize": 12})

ROOT = Path(__file__).resolve().parent
C_REFERENCE = at.AcousticMaterial().c  # acoustotreams defines k0 = omega / (343 m/s).
RHO_BACKGROUND = 1000.0
C_BACKGROUND = 100 * np.sqrt(21.0)

MINOR_RADIUS = .005
MAJOR_DIAMETER = .015  # The manuscript denotes full axis lengths by a_x and a_z.


def main():
    args = options(__doc__)
    f_fem, T_fem, material = load_tmatrices("spheroid_fem.hdf5")
    f_pswf, T_pswf, pswf_material = load_tmatrices("spheroid_pswf.hdf5")
    with np.load(ROOT / "spheroid_reference.npz", allow_pickle=False) as data:
        frequency = np.asarray(data["frequency_hz"], dtype=float)
        reference_sca = np.asarray(data["sigma_sca"], dtype=float)
        reference_ext = np.asarray(data["sigma_ext"], dtype=float)

    def calculate(i):
        k0 = 2 * np.pi * frequency[i] / C_REFERENCE
        inc = at.plane_wave_scalar([0, 0, 1], k0=k0, material=material)
        result = []
        for lmax in (10, 11):
            n = (lmax + 1) ** 2
            for matrices in (T_fem, T_pswf):
                result.extend(at.AcousticTMatrix(matrices[i, :n, :n], k0=k0, material=material).xs(inc))
        corrected = enforce_constraints(T_fem[i, :121, :121], centrosymmetric=True)
        result.extend(at.AcousticTMatrix(corrected, k0=k0, material=material).xs(inc))
        return result

    indices = np.arange(frequency.size)
    result = np.array(parallel_map(calculate, indices, args.jobs))
    frequency = frequency[indices]
    reference_sca, reference_ext = reference_sca[indices], reference_ext[indices]
    area = np.pi * MINOR_RADIUS ** 2
    ka = 2 * np.pi * frequency * MAJOR_DIAMETER / C_BACKGROUND

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    a, b, c = axes
    a.plot(ka, reference_sca / area, "o-", label="PSWFs")
    a.plot(ka, result[:, 0] / area, "s--", color="C1", label="at + FEM")
    a.plot(ka, result[:, 2] / area, "d:", color="C2", label="at + PSWFs")
    a.set_ylabel("Scattering efficiency")
    a.legend(fontsize=9)
    for column, style, color, label in (
        (0, "s-", "C1", "FEM, lmax=10"), (4, "s--", "C3", "FEM, lmax=11"),
        (2, "d-", "C2", "PSWF, lmax=10"), (6, "d:", "C4", "PSWF, lmax=11"),
    ):
        error = relative_difference(result[:, column], reference_sca)
        b.semilogy(ka, np.ma.masked_less_equal(error, 0), style, color=color, label=label)
    b.set_ylabel("Relative error")
    b.legend(fontsize=8)
    for sca, ext, style, color, label in (
        (reference_sca, reference_ext, "o-", "C0", "Direct PSWF"),
        (result[:, 0], result[:, 1], "s-", "C1", "FEM, before"),
        (result[:, 8], result[:, 9], "s--", "C3", "FEM, after"),
        (result[:, 2], result[:, 3], "d-", "C2", "PSWF T-matrix"),
    ):
        c.semilogy(ka, np.ma.masked_less_equal(relative_difference(sca, ext), 0),
                   style, color=color, label=label)
    c.set_ylabel(r"$e_{\rm cs}$")
    c.legend(fontsize=8)
    for ax, label in zip(axes, "abc"):
        ax.set_xlabel(r"Size parameter $ka_z$")
        top_frequency_axis(ax, MAJOR_DIAMETER, C_BACKGROUND).set_xlabel(r"Frequency $\omega/(2\pi)$ (kHz)")
        ax.text(-.10, 1.02, f"({label})", transform=ax.transAxes, va="bottom")
    plt.show()
    #save_figure(fig, args.output, "Figure_4") 

if __name__ == "__main__":
    main()
