"""Figure 5: multilayered sphere and cone.

Run: python Figure_5.py --jobs n_jobs
n_jobs is the number of Joblib workers; -1 uses all available CPUs (default)

The FEM solutions are supplied as tables; this script does not run COMSOL.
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

SPHERE_RADII = [0.005, 0.015, 0.020]  # Outer radii of the layers in m.
CONE_RADIUS = 0.005                   # Base radius; diameter and height = 0.01 m.

background = at.AcousticMaterial(rho=RHO_BACKGROUND, c=C_BACKGROUND)

def sphere_materials(lossless=False):
    values = [(1050 + 50j, 2350 - 1100j, 0),
              (2331 + 100j, 8490 - 1400j, 5660 - 500j),
              (2230 + 80j, 5661 - 1200j, 3392 - 1000j)]
    if lossless:
        values = [tuple(np.real(v) for v in row) for row in values]
    return [at.AcousticMaterial(*row) for row in values] + [background]

def sphere_cross_sections(item):
    frequency, lossless = item
    sphere = at.AcousticTMatrix.sphere(
        8, 2 * np.pi * frequency / C_REFERENCE, SPHERE_RADII,
        materials=sphere_materials(lossless))
    return sphere.xs_sca_avg, sphere.xs_ext_avg


def main():
    args = options(__doc__)
    frequency = np.linspace(5000, 25500, 2001)
    frequency_lossless = np.linspace(5000, 25500, 201)
    absorbing = np.array(parallel_map(sphere_cross_sections,
                         [(f, False) for f in frequency], args.jobs))
    lossless = np.array(parallel_map(sphere_cross_sections,
                        [(f, True) for f in frequency_lossless], args.jobs))
    e_sphere = relative_difference(lossless[:, 0], lossless[:, 1])

    cone_frequency, matrices, material = load_tmatrices("cone.hdf5")

    def cone_cross_sections(item):
        f, T = item
        k0 = 2 * np.pi * f / C_REFERENCE
        inc = at.plane_wave_scalar([0, 0, 1], k0=k0, material=material)
        raw = at.AcousticTMatrix(T, k0=k0, material=material).xs(inc)
        corrected = enforce_constraints(T)
        physical = at.AcousticTMatrix(corrected, k0=k0, material=material).xs(inc)
        return (*raw, *physical)

    cone = np.array(parallel_map(cone_cross_sections, zip(cone_frequency, matrices), args.jobs))
    e_cone = relative_difference(cone[:, 0], cone[:, 1])
    e_cone_corrected = relative_difference(cone[:, 2], cone[:, 3])
    fem_sphere = np.loadtxt(ROOT / "comsol_multilayered_sphere.txt")
    fem_cone = np.loadtxt(ROOT / "comsol_cone.txt")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    a, b, c, d = axes[0, 0], axes[1, 0], axes[0, 1], axes[1, 1]
    size = lambda f, diameter: 2 * np.pi * f * diameter / C_BACKGROUND
    sphere_area = np.pi * SPHERE_RADII[-1] ** 2
    a.plot(size(frequency, .04), absorbing[:, 1] / sphere_area, label="Ext (at)")
    a.plot(size(frequency, .04), absorbing[:, 0] / sphere_area, "--", label="Sca (at)")
    a.plot(size(fem_sphere[:, 0], .04), fem_sphere[:, 2], "o", ms=4, label="Ext (FEM)")
    a.plot(size(fem_sphere[:, 0], .04), fem_sphere[:, 1], "s", ms=4, label="Sca (FEM)")
    a.set_ylabel("Efficiency")
    a.legend(fontsize=9)
    b.semilogy(size(frequency_lossless, .04), np.ma.masked_less_equal(e_sphere, 0), color="C1")
    b.set_ylabel(r"$e_{\rm cs}$")
    b.set_xlabel(r"Size parameter $ka$")

    cone_area = np.pi * CONE_RADIUS ** 2
    c.plot(size(cone_frequency, .01), cone[:, 0] / cone_area, color="C1", label="at + FEM")
    c.plot(size(cone_frequency, .01), cone[:, 2] / cone_area, "--", color="C3",
           label="at + FEM, corrected")
    c.plot(size(fem_cone[:, 0], .01), fem_cone[:, 1], "s", ms=3, color="C1", label="FEM")
    c.set_ylabel("Scattering efficiency")
    c.legend(fontsize=9)
    d.semilogy(size(cone_frequency, .01), np.ma.masked_less_equal(e_cone, 0),
               color="C1", label="Before correction")
    d.semilogy(size(cone_frequency, .01), np.ma.masked_less_equal(e_cone_corrected, 0),
               "--", color="C3", label="After correction")
    d.set_ylabel(r"$e_{\rm cs}$")
    d.set_xlabel(r"Size parameter $ka$")
    d.legend(fontsize=9)
    for ax, label in zip((a, b, c, d), "abcd"):
        ax.text(-.10, 1.02, f"({label})", transform=ax.transAxes, va="bottom")
    for ax, diameter in ((a, .04), (c, .01)):
        top_frequency_axis(ax, diameter, C_BACKGROUND).set_xlabel(r"Frequency $\omega/(2\pi)$ (kHz)")
    plt.show()
    #save_figure(fig, args.output, "Figure_5")

if __name__ == "__main__":
    main()
