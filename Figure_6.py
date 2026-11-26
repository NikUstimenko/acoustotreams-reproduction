"""Figure 6: SSW/SCW fields of a sphere-cone chain and truncation checks.

Run: python Figure_6.py --jobs n_jobs
n_jobs is the number of Joblib workers; -1 uses all available CPUs (default)

All pressures correspond to incident amplitude 1 Pa. The expensive field
evaluation is parallelized over rows of the spatial grid. Points inside the
circumscribing spheres of the unit cell are excluded; the periodic copies do not
reach into the plotted cell |z| <= L/2, so they need no separate check.
"""

import time

import acoustotreams as at
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

from common import (frequency_index, load_tmatrices,
                    options, parallel_map, save_figure)

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,
                     "font.size": 11, "axes.labelsize": 12})

C_REFERENCE = at.AcousticMaterial().c  # acoustotreams defines k0 = omega / (343 m/s).
RHO_BACKGROUND = 1000.0
C_BACKGROUND = 100 * np.sqrt(21.0)

FREQUENCY = 17500.0
kz = 0.1 * 2 * np.pi * FREQUENCY / C_BACKGROUND
PERIOD = .035
POSITIONS = np.array([[-.0085, 0, -.0075], [.0085, 0, .0075]])
RADII = np.array([.0065, .0075])  # Radii of the circumscribing spheres
PROBE = np.array([.0165, 0, .007])

background = at.AcousticMaterial(rho=RHO_BACKGROUND, c=C_BACKGROUND)
lattice = at.Lattice(PERIOD)

def make_chain(cone_matrix, lmax, kz):
    material = background
    k0 = 2 * np.pi * FREQUENCY / C_REFERENCE
    k = material.ks(k0)
    sphere = at.AcousticTMatrix.sphere(
        lmax, k0, RADII[0],
        materials=[at.AcousticMaterial(7000 + 150j, 100 - 10j, 30 - 10j), material])
    n = (lmax + 1) ** 2
    cone = at.AcousticTMatrix(cone_matrix[:n, :n], k0=k0, material=material)
    chain = at.AcousticTMatrix.cluster([sphere, cone], POSITIONS).latticeinteraction.solve(lattice, kz)
    inc = at.plane_wave_scalar([np.sqrt(k * k - kz * kz), 0, kz], k0=k0, material=material)
    return chain, chain.sca(inc), inc, kz

def spherical_pressure(sca, r):
    basis = at.ScalarSphericalWaveBasis.default(0, positions=[r])
    return np.asarray(sca.expandlattice(basis=basis).pfield(r)).item()

def cylindrical_coefficients(chain, inc, cutoff, lmax, kz):
    basis = at.ScalarCylindricalWaveBasis.diffr_orders(
        kz=kz, mmax=lmax, lattice=at.Lattice(PERIOD),
        bmax=cutoff * lattice.reciprocal, nmax=2, positions=POSITIONS)
    tm = at.AcousticTMatrixC.from_array(chain, basis)
    return tm, tm.sca(inc)


def field_row(z, x, sca, tm, cylindrical=False):
    row = np.full(x.size, np.nan + 0j)
    points = np.column_stack([x, np.zeros(x.size), np.full(x.size, z)])
    valid = tm.valid_points(points, RADII)
    if np.any(valid):
        if cylindrical:
            row[valid] = np.asarray(sca.pfield(points[valid]))[:, 0]
        else:
            row[valid] = [spherical_pressure(sca, r) for r in points[valid]]
    return row


def draw_objects(ax):
    for shift in (-PERIOD, 0, PERIOD):
        x, _, z = POSITIONS[0]
        ax.add_patch(Circle((100 * x, 100 * (z + shift)), 100 * RADII[0],
                            fc="white", ec="black", lw=1.4))
        x, _, z = POSITIONS[1]
        ax.add_patch(Circle((100 * x, 100 * (z + shift)), 100 * RADII[1],
                            fc="white", ec="none"))
        vertices = 100 * np.array([[x, z + shift + .0075],
                                   [x - .005, z + shift - .0025],
                                   [x + .005, z + shift - .0025]])
        ax.add_patch(Polygon(vertices, fc="white", ec="black", lw=1.4))


def main():
    args = options(__doc__)

    frequencies, matrices, _ = load_tmatrices("cone_17500Hz_lmax9.hdf5")
    cone = matrices[frequency_index(frequencies, FREQUENCY)]

    lmax = 7
    chain, sca, inc, _ = make_chain(cone, lmax, kz)

    x = np.linspace(-.035, .035, 101)
    z = np.linspace(-PERIOD / 2, PERIOD / 2, 101)

    print(f"Figure 6: SSW field ({x.size} x {z.size}, lmax={lmax}).", flush=True)
    start = time.perf_counter()
    p_sph = np.array(parallel_map(lambda zz: field_row(zz, x, sca, chain), z, args.jobs))
    seconds_sph = time.perf_counter() - start

    print(f"Figure 6: SSW field complete ({seconds_sph:.2f} s); evaluating SCWs.", flush=True)
    tm_cyl, sca_cyl = cylindrical_coefficients(chain, inc, 4.1, lmax, kz)
    def combined_row(zz):
        row = field_row(zz, x, sca_cyl, tm_cyl, True)
        remaining = ~np.isfinite(row)
        row[remaining] = field_row(zz, x[remaining], sca, chain)
        return row
    start = time.perf_counter()
    p_combined = np.array(parallel_map(combined_row, z, args.jobs))
    seconds_combined = time.perf_counter() - start

    degrees = np.arange(1, 8)
    def probe_pressure(degree):
        _, coefficients, _, _ = make_chain(cone, int(degree), kz)
        return spherical_pressure(coefficients, PROBE)
    p_probe = np.array(parallel_map(probe_pressure, degrees, args.jobs))
    print("Figure 6: checking diffraction-order cutoffs.", flush=True)
    cutoffs = np.arange(2.1, 8.2, 1)
    # Field grids are parallelized; cutoff values are processed sequentially to
    # avoid nested worker pools and excessive memory use.
    phases = np.exp(1j * kz * PERIOD * np.arange(-1, 2))
    errors = []
    for cutoff in cutoffs:
        tm_cyl, coefficients = cylindrical_coefficients(chain, inc, float(cutoff), lmax, kz)
        p = np.array(parallel_map(lambda zz: field_row(zz, x, coefficients, tm_cyl, True), z, args.jobs))
        errors.append(np.nanmax(np.abs(p_sph.real - p.real)))
    errors = np.array(errors)

    def three_cells(p):
        # Drop duplicated cell boundaries while preserving Bloch phases.
        return np.concatenate([(phase * p)[:-1] for phase in phases], axis=0)
    z_plot = np.concatenate([(z + shift)[:-1] for shift in (-PERIOD, 0, PERIOD)])
    sph_plot, combined_plot = three_cells(p_sph).real, three_cells(p_combined).real
    lower = min(np.nanmin(sph_plot), np.nanmin(combined_plot))
    upper = max(np.nanmax(sph_plot), np.nanmax(combined_plot))

    fig = plt.figure(figsize=(9, 9), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[4, 1.2])
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    c, d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for ax, values in ((a, sph_plot), (b, combined_plot)):
        image = ax.pcolormesh(100 * x, 100 * z_plot, values, vmin=lower, vmax=upper,
                              shading="auto", cmap="inferno", rasterized=True)
        draw_objects(ax)
        ax.set(xlabel="x (cm)", ylabel="z (cm)", aspect="equal")
    for center, radius in zip(POSITIONS, RADII):
        for xx in (center[0] - radius, center[0] + radius):
            b.axvline(100 * xx, ls="--", color="0.6", lw=.7)
    a.plot(100 * PROBE[0], 100 * PROBE[2], "b.", ms=5)
    fig.colorbar(image, ax=[a, b], label=r"$\operatorname{Re}[p_{\rm sca}(\mathbf{r})]$ (Pa)", shrink=.8)
    c.plot(degrees, np.abs(p_probe), "o-")
    c.set(xlabel=r"$l_{\max}$", ylabel=r"$|p_{\rm sph}(\mathbf{r}_o)|$ (Pa)")
    d.semilogy(cutoffs, errors, "o-")
    d.set(xlabel=r"$b_{\max}L/(2\pi)$", ylabel=r"$e_{\rm pr}$ (Pa)")
    for ax, label in zip((a, b, c, d), "abcd"):
        if label in "ab":
            ax.text(.02, .96, f"({label})", transform=ax.transAxes, va="top", color="white")
        else:
            ax.text(-.10, 1.02, f"({label})", transform=ax.transAxes, va="bottom")
    plt.show()
    #save_figure(fig, args.output, "Figure_6")
    print(f"Field evaluation: SSW {seconds_sph:.2f} s; combined {seconds_combined:.2f} s.")


if __name__ == "__main__":
    main()
