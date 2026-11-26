"""Small shared helpers for the manuscript reproduction scripts."""

import argparse
from pathlib import Path

import acoustotreams as at
import h5py
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed, parallel_config

ROOT = Path(__file__).resolve().parent
C_REFERENCE = 343.0  # acoustotreams defines k0 = omega / (343 m/s).


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--jobs", type=int, default=-1,
                        help="Joblib workers; -1 uses all available CPUs (default).")
    parser.add_argument("--output", type=Path, default=ROOT / "results",
                        help="Output directory (default: results, or results_quick).")
    return parser.parse_args()


def parallel_map(function, items, jobs):
    # Limit BLAS threads inside each process to avoid nested parallelism.
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=jobs)(delayed(function)(item) for item in items)

def modes(lmax):
    lm = [(ell, m) for ell in range(lmax + 1) for m in range(-ell, ell + 1)]
    return np.array(lm, dtype=int).T


def reciprocity_matrix(lmax):
    ell, m = modes(lmax)
    lookup = {(int(l), int(mm)): i for i, (l, mm) in enumerate(zip(ell, m))}
    J = np.zeros((m.size, m.size))
    for i, (l, mm) in enumerate(zip(ell, m)):
        J[i, lookup[(int(l), -int(mm))]] = (-1.0) ** int(mm)
    return J


def symmetrized_matrix(T, centrosymmetric=False):
    """A_sym, with the optional inversion projection used for the spheroid."""
    lmax = int(round(np.sqrt(T.shape[0]))) - 1
    J = reciprocity_matrix(lmax)
    A = J @ (np.eye(T.shape[0]) + 2 * T)
    A = 0.5 * (A + A.T)
    if centrosymmetric:
        ell, _ = modes(lmax)
        parity = (-1.0) ** ell
        A = 0.5 * (A + parity[:, None] * A * parity[None, :])
    return A


def enforce_constraints(T, centrosymmetric=False):
    """Appendix I: reciprocal, lossless polar correction.

    The supplied cone is already axially symmetric and satisfies axial mirrors
    to numerical precision, so A_geom is approximated by A_sym, as in Appendix J.
    For a spheroid, even and odd parity blocks are processed independently.
    This reduces constraint residuals; it is not an estimate of solution error.
    """
    lmax = int(round(np.sqrt(T.shape[0]))) - 1
    J = reciprocity_matrix(lmax)
    A = symmetrized_matrix(T, centrosymmetric)
    ell, _ = modes(lmax)
    blocks = [np.arange(T.shape[0])]
    if centrosymmetric:
        blocks = [np.flatnonzero(ell % 2 == p) for p in (0, 1)]
    unitary = np.zeros_like(A)
    for indices in blocks:
        if indices.size == 0:
            continue
        U, q, Vh = np.linalg.svd(A[np.ix_(indices, indices)])
        # These datasets have nonsingular A. A rank-deficient input would need
        # a symmetry-preserving Takagi completion, which is outside this example.
        if q[-1] <= 1e-12 * max(1.0, q[0]):
            raise ValueError("Singular polar factor: a symmetric unitary completion is needed.")
        unitary[np.ix_(indices, indices)] = U @ Vh
    return 0.5 * (J @ unitary - np.eye(T.shape[0]))


def relative_difference(a, b):
    """Equation (51), also used for benchmark comparisons of positive cross sections."""
    a, b = np.broadcast_arrays(a, b)
    denominator = np.maximum(a, b)
    out = np.full(a.shape, np.nan, dtype=float)
    np.divide(np.abs(a - b), denominator, out=out, where=denominator > 0)
    return out


def load_tmatrices(filename):
    """Read the documented HDF5 schema; reject ambiguous frequencies/mode ordering."""
    path = ROOT / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}. See MISSING_FILES.md for the required input.")
    with h5py.File(path, "r") as f:
        T = np.asarray(f["tmatrix"], dtype=complex)
        frequencies = np.asarray(f["frequency"], dtype=float)
        ell = np.asarray(f["modes/l"], dtype=int)
        m = np.asarray(f["modes/m"], dtype=int)
        rho = np.asarray(f["embedding/density"], dtype=float).ravel()
        c = np.asarray(f["embedding/speed_of_sound"], dtype=float).ravel()
        unit = f["frequency"].attrs.get("unit", "")
    if isinstance(unit, bytes):
        unit = unit.decode()
    if unit != "Hz":
        raise ValueError(f"{path.name}: frequency unit must be Hz.")
    n = ell.size
    lmax = int(round(np.sqrt(n))) - 1
    if T.shape != (frequencies.size, n, n) or (lmax + 1) ** 2 != n:
        raise ValueError(f"{path.name}: inconsistent frequency/mode/matrix dimensions.")
    if not np.array_equal(np.stack([ell, m]), modes(lmax)):
        raise ValueError(f"{path.name}: use complete modes ordered by l, then m=-l,...,l.")
    if not np.isfinite(T).all() or not np.isfinite(frequencies).all():
        raise ValueError(f"{path.name}: nonfinite matrix values or frequencies.")
    if frequencies.size == 0 or np.any(frequencies <= 0) or np.any(np.diff(frequencies) <= 0):
        raise ValueError(f"{path.name}: frequencies must be positive and strictly increasing.")
    if rho.size == 0 or c.size == 0 or not np.allclose(rho, rho[0]) or not np.allclose(c, c[0]):
        raise ValueError(f"{path.name}: these examples require a constant real background.")
    return frequencies, T, at.AcousticMaterial(rho=rho[0], c=c[0])


def frequency_index(frequencies, frequency):
    index = np.flatnonzero(np.isclose(frequencies, frequency, rtol=0, atol=1e-7))
    if index.size != 1:
        raise ValueError(f"Expected exactly one matrix at {frequency:g} Hz.")
    return int(index[0])


def top_frequency_axis(ax, diameter, c):
    # The horizontal size parameter is k * diameter, not k * radius.
    return ax.secondary_xaxis("top", functions=(
        lambda ka: ka * c / (2 * np.pi * diameter) / 1000,
        lambda f_khz: f_khz * 1000 * 2 * np.pi * diameter / c,
    ))


def save_figure(fig, output, name):
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output / (name + '.pdf')}")