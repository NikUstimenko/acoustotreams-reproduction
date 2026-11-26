"""Figure J.8: cone unitarity, energy, reciprocity, and mirror residuals.

Run: python Figure_8.py --jobs n_jobs
n_jobs is the number of Joblib workers; -1 uses all available CPUs (default)

The maximum mirror residual is printed, not plotted.
"""

import matplotlib.pyplot as plt
import numpy as np

from common import (enforce_constraints, load_tmatrices, options,
                    parallel_map, reciprocity_matrix, save_figure,
                    symmetrized_matrix, top_frequency_axis)

C_BACKGROUND = 100 * np.sqrt(21.0)
CONE_RADIUS = 0.005

def errors(T):
    lmax = int(round(np.sqrt(T.shape[0]))) - 1
    J = reciprocity_matrix(lmax)
    norm = np.linalg.norm(T, "fro")
    energy = np.linalg.norm(T.conj().T @ T + .5 * (T + T.conj().T), "fro") / norm
    reciprocity = .5 * np.linalg.norm(J @ T - (J @ T).T, "fro") / norm
    # In this scalar complex spherical-harmonic basis the xz mirror is M = J.
    mirror = np.linalg.norm(T - J @ T @ J, "fro") / norm
    return energy, reciprocity, mirror


def calculate(T):
    A = symmetrized_matrix(T)
    q = np.linalg.svd(A, compute_uv=False)
    e_unitary = np.sqrt(np.sum((q ** 2 - 1) ** 2))
    raw = errors(T)
    corrected = errors(enforce_constraints(T))
    return e_unitary, *raw, *corrected


def main():
    args = options(__doc__)
    frequency, matrices, _ = load_tmatrices("cone.hdf5")
    result = np.array(parallel_map(calculate, matrices, args.jobs))

    ka = 2 * np.pi * frequency * 2 * CONE_RADIUS / C_BACKGROUND

    fig, axes = plt.subplots(2, 1, figsize=(6, 6), sharex=True, layout="constrained")
    axes[0].semilogy(ka, result[:, 0], color="C2", label=r"$e_{\rm un}(A_{\rm sym})$")
    axes[0].set_ylabel("Unitarity error")
    axes[0].legend()
    for column, color, label in ((1, "C0", r"$e_{\rm en}$"), (2, "C1", r"$e_{\rm rec}$")):
        axes[1].semilogy(ka, result[:, column], color=color, label=label + ", before")
        axes[1].semilogy(ka, result[:, column + 3], "--", color=color, label=label + ", after")
    axes[1].set_xlabel(r"Size parameter $ka$")
    axes[1].set_ylabel(r"$T$-matrix errors")
    axes[1].legend(fontsize=9, ncol=2)
    top_frequency_axis(axes[0], .01, C_BACKGROUND).set_xlabel(r"Frequency $\omega/(2\pi)$ (kHz)")
    for ax, label in zip(axes, "ab"):
        ax.text(-.10, 1.02, f"({label})", transform=ax.transAxes, va="bottom")
    #save_figure(fig, args.output, "Figure_8")
    print(f"Maximum full-matrix mirror residual: {result[:, 3].max():.12g}")
    plt.show()


if __name__ == "__main__":
    main()
