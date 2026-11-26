# Supporting code and data for the acoustotreams manuscript

Python scripts and precomputed data for reproducing the figures and code examples of the manuscript:

[N. Ustimenko, and C. Rockstuhl, acoustotreams -- A Python package for acoustic-wave scattering based on the T-matrix method, arXiv 2606.22573 (2026).](https://arxiv.org/abs/2606.22573)

## Requirements

Use Python 3.9-3.13 on Linux and macOS. On Windows, use Python 3.9-3.12 and NumPy 1.x.

Use `requirements.txt` to install all the necessary dependencies. 

## Running the scripts

Keep the scripts, `common.py`, and all supplied data files in the same directory. Open a terminal in that directory before running the commands. The listing scripts use relative paths to the HDF5 files.

For a short example, run

```bash
python Listing_3_6_1.py
```

The figure scripts accept `--jobs` to select the number of Joblib worker processes. For example,

```bash
python Figure_4.py --jobs 4
```

Use `--jobs 1` for serial execution. The default, `--jobs -1`, uses all CPUs available to Joblib. The shared helper limits BLAS threads inside worker processes to avoid nested parallelism.

### Displaying and saving figures

The figure scripts currently display their plots using `plt.show()`. Automatic saving is available through the commented `save_figure` call near the end of each script.

To save a figure as PDF and PNG, uncomment that call and place it before `plt.show()`. 

The default output directory is `results` beside the scripts. With saving enabled, select another directory through `--output`.

## Figure scripts

| File | Description |
| --- | --- |
| `Figure_4.py` | The prolate-spheroid benchmark in 4. |
| `Figure_5.py` | Figure 5. |
| `Figure_6.py` | Figure 6 and to measure the field-evaluation time. |
| `Figure_7.py` | Figure 7. |
| `Figure_8.py` | The cone diagnostics in Figure J.8. |

## Listing scripts

| File | Description |
| --- | --- |
| `Listing_3_2.py` | The material-definition example in Subsec. 3.2. |
| `Listing_3_4.py` | The basis-set examples in Subsec. 3.4. |
| `Listing_3_5.py` | The rotation example in Subsec. 3.5. |
| `Listing_3_6_1.py` | The single-scatterer examples in Subsubsec. 3.6.1. |
| `Listing_3_6_2.py` | The multiple-scattering example in Subsubsubec. 3.6.2.|
| `Listing_3_7.py` | The S-matrix example in Subsec. 3.7. |

## Shared helper

`common.py` contains functions for loading HDF5 files with the T-matrices, selecting frequencies, running parallel calculations, enforcing reciprocity and energy conservation, evaluating relative errors, and preparing figures.

## Precomputed data

| File | Description |
| --- | --- |
| `cone.hdf5` | FEM-derived T-matrix of the cone used by Figures 5 and 8 and Listings 3.6.1, 3.6.2, and 3.7. |
| `cone_17500Hz_lmax9.hdf5` | FEM-derived T-matrix of the cone at 17.5 kHz used in Figure 6. |
| `spheroid_fem.hdf5` | FEM-derived T-matrix of the prolate spheroid used in Figure 4. |
| `spheroid_pswf.hdf5` | PSWF-derived T-matrix of the prolate spheroid used in Figure 4. |
| `spheroid_reference.npz` | Precomputed direct PSWF reference results for the prolate spheroid, including scattering and extinction cross sections, the complex forward-scattering amplitude, and expansion parameters. |
| `comsol_multilayered_sphere.txt` | Precomputed scattering and extinction efficiencies of the multilayered sphere for Figure 5 using COMSOL Multiphysics. The columns contain frequency in Hz, scattering efficiency, and extinction efficiency. |
| `comsol_cone.txt` | Precomputed scattering and extinction efficiencies of the cone for Figure 5 using COMSOL Multiphysics. The columns contain frequency in Hz, and scattering efficiency. |

The HDF5 files store the T-matrix as `tmatrix[frequency, outgoing_mode, incident_mode]`. The datasets `modes/l` and `modes/m` specify spherical-wave indices in ascending degree, with orders `m = -l, ..., l`. Frequency units are recorded on the `frequency` dataset. The files also include background-material parameters and scatterer metadata.

The figure scripts load the supplied FEM and PSWF results directly. Generation of those input solutions is described in the manuscript.

## Physical conventions

Distances are in metres, frequencies in hertz, mass densities in kg/m<sup>3</sup>, and wave speeds in m/s. The reference wavenumber is `k0 = 2 * pi * frequency / 343`, while the wavenumber in the background fluid depends on its sound speed. The fields use the time dependence `exp(-i * omega * t)`. Pressure-field examples use an incident amplitude of 1 Pa.

## Declaration of generative AI and AI-assisted technologies

OpenAI ChatGPT (5.6-Sol and 6.1-Sol) was used in order to assist with the creation, development, and debugging of these scripts. After using this tool, the content was reviewed and edited as needed.

## Citation

When using these scripts or data, please cite the accompanying manuscript.

[N. Ustimenko, and C. Rockstuhl, acoustotreams -- A Python package for acoustic-wave scattering based on the T-matrix method, arXiv 2606.22573 (2026).](https://arxiv.org/abs/2606.22573)

```bibtex
@misc{Ustimenko2026Acoustotreams,
  author = {Ustimenko, Nikita and Rockstuhl, Carsten},
  title = {{acoustotreams} -- A Python package for acoustic-wave scattering
           based on the {T}-matrix method},
  year = {2026},
  eprint = {2606.22573},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2606.22573}
}
```

The manuscript gives the references for the FEM models, PSWF solution, and rigid-cylinder band-structure benchmark.
