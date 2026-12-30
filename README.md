# Commuting families of Hadamard matrices 5: defect jumps

**T. Banica and S. Pineda Montoya** (2026)

[Paper (PDF, 46 pages)](153.pdf) · [LaTeX source](153.tex) · [Code and reference files](code153/)

[Hexagon 2612.11663](https://hexagonmath.org/2612.11663v1) · [Zenodo 10.5281/zenodo.25772792](https://doi.org/10.5281/zenodo.25772792)

## How can the defect jump on a smooth circle?

The [opening example](153.pdf#page=1) is a circle of pairwise commuting matrices of order 9. The defect is the dimension of the space of infinitesimal Hadamard deformations, including those that change the row and column phases.

| Parameter | Defect | After dephasing |
| --- | ---: | ---: |
| $z\ne\pm1$ | 21 | 4 |
| $z=-1$ | 25 | 8 |
| $z=1$ | 33 | 16 |

A [cycle formula](153.pdf#page=4) explains both jumps. A cycle contributes exactly when its weights multiply to 1.

For two Fourier factors of order 5 at level 5, how many moments of the number of ones after random rephasing suffice? The sharp thresholds are 13 for the rational defect, 15 for the ordinary defect and 16 for the [full distribution](153.pdf#page=31).

## Reproducing the calculations

Use Python 3.10 or later with NumPy. Keep Python assertions enabled. The directory called `code5-5-6` in the paper is [code153/](code153/) here.

If needed, install NumPy in your Python environment with `python3 -m pip install numpy`.

Start in the repository root.

```sh
cd code153
python3 -B check.py
```

[check.py](code153/check.py) runs nine standard checks. Six additional scripts cover the separate calculations described in the paper. Run them from `code153/` and compare each output with the file of the same stem.

```sh
for name in descent splits subsets flux small_laws law25
do
    python3 -B "$name.py" > "$name.out" || exit 1
    diff -u "$name.txt" "$name.out" || exit 1
done
```

[law25.py](code153/law25.py) is the larger calculation. It treats $5^9$ inputs, recomputes the coefficients in [spectra.txt](code153/spectra.txt) and checks the moment thresholds. The [last table](code153/law25.txt) has 813 classes at degree 15 and 816 at degree 16.

### Optional CUDA runs

The CPU checks above work without a GPU. To repeat the GPU calculations, run the following in `code153/` with the NVIDIA CUDA toolkit. The reference device used `sm_86`. Adjust the architecture flag for your GPU. The spectral calculation reads [spectra.txt](code153/spectra.txt) from this directory.

```sh
nvcc -O3 -std=c++17 -arch=sm_86 cycles.cu -o cycles
./cycles > cycles.cuda.out
nvcc -O3 -std=c++17 -arch=sm_86 prime5_orbits.cu -o prime5_orbits
./prime5_orbits > prime5_orbits.cuda.out
nvcc -O3 -std=c++17 -arch=sm_86 spectral.cu -o spectral
./spectral > spectral.cuda.out
nvcc -O3 -std=c++17 -arch=sm_86 splits.cu -o splits
./splits > splits.cuda.out
nvcc -O3 -std=c++17 -arch=sm_86 flux.cu -o flux
./flux > flux.cuda.out
```

Compare the numerical results with the archived runs. Device names, timings and build notes may differ.

| CUDA program | Reference output |
| --- | --- |
| [cycles.cu](code153/cycles.cu) | [cycles.txt](code153/cycles.txt) |
| [prime5_orbits.cu](code153/prime5_orbits.cu) | [prime5_gpu.txt](code153/prime5_gpu.txt) |
| [spectral.cu](code153/spectral.cu) | [spectral.txt](code153/spectral.txt) |
| [splits.cu](code153/splits.cu) | [splits_gpu.txt](code153/splits_gpu.txt) |
| [flux.cu](code153/flux.cu) | [flux_gpu.txt](code153/flux_gpu.txt) |

## Building the paper

Run `pdflatex 153.tex` three times from the repository root to resolve the contents and cross-references. The [computational section](153.pdf#page=44) describes how the programs relate to the proofs.
