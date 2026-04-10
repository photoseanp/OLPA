#OpenFF Ligand Parametrization for Gromacs

Reads an SDF file, parametrizes each molecule with the OpenFF force field,
and writes one folder per ligand containing Gromacs-ready files.

##Usage

Terminal

1. Create the virtual environment and install all dependencies

bash setup_env.sh (Unix)

setup_env.bat (Windows)

2. Activate the environment

conda activate openff_env

3. Run parametrization

python parametrize.py example.sdf --outdir output

4. [Optionally] run verification of created files

python parametrize.py verify example.sdf --outdir 

###NB on coordinates

Coordinates are read from the SDF via RDKit (`removeHs=False`).
No minimization or conformation generation is performed.
Note that example mols are registered as 2D, though they are actually 3D

###NB on output

While compiling warning message:

'Warning: molecule is tagged as 2D, but at least one Z coordinate is not zero. Marking the mol as 3D.'

appears, because input mols are registered as 2D, while containing parameters for 3D geometry

Also warning message:

'.py:1119: FutureWarning: `torch.distributed.reduce_op` is deprecated, please use `torch.distributed.ReduceOp` instead if isinstance(obj, functools._lru_cache_wrapper) and obj.__module__.startswith("openff.interchange"):'

appears, because of PyTorch (that is not needed here) bug.

You can comment first line in **def main()** to show such messages or comment it to make output cleaner.

###Requirements

See `requirements.txt`.  
All installed automatically by `setup_env.sh`.
