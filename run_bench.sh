#!/bin/bash

##################### SLURM (do not change) v  #####################
#SBATCH --export=ALL
#SBATCH --job-name="swiftpack-bench"
#SBATCH --nodes=1
#SBATCH --output="swiftpack-bench.%j.%N.out"
#SBATCH -t 00:45:00
##################### SLURM (do not change) ^  #####################

# create python virtual environment
python3 -m venv $(pwd)/.venv
source $(pwd)/.venv/bin/activate
pip install -r $(pwd)/requirements.txt
# mkdir -p $(pwd)/plots

export NUMBA_NUM_THREADS=20

# 2MM benchmark plots (README results)
python3 $(pwd)/benchmarks/2mm_numba_bench.py 512 $(pwd)/doc/2mm_numba_bench_512.png
# comment out, if you want to run N=1024
# python3 $(pwd)/benchmarks/2mm_numba_bench.py 1024 $(pwd)/doc/2mm_numba_bench_1024.png

# baseline animations (GIF backups for README, needs Pillow)
python3 $(pwd)/doc/visual/make_gifs.py $(pwd)/doc/visual/gifs

# 2MM roofline (output: demos/roofline_output/)
python3 $(pwd)/demos/run_roofline.py $(pwd)/benchmarks/2mm_numba_bench.py --n 2mm=512
# comment out, if you want to run N=1024
# python3 $(pwd)/demos/run_roofline.py $(pwd)/benchmarks/2mm_numba_bench.py --n 2mm=1024
