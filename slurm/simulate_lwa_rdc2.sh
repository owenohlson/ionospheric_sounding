#!/bin/bash
#SBATCH --job-name=simulate_lwa_rdc2
#SBATCH --account=def-peterdri
#SBATCH --output=out/simulate_lwa_rdc2.out
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=onohlson@gmail.com

set -euo pipefail

unset PYTHONPATH
unset PYTHONHOME

module purge
module load StdEnv/2023
module load python/3.11
module load scipy-stack
module load gsl
module load fftw
module load hdf5

export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl"
export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

#Virtual environment
# The project folder holds tools/, slurm/, data/, plots/ and lwa_env/ side by side. It is found from
# where the job was submitted (submit from slurm/: cd slurm && sbatch simulate_lwa_rdc2.sh), or from this
# script's folder when it is run with bash.
HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
if [[ -d "$HERE/tools" ]]; then ROOT=$HERE; else ROOT=$(cd "$HERE/.." && pwd); fi
[[ -d "$ROOT/tools" ]] || { echo "No tools/ folder next to $HERE: submit from the slurm folder"; exit 1; }
source "$ROOT/lwa_env/bin/activate"
cd "$ROOT/tools"

# Run script
python simulate_lwa_rdc2.py \
  --output ../data/sim_dd_box_rdc2.h5 \
  --scenario box \
  --frames 100 \
  --max-channels 0 \
  --bad-stands status \
  --pol=x

python simulate_lwa_rdc2.py \
  --output ../data/sim_dd_angle_rdc2.h5 \
  --scenario angle \
  --frames 100 \
  --max-channels 0 \
  --bad-stands status \
  --pol=x

python simulate_lwa_rdc2.py \
  --output ../data/sim_dd_multi_rdc2.h5 \
  --scenario multi \
  --frames 100 \
  --max-channels 0 \
  --bad-stands status \
  --pol=x

python simulate_lwa_rdc2.py \
  --output ../data/sim_dd_amplitude_rdc2.h5 \
  --scenario amplitude \
  --frames 100 \
  --max-channels 0 \
  --bad-stands status \
  --pol=x
