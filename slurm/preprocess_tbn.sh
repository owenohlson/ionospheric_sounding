#!/bin/bash
#SBATCH --job-name=preprocess_tbn
#SBATCH --account=def-peterdri
#SBATCH --output=out/preprocess_tbn.out
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=10:00:00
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
# where the job was submitted (submit from slurm/: cd slurm && sbatch preprocess_tbn.sh), or from this
# script's folder when it is run with bash.
HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
if [[ -d "$HERE/tools" ]]; then ROOT=$HERE; else ROOT=$(cd "$HERE/.." && pwd); fi
[[ -d "$ROOT/tools" ]] || { echo "No tools/ folder next to $HERE: submit from the slurm folder"; exit 1; }
source "$ROOT/lwa_env/bin/activate"
cd "$ROOT/tools"

# Run script
python preprocess_tbn.py /home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010274515 --output=../data/060287_010274515_preprocessed.dat --report-only

python preprocess_tbn.py /home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010274635 --output=../data/060287_010274635_preprocessed.dat --report-only

python preprocess_tbn.py /home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010274747 --output=../data/060287_010274747_preprocessed.dat --report-only

python preprocess_tbn.py /home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010274866 --output=../data/060287_010274866_preprocessed.dat --report-only

python preprocess_tbn.py /home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010274978 --output=../data/060287_010274978_preprocessed.dat --report-only

python preprocess_tbn.py /home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010275122 --output=../data/060287_010275122_preprocessed.dat --report-only

python preprocess_tbn.py /home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010275234 --output=../data/060287_010275234_preprocessed.dat --report-only

python preprocess_tbn.py /home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010275353 --output=../data/060287_010275353_preprocessed.dat --report-only

python preprocess_tbn.py /home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010275465 --output=../data/060287_010275465_preprocessed.dat --report-only

python preprocess_tbn.py /home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010275584 --output=../data/060287_010275584_preprocessed.dat --report-only

