#!/bin/bash
#SBATCH --job-name=export_rdc2
#SBATCH --account=def-peterdri
#SBATCH --output=out/export_rdc2.out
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

# Virtual environment
# The project folder holds tools/, slurm/, data/, plots/ and lwa_env/ side by side. It is found from
# where the job was submitted (submit from slurm/: cd slurm && sbatch export_rdc2.sh), or from this
# script's folder when it is run with bash.
HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
if [[ -d "$HERE/tools" ]]; then ROOT=$HERE; else ROOT=$(cd "$HERE/.." && pwd); fi
[[ -d "$ROOT/tools" ]] || { echo "No tools/ folder next to $HERE: submit from the slurm folder"; exit 1; }
source "$ROOT/lwa_env/bin/activate"
cd "$ROOT/tools"

# Load station data
export LWA_SSMIF=$(pwd)/resources/ssmif/LD021_0001.tgz   # shipped in tools/resources

# Run script
python export_rdc2.py ../data/060287_010274515_preprocessed.dat --output ../data/060287_010274515_rdc2.h5 --sweep-frequency 2 --bandwidth=-99.259377e3 --pol both --bad-stands status --gap-fill zero --integration-time 120 --hop-time 30 --range-method matched --suppress-sidebands
python export_rdc2.py ../data/060287_010274635_preprocessed.dat --output=../data/060287_010274635_rdc2.h5 --sweep-frequency 2 --bandwidth=-99.259377e3 --pol both --bad-stands status --gap-fill zero --integration-time 120 --hop-time 30 --range-method matched --suppress-sidebands
python export_rdc2.py ../data/060287_010274747_preprocessed.dat --output=../data/060287_010274747_rdc2.h5 --sweep-frequency 2 --bandwidth=-99.259377e3 --pol both --bad-stands status --gap-fill zero --integration-time 120 --hop-time 30 --range-method matched --suppress-sidebands
python export_rdc2.py ../data/060287_010274866_preprocessed.dat --output=../data/060287_010274866_rdc2.h5 --sweep-frequency 2 --bandwidth=-150.727203e3 --pol both --bad-stands status --gap-fill zero --integration-time 120 --hop-time 30 --range-method matched --suppress-sidebands
python export_rdc2.py ../data/060287_010274978_preprocessed.dat --output=../data/060287_010274978_rdc2.h5 --sweep-frequency 4 --bandwidth=-220.57639848e3 --pol both --bad-stands status --gap-fill zero --integration-time 120 --hop-time 30 --range-method matched --suppress-sidebands
python export_rdc2.py ../data/060287_010275122_preprocessed.dat --output=../data/060287_010275122_rdc2.h5 --sweep-frequency 2 --bandwidth=-99.259377e3 --pol both --bad-stands status --gap-fill zero --integration-time 120 --hop-time 30 --range-method matched --suppress-sidebands
python export_rdc2.py ../data/060287_010275234_preprocessed.dat --output=../data/060287_010275234_rdc2.h5 --sweep-frequency 4 --bandwidth=-49.629688e3 --pol both --bad-stands status --gap-fill zero --integration-time 120 --hop-time 30 --range-method matched --suppress-sidebands
python export_rdc2.py ../data/060287_010275353_preprocessed.dat --output=../data/060287_010275353_rdc2.h5 --sweep-frequency 2 --bandwidth=-99.259377e3 --pol both --bad-stands status --gap-fill zero --integration-time 120 --hop-time 30 --range-method matched --suppress-sidebands
python export_rdc2.py ../data/060287_010275465_preprocessed.dat --output=../data/060287_010275465_rdc2.h5 --sweep-frequency 2 --bandwidth=-150.727203e3 --pol both --bad-stands status --gap-fill zero --integration-time 120 --hop-time 30 --range-method matched --suppress-sidebands
python export_rdc2.py ../data/060287_010275584_preprocessed.dat --output=../data/060287_010275584_rdc2.h5 --sweep-frequency 4 --bandwidth=-220.57639848e3 --pol both --bad-stands status --gap-fill zero --integration-time 120 --hop-time 30 --range-method matched --suppress-sidebands