#!/bin/bash
#SBATCH --job-name=calibrate_array
#SBATCH --account=def-peterdri
#SBATCH --output=out/calibrate_array.out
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
# where the job was submitted (submit from slurm/: cd slurm && sbatch calibrate_array.sh), or from this
# script's folder when it is run with bash.
HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
if [[ -d "$HERE/tools" ]]; then ROOT=$HERE; else ROOT=$(cd "$HERE/.." && pwd); fi
[[ -d "$ROOT/tools" ]] || { echo "No tools/ folder next to $HERE: submit from the slurm folder"; exit 1; }
source "$ROOT/lwa_env/bin/activate"
cd "$ROOT/tools"

# Load station data
export LWA_SSMIF=$(pwd)/resources/ssmif/LD021_0001.tgz   # shipped in tools/resources

# Run script
#python calibrate_array.py ../data/060287_010274515_rdc2.h5 --pol x --integration-time 10 --hop-time 10 --output ../data/060287_010274515_x_cal.h5 --csv ../data/060287_010274515_x_cal.csv

#python calibrate_array.py ../data/060287_010274635_rdc2.h5 --pol x --integration-time 10 --hop-time 10 --output ../data/060287_010274635_x_cal.h5 --csv ../data/060287_010274635_x_cal.csv

#python calibrate_array.py ../data/060287_010274747_rdc2.h5 --pol x --integration-time 10 --hop-time 10 --output ../data/060287_010274747_x_cal.h5 --csv ../data/060287_010274747_x_cal.csv

#python calibrate_array.py ../data/060287_010274866_rdc2.h5 --pol x --integration-time 10 --hop-time 10 --output ../data/060287_010274866_x_cal.h5 --csv ../data/060287_010274866_x_cal.csv

#python calibrate_array.py ../data/060287_010274978_rdc2.h5 --pol x --integration-time 10 --hop-time 10 --output ../data/060287_010274978_x_cal.h5 --csv ../data/060287_010274978_x_cal.csv

#python calibrate_array.py ../data/060287_010275122_rdc2.h5 --pol x --integration-time 10 --hop-time 10 --output ../data/060287_010275122_x_cal.h5 --csv ../data/060287_010275122_x_cal.csv

#python calibrate_array.py ../data/060287_010275234_rdc2.h5 --pol x --integration-time 10 --hop-time 10 --output ../data/060287_010275234_x_cal.h5 --csv ../data/060287_010275234_x_cal.csv

python calibrate_array.py ../data/060287_010275234_rdc1_bw99_fsweep2.h5 --pol x --integration-time 10 --hop-time 10 --output ../data/060287_010275234_x_cal_bw99_fsweep2.h5 --csv ../data/060287_010275234_x_cal_bw99_fsweep2.csv

#python calibrate_array.py ../data/060287_010275353_rdc2.h5 --pol x --integration-time 10 --hop-time 10 --output ../data/060287_010275353_x_cal.h5 --csv ../data/060287_010275353_x_cal.csv

#python calibrate_array.py ../data/060287_010275465_rdc2.h5 --pol x --integration-time 10 --hop-time 10 --output ../data/060287_010275465_x_cal.h5 --csv ../data/060287_010275465_x_cal.csv

# python calibrate_array.py ../data/060287_010275584_rdc2.h5 --pol x --integration-time 10 --hop-time 10 --output ../data/060287_010275584_x_cal.h5 --csv ../data/060287_010275584_x_cal.csv

# y 
# python calibrate_array.py ../data/060287_010274515_rdc2.h5 --pol y --integration-time 10 --hop-time 10 --output ../data/060287_010274515_y_cal.h5 --csv ../data/060287_010274515_y_cal.csv

# python calibrate_array.py ../data/060287_010274635_rdc2.h5 --pol y --integration-time 10 --hop-time 10 --output ../data/060287_010274635_y_cal.h5 --csv ../data/060287_010274635_y_cal.csv

# python calibrate_array.py ../data/060287_010274747_rdc2.h5 --pol y --integration-time 10 --hop-time 10 --output ../data/060287_010274747_y_cal.h5 --csv ../data/060287_010274747_y_cal.csv

# python calibrate_array.py ../data/060287_010274866_rdc2.h5 --pol y --integration-time 10 --hop-time 10 --output ../data/060287_010274866_y_cal.h5 --csv ../data/060287_010274866_y_cal.csv

# python calibrate_array.py ../data/060287_010274978_rdc2.h5 --pol y --integration-time 10 --hop-time 10 --output ../data/060287_010274978_y_cal.h5 --csv ../data/060287_010274978_y_cal.csv

# python calibrate_array.py ../data/060287_010275122_rdc2.h5 --pol y --integration-time 10 --hop-time 10 --output ../data/060287_010275122_y_cal.h5 --csv ../data/060287_010275122_y_cal.csv

# python calibrate_array.py ../data/060287_010275234_rdc2.h5 --pol y --integration-time 10 --hop-time 10 --output ../data/060287_010275234_y_cal.h5 --csv ../data/060287_010275234_y_cal.csv

# python calibrate_array.py ../data/060287_010275353_rdc2.h5 --pol y --integration-time 10 --hop-time 10 --output ../data/060287_010275353_y_cal.h5 --csv ../data/060287_010275353_y_cal.csv

# python calibrate_array.py ../data/060287_010275465_rdc2.h5 --pol y --integration-time 10 --hop-time 10 --output ../data/060287_010275465_y_cal.h5 --csv ../data/060287_010275465_y_cal.csv

# python calibrate_array.py ../data/060287_010275584_rdc2.h5 --pol y --integration-time 10 --hop-time 10 --output ../data/060287_010275584_y_cal.h5 --csv ../data/060287_010275584_y_cal.csv
