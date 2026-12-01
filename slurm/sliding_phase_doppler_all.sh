#!/bin/bash
#SBATCH --job-name=sliding_phase_doppler_all
#SBATCH --account=def-peterdri
#SBATCH --output=out/sliding_phase_doppler_all.out
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=onohlson@gmail.com

# Virtual environment
# The project folder holds tools/, slurm/, data/, plots/ and lwa_env/ side by side. It is found from
# where the job was submitted (submit from slurm/: cd slurm && sbatch sliding_phase_doppler_all.sh), or from this
# script's folder when it is run with bash.
HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
if [[ -d "$HERE/tools" ]]; then ROOT=$HERE; else ROOT=$(cd "$HERE/.." && pwd); fi
[[ -d "$ROOT/tools" ]] || { echo "No tools/ folder next to $HERE: submit from the slurm folder"; exit 1; }
source "$ROOT/lwa_env/bin/activate"
cd "$ROOT"

# Run script
python tools/tbn_sliding_phase_doppler.py data/060287_010274515_s0896.dat --bandwidth=-99.25937700e3 --sweep-frequency=2 --output=plots/4515_sliding_phase_doppler --gap-fill=zero --vmin=60 --vmax=110

python tools/tbn_sliding_phase_doppler.py data/060287_010274635_s0895.dat --bandwidth=-99.25937700e3 --sweep-frequency=2 --output=plots/4635_sliding_phase_doppler --gap-fill=zero --vmin=60 --vmax=110

python tools/tbn_sliding_phase_doppler.py data/060287_010274747_s0895.dat --bandwidth=-99.25937700e3 --sweep-frequency=2 --output=plots/4747_sliding_phase_doppler --gap-fill=zero --vmin=60 --vmax=110

python tools/tbn_sliding_phase_doppler.py data/060287_010274866_s0895.dat --bandwidth=-150.72720300e3 --sweep-frequency=2 --output=plots/4866_sliding_phase_doppler --gap-fill=zero --vmin=60 --vmax=110

python tools/tbn_sliding_phase_doppler.py data/060287_010274978_s0895.dat --bandwidth=-220.57639848e3 --sweep-frequency=4 --output=plots/4978_sliding_phase_doppler --gap-fill=zero --vmin=60 --vmax=110

python tools/tbn_sliding_phase_doppler.py data/060287_010275122_s0895.dat --bandwidth=-99.25937700e3 --sweep-frequency=2 --output=plots/5122_sliding_phase_doppler --gap-fill=zero --vmin=60 --vmax=110

python tools/tbn_sliding_phase_doppler.py data/060287_010275234_s0895.dat --bandwidth=-49.62968800e3 --sweep-frequency=4 --output=plots/5234_sliding_phase_doppler --gap-fill=zero --vmin=60 --vmax=110

python tools/tbn_sliding_phase_doppler.py data/060287_010275353_s0895.dat --bandwidth=-99.25937700e3 --sweep-frequency=2 --output=plots/5353_sliding_phase_doppler --gap-fill=zero --vmin=60 --vmax=110

python tools/tbn_sliding_phase_doppler.py data/060287_010275465_s0895.dat --bandwidth=-150.72720300e3 --sweep-frequency=2 --output=plots/5465_sliding_phase_doppler --gap-fill=zero --vmin=60 --vmax=110

python tools/tbn_sliding_phase_doppler.py data/060287_010275584_s0895.dat --bandwidth=-220.5763984e3 --sweep-frequency=4 --output=plots/5584_sliding_phase_doppler --gap-fill=zero --vmin=60 --vmax=110

