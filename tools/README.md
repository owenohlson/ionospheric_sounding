# LWA CODAR processing tools

Tools for studying ionospheric waves with LWA TBN recordings of CODAR (LFM-CW) HF radars: from the
raw recording to delay-Doppler maps, phase-derived Doppler, array sky maps and the HF radar behind
each echo. On Fir they live in `~/project/$USER/lwa_radar/contrib/onohlson/tools/`.

## Processing pipeline

```
raw TBN (preprocess_tbn.py: report / cut, optional) ┐
raw WAV (mono real / stereo I/Q) ───────────────────┤
                                             ▼
                                   export_rdc0.py   RDC0  (adc, pulses, channels)      raw sweeps
                                             ▼
                                   export_rdc1.py   RDC1  (delay, pulses, channels)    matched filter (or dechirp + FFT)
                                    ┌────────┴─────────┐
                  export_rdc2.py    ▼                  ▼   export_rdc2p.py
      RDC2 (frames, delay, doppler, channels)     RDC2P (delay, estimates, channels)
             Doppler FFT                           sweep-to-sweep phase (lag-1) products
                  ▼
      export_rdc3.py  RDC3 (frames, delay, doppler, beams)   array beamforming
                  ▲
      calibrate_array.py  per-stand phase self-calibration (CAL.h5), used via --calibration
```

Every export writes one HDF5 file. Its root attribute `metadata_json` holds
every irreversible choice made so far: sample rate, tuning, sweep rate,
bandwidth, alignment, channel identities, windows, gating, delay/Doppler crops,
integration/hop, and gap policy. It also holds a `history` list with one entry per
export step. Later stages inherit these settings. A request that contradicts an
already-applied setting is an error, never a silent relabel.

Each export command also accepts any earlier input and chains through the missing
stages. From a raw recording, `export_rdc1/2/2p.py` stream sweep by sweep: each
sweep is cut, dechirped and reduced to the delay window before the next is read,
so no RDC0 is ever stored (RDC2/RDC2P go through a temporary RDC1 next to the
output).

**Large recordings.** RDC0 holds every raw sample as complex float32, about 4
times the TBN file (375 GB for 15 minutes of all 520 inputs), so use it only for
short test cuts. Export RDC1/RDC2 straight from the raw file instead; see
"Workflow for an LWA session" below for sizes and commands.
An RDC2 keeps the RDC1 it came from by default, so integration and hop can be
changed later without re-dechirping.

The phase path (RDC2P) is per-channel and combined without phases, so it has no
array stage. Array processing (RDC3, beamformed plots, sky maps) uses the FFT
path.

## Environment

Cluster jobs run on Fir. The project folder `~/project/$USER/lwa_radar/contrib/onohlson/` holds
`tools/`, `slurm/`, `data/`, `plots/` and the virtual environment `lwa_env/` side by side. The job
scripts in `slurm/` find it from where they are submitted (`cd slurm && sbatch <script>.sh`) and use
only paths relative to it, apart from the raw recordings (`RAW`), so the folder can be moved or
copied as a whole.

| | |
| --- | --- |
| Modules | `module load StdEnv/2023 python/3.11 scipy-stack gsl fftw hdf5` (as in `slurm/slurm_all.sh`; gsl and fftw are needed to build LSL) |
| Python | 3.11 (the `python/3.11` module), in a virtual environment |
| LSL | 3.0.8. Used only for station metadata (SSMIF, stand positions, cable delays); samples are read by our own TBN reader. LSL 4.x failed to read the binary SSMIF inside `LD021_0001.tgz` in our tests |
| Packages | numpy, scipy, matplotlib (from `scipy-stack`), h5py, soundfile (WAV input only) |
| Other | `ffmpeg` on the `PATH` for the videos |
| Job variables | `LWA_SSMIF` (station description), `LFM_SUMMARY` (processing summary), `MPLCONFIGDIR` (set by `slurm_all.sh`) |

Versions tested on the development machine (`lwa_env`, macOS): Python 3.12.2, lsl 3.0.8,
numpy 2.4.2, scipy 1.17.0, matplotlib 3.10.8, h5py 3.15.1, soundfile 0.13.1; LSL's own
requirements came with it (astropy 7.2.0, aipy 3.0.6, ephem 4.2, healpy 1.19.0, jplephem 2.24,
pyyaml 6.0.3, pytz 2025.2). Record the versions on Fir with `pip freeze` after building the
environment:

```bash
module load StdEnv/2023 python/3.11 scipy-stack gsl fftw hdf5
python -m venv ~/project/$USER/lwa_radar/contrib/onohlson/lwa_env
source ~/project/$USER/lwa_radar/contrib/onohlson/lwa_env/bin/activate
pip install --upgrade pip
pip install h5py soundfile lsl==3.0.8
pip freeze > ~/project/$USER/lwa_radar/contrib/onohlson/tools/requirements_fir.txt
```

Tests: `python -m unittest discover -s tests` from `~/project/$USER/lwa_radar/contrib/onohlson/`
(needs h5py and soundfile; not LSL, because a fake station and synthetic TBN bytes are used).

## Data files

### Recordings

LWA1 (station `VL`, 34.0689 N, 107.6284 W), session LD021, 2023-12-09: ten TBN files of
about 15 minutes each, 100 kHz sample rate, all 520 inputs, one tuning per file.

| File | Full path on Fir | Tuning [MHz] | Start (UTC) |
| --- | --- | --: | --- |
| 060287_010274515 | `/home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010274515` | 13.50 | 16:01:00 |
| 060287_010274635 | `/home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010274635` | 16.15 | 16:16:20 |
| 060287_010274747 | `/home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010274747` | 24.55 | 16:30:40 |
| 060287_010274866 | `/home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010274866` | 25.60 | 16:47:00 |
| 060287_010274978 | `/home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010274978` | 26.31 | 17:02:20 |
| 060287_010275122 | `/home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010275122` | 13.50 | 17:17:40 |
| 060287_010275234 | `/home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010275234` | 16.15 | 17:33:00 |
| 060287_010275353 | `/home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010275353` | 24.55 | 17:48:20 |
| 060287_010275465 | `/home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010275465` | 25.60 | 18:03:40 |
| 060287_010275584 | `/home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010275584` | 26.31 | 18:18:30 |

`slurm_all.sh` exports from `~/project/$USER/lwa_radar/contrib/onohlson/data/<file>_preprocessed.dat`
instead when that file exists (a copy cut with `preprocess_tbn.py`).

### Shipped with the code

Everything the scripts read besides the recordings is in `tools/resources/`, so copying
`tools/` is all a machine needs.

| File | Full path on Fir | Used by | What |
| --- | --- | --- | --- |
| `LD021_0001.tgz` | `~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/ssmif/LD021_0001.tgz` | every script that reads LWA data (through `$LWA_SSMIF` or `--ssmif`) | station description for 2023-12-09: stand positions, cable delays, status flags, digitizer map |
| `hfrnet_stations.csv` | `~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/hfrnet_stations.csv` | `scan_lfm`, `codar_stations`, sky maps with `--codar-stations`, `plot_station_map` | HFRnet station table: waveforms, positions, dates (`codar_stations.py --add` merges new exports) |
| `map_outlines.npz` | `~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/map_outlines.npz` | `plot_station_map` | Natural Earth coastlines, borders and states (`map_utils.py --build`) |
| `giro_stations.txt` | `~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/giro_stations.txt` | `plot_station_map` | GIRO ionosonde list (DIDBase Fast Station List) |
| `giro/<URSI>_2023-12-09.txt` | `~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/giro/` (`AL945`, `AU930`, `BC840`, `IF843`) | `plot_station_map`, `ionosonde` | GIRO FastChar characteristics for the hop-count estimates |

### Products

Made by `slurm/slurm_all.sh`; the layout is under "Everything for every file (cluster)" below.

| What | Full path on Fir |
| --- | --- |
| RDC1 of one waveform | `~/project/$USER/lwa_radar/contrib/onohlson/data/<file>_rdc1_<tag>_<window>.h5`, e.g. `060287_010274515_rdc1_bw99p259_fsweep2_d14p2-18p2ms.h5` |
| x-pol calibration | `~/project/$USER/lwa_radar/contrib/onohlson/data/<file>_x_cal_<tag>.h5` (and `.csv`) |
| Plots and videos | `~/project/$USER/lwa_radar/contrib/onohlson/plots/2023-12-09/<file>/` |
| Processing summary | `~/project/$USER/lwa_radar/contrib/onohlson/plots/2023-12-09/processing_summary.csv` and `processing_summary_merged.csv` |

## Scripts

Every script runs from `tools/`; `python <script>.py --help` lists all of its options. The
stages a script accepts:

| Script | Raw TBN/WAV | RDC0 | RDC1 | RDC2 | RDC2P | RDC3 |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| `plot_spectrogram.py` | ✓ | ✓ | | | | |
| `plot_power_delay_profile.py` | ✓ | ✓ | ✓ | ✓ * | | |
| `plot_doppler_time.py` | ✓ | ✓ | ✓ | ✓ * | | |
| `plot_delay_doppler.py` / `sliding_delay_doppler.py` | ✓ | ✓ | ✓ | ✓ | | ✓ |
| `plot_phase_doppler.py` / `sliding_phase_delay_doppler.py` | ✓ | ✓ | ✓ | ✓ * | ✓ | |
| `calibrate_array.py`, `export_rdc3.py` | ✓ | ✓ | ✓ | ✓ | | |
| `check_array_calibration.py` | | ✓ | ✓ | ✓ | | |
| `scan_lfm.py` | ✓ | ✓ | | | | |

\* uses the RDC1 kept inside the RDC2 file. Below, "SSMIF" is
`~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/ssmif/LD021_0001.tgz` and "the
recordings" are the files in `/home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/`.

### Check a recording

#### `preprocess_tbn.py`
Scans a raw TBN file's frame headers (no LSL): tuning, start UTC, complete, partial, missing and
late captures, and gaps. Optionally cuts time ranges into new TBN files. Exports do not need a
cut file: they place every frame by its timetag.
* **In:** a raw TBN recording.
* **Out:** a report on stdout (`--report-only`); with `--tstart/--tend` a cut TBN file (`--output`,
  default `<input>_<tstart>-<tend>s`), or consecutive files with `--chunk SECONDS`.
* **Data files:** the recordings, e.g. `/home/onohlson/projects/def-peterdri/LWA_Data/2023-12-09/060287_010274515`.

### Find the waveforms

#### `scan_lfm.py`
Finds every chirp waveform in a recording: bandwidth, sweep rate, echo delays and SNR of each
CODAR present, blind (lag-product spectrum) and from the station table. Delay profiles use the
whole-sweep matched filter with the gating sidebands removed (`--keep-sidebands` keeps them).
* **In:** a raw recording or RDC0 (`slurm_all.sh`: stands 1,2,20,60,100,150,200,250, both pols,
  20 s from 60 s in).
* **Out:** a four-panel PNG (`--output`), the results as JSON (`--json`), and `waveform` rows in
  the processing summary.
* **Data files:** the recordings; SSMIF; `~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/hfrnet_stations.csv`.

#### `strong_waveforms.py`
Picks the strong waveforms from a `scan_lfm.py --json` result and gives each a delay window, for
shell scripts (`slurm_all.sh` uses it to decide what to export).
* **In:** a scan JSON, e.g. `~/project/$USER/lwa_radar/contrib/onohlson/plots/2023-12-09/060287_010274515/060287_010274515_lfm_scan.json`.
* **Out:** tab-separated lines on stdout: bandwidth, sweep rate, delay window, file tag, SNR, echo
  delays, window name, plot label.
* **Data files:** none besides the JSON.

### Export data cubes

Each export writes one HDF5 file whose metadata records every choice made so far. Exports from a
raw file stream sweep by sweep, so no RDC0 is stored on the way.

#### `export_rdc0.py`
Cuts a raw recording into sweeps on the UTC-aligned sweep grid.
* **In:** a raw TBN/WAV recording.
* **Out:** RDC0 (adc, sweeps, channels) HDF5 (`--output`; `--dry-run` prints the size). About 4×
  the TBN size, so for short test cuts only.
* **Data files:** the recordings; SSMIF.

#### `export_rdc1.py`
Range compression: circular matched filter against the whole sweep (default), or dechirp + FFT
(`--range-method dechirp`). `--suppress-sidebands` removes the gating-sideband comb of one echo.
* **In:** a raw recording or RDC0.
* **Out:** RDC1 (delay, sweeps, channels) HDF5, cropped to `--d-min/--d-max`.
* **Data files:** the recordings; SSMIF.

#### `export_rdc2.py`
Doppler FFT in frames of `--integration-time`, stepped by `--hop-time`; keeps the RDC1 it came
from unless `--no-keep-rdc1`.
* **In:** a raw recording, RDC0, RDC1, or an RDC2 that kept its RDC1.
* **Out:** RDC2 (frames, delay, Doppler, channels) HDF5.
* **Data files:** the recordings (raw input); SSMIF.

#### `export_rdc2p.py`
Phase-derived Doppler: sweep-to-sweep (lag-1) products per channel.
* **In:** a raw recording, RDC0 or RDC1.
* **Out:** RDC2P (delay, estimates, channels) HDF5.
* **Data files:** the recordings (raw input); SSMIF.

#### `export_rdc3.py`
Beamforms one polarization of the array into stored beams (`--look AZ,EL`, repeatable; without
it one beam per frame is aimed at the strongest signal).
* **In:** a raw recording, RDC0, RDC1 or RDC2; optionally `--calibration CAL.h5`.
* **Out:** RDC3 (frames, delay, Doppler, beams) HDF5.
* **Data files:** SSMIF; the calibration file, e.g.
  `~/project/$USER/lwa_radar/contrib/onohlson/data/060287_010274515_x_cal_bw99p259_fsweep2.h5`.

### Plots

Plots are in relative dB (see "Power scale" below). Each accepts any stage in the table above; raw
input is first cut into a temporary file in `$SLURM_TMPDIR`.

#### `plot_spectrogram.py`
Spectrogram (frequency vs time) of raw samples, or the averaged spectrum (`--average`);
`--overlay-lfm` draws the estimated chirp.
* **In:** a raw recording or RDC0 with whole sweeps (`slurm_all.sh`: first 5 s, first stand).
* **Out:** PNG (`--output`), dB below the peak.
* **Data files:** the recordings; SSMIF.

#### `plot_power_delay_profile.py`
Compressed power vs delay and time, with its time average beside it.
* **In:** raw, RDC0, RDC1 or RDC2 (`--stands all` sums every input; `--navg` sweeps per column).
* **Out:** PNG.
* **Data files:** SSMIF; e.g. `~/project/$USER/lwa_radar/contrib/onohlson/data/060287_010274515_rdc1_bw99p259_fsweep2_d14p2-18p2ms.h5`.

#### `plot_doppler_time.py`
Doppler spectrum vs time for one delay band.
* **In:** raw, RDC0, RDC1 or RDC2.
* **Out:** PNG.
* **Data files:** SSMIF; an RDC1 as above.

#### `plot_delay_doppler.py`
One delay-Doppler map: one stand, an incoherent sum, or array beams (`--beamformer
conventional|mvdr`, with `--calibration`). Optionally sky maps (`--angle-output`), the beam
pattern, and the HF radar behind each sky-map peak (`--codar-stations`).
* **In:** any stage, raw to RDC3; optionally a calibration file.
* **Out:** PNG; sky-map PNG (`--angle-output`); beam-pattern PNG (`--beam-pattern-output`); `echo`
  rows in the processing summary.
* **Data files:** SSMIF; the calibration file; with `--codar-stations`,
  `~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/hfrnet_stations.csv`.

#### `sliding_delay_doppler.py`
The same as a video: one frame per `--integration-time`, stepped by `--hop-time`. Array beams
without `--look-az/--look-el` are re-aimed every frame.
* **In:** as `plot_delay_doppler.py` (`slurm_all.sh`: the waveform's RDC1, x pol, MVDR, 120 s / 30 s).
* **Out:** a directory (`--output`) with `delay_doppler.mp4` and one frame of it as
  `delay_doppler_frame.png` (`--still first|middle|last|none`, default middle), `look_directions.csv`
  for aimed beams, and the frames with `--keep-frames`; `--angle-output DIR` adds `angle_maps.mp4`
  and `angle_maps_frame.png`; `echo` rows in the processing summary.
* **Data files:** as `plot_delay_doppler.py`.

#### `plot_phase_doppler.py`
Phase-derived Doppler (sweep-to-sweep phase change): `--kind delay-time` (delay vs time coloured
by Doppler) or `--kind doppler-time` (Doppler vs time coloured by power).
* **In:** RDC2P, or raw / RDC0 / RDC1 / RDC2.
* **Out:** PNG.
* **Data files:** SSMIF; e.g. `~/project/$USER/lwa_radar/contrib/onohlson/data/060287_010274515_rdc2p.h5`.

#### `sliding_phase_delay_doppler.py`
Video of phase-derived Doppler: one frame per estimate (`--frame-step` skips estimates), Doppler
vs delay coloured by power.
* **In:** RDC2P, or raw / RDC0 / RDC1.
* **Out:** a directory (`--output`) with `phase_doppler.mp4` and `phase_doppler_frame.png` (`--still`).
* **Data files:** SSMIF; an RDC2P as above.

### Array calibration

#### `calibrate_array.py`
Per-stand phase self-calibration from the strongest echo cells (see "Array calibration" below),
with held-out validation and stand flags.
* **In:** raw, RDC0, RDC1 or RDC2, one polarization (`slurm_all.sh`: x pol, 10 s frames).
* **Out:** calibration HDF5 (`--output`), per-stand table (`--csv`), report on stdout.
* **Data files:** SSMIF; e.g. `~/project/$USER/lwa_radar/contrib/onohlson/data/060287_010274515_rdc1_bw99p259_fsweep2_d14p2-18p2ms.h5`.

#### `check_array_calibration.py`
How much of each strong cell a single plane wave explains (eta), for several cable-phase variants;
`--calibration` adds the self-calibration as one more.
* **In:** RDC0, RDC1 or RDC2; optionally a calibration file.
* **Out:** report on stdout; per-stand residuals (`--csv`).
* **Data files:** SSMIF; the calibration file.

### Sources and paths

#### `codar_stations.py`
Shows the HFRnet station table, merges new HFRnet exports into it (`--add`), or gives the hop
count of one station's echo (`--hops CODE ELEVATION`).
* **In:** nothing, HFRnet station-list CSVs (`--add`), or a station code and elevation.
* **Out:** stdout; with `--add` the updated table.
* **Data files:** `~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/hfrnet_stations.csv`.

#### `plot_station_map.py`
Map of the receiver, the HF radar stations, their great-circle paths and reflection points, with
the hop count each signal's elevation implies (from GIRO ionosondes where available).
* **In:** the processing summary (`--from-summary`; `--files` and `--min-snr` narrow it), or
  stations by hand (`--stations CODE@ELEV`).
* **Out:** PNG; the path table (`--csv`); `path` rows in the processing summary.
* **Data files:** `~/project/$USER/lwa_radar/contrib/onohlson/plots/2023-12-09/processing_summary.csv`;
  `~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/hfrnet_stations.csv`, `map_outlines.npz`,
  `giro_stations.txt` and `giro/` (same folder).

#### `ionosonde.py`
The hop options of one path from GIRO ionosonde data (electron-density profile, virtual heights,
low and high rays).
* **In:** `--data` folder, `--path RXLAT,RXLON,TXLAT,TXLON`, `--freq`, `--time`, optionally `--elevation`.
* **Out:** stdout.
* **Data files:** `~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/giro/`.

#### `map_utils.py`
Rebuilds the map outline file from Natural Earth downloads (`--build`).
* **In:** the Natural Earth 1:50m coastline, admin-0 and admin-1 line zips (not shipped).
* **Out:** `~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/map_outlines.npz` (or `--output`).
* **Data files:** the downloads only.

### Bookkeeping

#### `rdc_info.py`
One line per RDC or calibration file (stages, bandwidth, sweep rate, delays, channels, range method,
station description); `--full` adds every metadata key and the history; `--find DIR` names an
existing file that can be reused (as `slurm_all.sh` does); `--rename` prints `mv` commands for the
standard names. Needs only h5py.
* **In:** HDF5 files, e.g. `~/project/$USER/lwa_radar/contrib/onohlson/data/*.h5`.
* **Out:** stdout.
* **Data files:** the HDF5 files given.

#### `summary_utils.py`
Prints the merged processing summary: one row per signal (`--min-db` filters it). The merged
file `processing_summary_merged.csv` itself is rewritten by every script that records into the log.
* **In:** `processing_summary.csv` (default `$LFM_SUMMARY`).
* **Out:** stdout; the filtered table with `--csv`.
* **Data files:** `~/project/$USER/lwa_radar/contrib/onohlson/plots/2023-12-09/processing_summary.csv`.

### Simulation and other tools

#### `simulate_lwa_rdc2.py`
Synthetic LWA RDC2 with moving targets and stored truth (`--scenario showcase|box|angle|multi|amplitude`),
for testing the array processing.
* **In:** nothing (all settings are options).
* **Out:** RDC2 HDF5 (`--output`), e.g. `~/project/$USER/lwa_radar/contrib/onohlson/data/sim_dd_box_rdc2.h5`.
* **Data files:** SSMIF (stand positions and cable delays).

#### `new_two_path_sim.py`
Two-ray LFM channel simulation: a constant path plus one whose delay follows a sine or triangle wave.
* **In:** nothing (all settings are options).
* **Out:** stereo I/Q WAV (`--output`, default `data/new_two_path_sim.wav`).
* **Data files:** none.

#### `flex_daxiq_recorder.py`
Records FlexRadio DAX IQ streams over TCP to WAV (settings at the top of the file). Not used
for the LWA data.
* **In:** a FlexRadio on the network.
* **Out:** `iq_ch<N>_<kHz>kHz.wav` in the current folder.
* **Data files:** none.

### Library modules

Imported by the scripts; not run on their own.

| Module | Contents |
| --- | --- |
| `lfm_utils.py` | Maths only: reference chirp and windows, range compression (circular matched filter, or dechirp + FFT), delay axis, Doppler FFT, pulse-pair (phase) Doppler, sweep alignment, STFT, LFM estimation from a spectrogram, waveform-scan kernels (lag-product spectrum, compression profiles) |
| `lwa_utils.py` | Everything LWA-specific: the station description (LSL's bundled LWA1 by default, `--ssmif` for a dated file or `lwasv`), stand positions, cable delays and phase factors, digitizer mapping, bad stands (SSMIF status), legacy channel labels; TBN frame-header scan, quality summary, `TBNReader` (samples placed by timetag, gaps as NaN, exact 196 MHz timestamps; LSL is used only for station metadata) and trimming for `preprocess_tbn.py` |
| `wav_utils.py` | WAV only: info, block reader, UTC parsing |
| `rdc_io.py` | HDF5 layout: `RDCFile` reader (all stages, legacy formats), `StageWriter`, metadata/history, atomic output |
| `rdc_utils.py` | Stage-to-stage processing: channel selection, sweep packing, `RDCView` (brings any stored stage to the product a plot needs), exports, array processing (`ArrayProcessor`, covariance, steering, angle spectra, beam pattern), plot reductions |
| `calibration_utils.py` | Array self-calibration: plane-wave fit, phase-gain estimation (alternating fit, ramp kept out), held-out validation, the calibration file (`ArrayCalibration`) |
| `codar_stations.py` | HF radar source identification: the built-in HFRnet station table (`resources/hfrnet_stations.csv`, updated with `--add`), bearings and sky-wave geometry from the station, waveform/band/date filters, the labelling rule, hop count from elevation (`--hops CODE ELEV`) |
| `summary_utils.py` | The shared processing summary: the findings log (`processing_summary.csv` next to the plots) and its merge into one row per signal (`processing_summary_merged.csv`) |
| `map_utils.py` | Maps without a mapping library: the shipped outline file (`resources/map_outlines.npz`, Natural Earth; rebuilt with `--build`), Lambert conformal projection, great-circle and n-hop reflection points |
| `plotting_utils.py` | Figures only (arrays → PNG) and video assembly |
| `cli.py` | Shared command-line flag groups and the export command line |

### How a script chooses its input

Each command uses the most-processed stored stage that still fits the request.
For example, a delay-Doppler plot of an RDC2 uses the stored frames. It recomputes
from the retained RDC1 only if you change `--integration-time`, `--hop-time`,
`--slow-window` or `--nfft-doppler`.

**Raw input.** Every plot (and `calibrate_array.py`, `export_rdc3.py`) also takes a
raw TBN/WAV file. It is first cut into a temporary file in `$SLURM_TMPDIR` (else
the system temp directory), deleted when the plot finishes: RDC0 for
`plot_spectrogram.py`, RDC1 for the rest. Give the same raw-input flags as the
exports (`--sweep-frequency`, `--offset`, ...; plus `--bandwidth` to dechirp).
`plot_spectrogram.py` needs no `--sweep-frequency`: it then reads 1 s blocks from
the first sample (the info table shows "Sweep freq 1 Hz", and up to 1 s at the
end is dropped). Each run re-reads the recording, so for repeated plots of the
same data export an RDC1 once.

## Times, channels and delay windows

* **Time axis.** Seconds from the first sweep of the original RDC0 export. The
  same instant keeps the same time in every later file. `--tstart/--tend` use
  this axis. Plots label their time axes in UTC (hh:mm:ss) when the start is known (TBN
  always; WAV only with `--start-utc`); `--time-axis seconds` labels them in seconds instead.
* **Plot layout.** The parameter table sits left of the plot, level with its top and bottom;
  `--no-metadata` leaves it out (the plot keeps its size). Time series (power-delay profile,
  Doppler vs time, phase-Doppler vs time) have a 16:9 plot area, maps 4:3; colour bars sit
  0.12 in from their plot.
* **Channels.** `--stands` accepts `"5"`, `"1-10,20"`, `first` or `all`; `--pol`
  accepts x, y or both; `--bad-stands` accepts none or status (stands flagged in the SSMIF).
  * Single-receiver plots default to the first stand, both pols, incoherently summed.
  * Array processing (`--beamformer conventional|mvdr`, `--angle-output`,
    `--beam-pattern-output`) defaults to all stands, x pol, and drops SSMIF-flagged stands.
    With `--calibration CAL.h5` it also drops the stands that calibration flagged.
* **Station description.** Stand identities (via TBN digitizer), positions,
  cable delays and status come from LSL's bundled LWA1 SSMIF unless
  `--ssmif FILE` (an SSMIF or an observation metadata `.tgz`) or `$LWA_SSMIF`
  gives one for the observation date; `--ssmif lwasv` uses LSL's bundled LWA-SV
  file (e.g. for the 2019 Santa Fe recordings, which are LWA-SV). The 2023-12-09
  CODAR session (LD021) is LWA1: its `LD021_0001.tgz` SSMIF is station `VL` at
  34.0689 N, 107.6284 W. Still use the dated file: the bundled one is not specific
  to the observation date. Files store each channel's digitizer, so a dated SSMIF
  re-derives stand identities without re-exporting, and files made before LWA1
  became the default (they record "LSL bundled LWA-SV" or nothing) are re-labelled
  from their digitizers when read.
* **Power scale.** Plots are relative, as in Peter's `lwa_radar.py`: delay-Doppler maps,
  power-delay profiles, Doppler-time and phase-Doppler plots in dB above their own median
  (the noise floor; colour range 0 dB to the map's peak, at least 10 dB), spectrograms
  and spectra in dB below their peak (−40 to 0 dB), sky maps in dB below their peak.
  `--vmin/--vmax` are on those scales. The absolute numbers (counts² times processing gains)
  change with every setting, so they are not drawn; SNRs in the summary are unaffected.
* **Delay window.** The default is ±1.5 ms around the strongest delay in a
  preview; `--d-min/--d-max` set it explicitly and `--full-delay` shows
  everything stored. Delays are relative to the sweep reference timing, not
  physical ranges.
* **Range compression.** By default (`--range-method matched`, since 2026-11-21) each
  whole sweep is correlated circularly with the reference chirp. A CODAR sawtooth
  repeats every sweep, so a received sweep is the reference rotated by the echo delay
  and every delay from 0 to one period compresses fully, also when |B| > fs. The
  reference is zeroed where its instantaneous frequency is outside ±0.98·fs/2 (TBN has
  filtered that part away), and `--dechirp-window` (default Hann) spans only the
  in-band part (all of the sweep at 99.26 kHz; 87.5–412.5 ms of 500 ms at 150.7 kHz).
  Delay bins are 1/fs (10 µs) apart. This is the matched filter of Peter's
  `lwa_radar.py` (same output, up to scale).
  `--range-method dechirp` is the older stretch processing (multiply by the reference,
  FFT). With the echo far into the sweep (e.g. 218 ms of 500 ms) and |B| ≠ fs it loses
  up to ~4 dB and leaves a copy at +(fs−|B|)/|k|; with |B| > fs some delays are not
  reachable at all. Files made before 2026-11-21 are dechirped (no `range_method` in
  their metadata); commands keep the method a file was made with.
* **Sweep offset.** `--offset` moves the sweep grid (e.g. to put echoes near 0 ms). It
  is only needed with `--range-method dechirp`. The offset is recorded in the metadata.

## Array calibration

Phases across the array come from three places, applied in this order:

1. **Station description** (`--ssmif`, or `$LWA_SSMIF`): stand positions and cable
   delays for the observation date. Without the right file the array is not
   coherent (2023-12-09: eta_ph 0.03 with LSL's bundled file, 0.34 with
   `LD021_0001.tgz`).
2. **Self-calibration** (`calibrate_array.py`, then `--calibration CAL.h5`): one
   phase per stand measured from the strongest echo cells, for whatever the SSMIF
   does not capture. The fit alternates between finding each cell's plane-wave
   direction and averaging the per-stand residual phase. Cells are echoes:
   strong, and localised in delay (narrowband interference, which dechirping
   spreads over every delay of one Doppler bin, is skipped). Stands are flagged,
   and dropped when the file is applied, if:
   * their noise power is far from the median (`--max-power-db`, default 10 dB);
   * their phase differs between two classes of echo. Some cells fit the
     first-pass phases poorly; fitted on their own, they need very different
     phases on certain stands. On 2023-12-09 the two classes look like the O and
     X magnetoionic modes, and about 30 stands also differ in amplitude between
     them, which points to a different polarization response on those stands.
     No single phase per stand can serve both modes;
   * their phase does not follow the fit (consistency below half the median). Only phases are corrected; equalising amplitudes
   would amplify the noise of weak channels.

What self-calibration cannot do:

* **Change the pointing.** A linear phase ramp across the array looks exactly
  like a different arrival direction. It is kept out of the gains, so absolute
  directions still rest on the SSMIF geometry. Check them against a known
  transmitter.
* **Transfer between frequencies.** A calibration file is valid at its tuning
  frequency (±1 kHz), and best for the same observation. Cable phases drift with
  temperature, so recalibrate per session.
* **Separate errors that only show up for one direction.** A wrong stand position
  is corrected exactly only near the direction it was calibrated on.

`calibrate_array.py` reports the plane-wave fit on held-out cells (fitted on
alternate frames, or alternate cells for one frame) three ways: SSMIF only,
without the flagged stands, and with self-calibration. It also counts held-out
cells the calibration made worse. The in-sample number is always optimistic.
2023-12-09 (fit on 0–5 s, tested on 5–9.5 s): 0.56 → 0.84 → 0.96. `check_array_calibration.py
--calibration CAL.h5` adds a `selfcal` variant, for testing on another time range.

## Workflow for an LWA session

The commands below use the 2023-12-09 13.5 MHz file. Each TBN file holds one
tuning (13.5, 16.15, 24.55 MHz, ...), so repeat steps 2–6 per file with that
transmitter's sweep settings.

### 0. Station description (every command)

```bash
export LWA_SSMIF=~/project/$USER/lwa_radar/contrib/onohlson/tools/resources/ssmif/LD021_0001.tgz   # once per shell or job (bash)
LWA_SSMIF=/path/to/LD021_0001.tgz python tools/...   # or for one command
python tools/... --ssmif /path/to/LD021_0001.tgz     # or as a flag
```

The value is an SSMIF text file, an observation metadata `.tgz`, or `lwa1`/`lwasv`
for the files bundled with LSL (default `lwa1`). Exports need it
to map digitizers to stands and to apply `--bad-stands status`. Array commands
need it for positions and cable delays. Files store each channel's digitizer, so
setting it later still re-labels the stands correctly.

### 1. Check the file

```bash
python tools/preprocess_tbn.py raw.dat --report-only
```

Read `tuning_mhz`, `start_utc`, the missing captures and the gaps. No trimming is
needed: exports place every frame by its timetag and ignore leftover frames from
the previous tuning.

### 2. Sweep settings and delay window (per frequency)

```bash
python tools/export_rdc0.py raw.dat --sweep-frequency 2 --bandwidth=-99.259377e3 \
    --stands 10 --tend 30 --output test_rdc0.h5
python tools/plot_spectrogram.py test_rdc0.h5 --overlay-lfm --output spec.png
python tools/plot_power_delay_profile.py test_rdc0.h5 --full-delay --output pdp.png
```

The spectrogram estimate confirms the sweep rate and bandwidth of the strongest
ridge. It cannot see a weaker transmitter on the same frequency (24.55 MHz on
2023-12-09 carries a -150.727 kHz and a -99.259 kHz waveform), so scan for every
waveform that compresses:

```bash
python tools/scan_lfm.py raw.dat --stands 1,2,20,60,100,150,200,250 --pol x --duration 20 \
    --output scan.png --json scan.json
```

Station-table waveforms come first; a waveform is worked out blind only when
nothing in the table fits.

1. **Lag-product spectrum (blind).** The lag product x(t)·x*(t−lag) of a chirp is a
   tone at the chirp rate k = bandwidth × sweep rate, so its peaks fix k but not
   the sweep rate. CODARs are gated (FMICW: on about half of every ~0.5–1 ms), and
   the tone only appears while the transmitter is on at both t and t−lag. At some
   lags that overlap is poor and the power moves to sidelines at k ± n·f_gate/lag
   (on 060287_010275465 the 10 ms lag missed PCYC's −301.4 kHz/s entirely). The
   sidelines move with the lag and k does not, so the spectrum is taken at 5, 7,
   11, 13 and 17 ms (`--lags`; no common factor, so sidelines of different lags
   rarely coincide) and the median over lags is kept.
2. **Sweep rate from the resets.** For each lag peak the scan dechirps with a
   continuous chirp at k and follows the beat in 25 ms windows. The beat holds
   steady through a sweep and jumps when the transmitter resets; the coherence of
   the reset times over trial rates of 0.2–5 Hz picks the period (the lowest rate
   within 80% of the best, since multiples line up too), and a line fit of reset
   time against sweep number gives the rate and its error.
3. **Match to the station table.** The HFRnet stations active on the date whose
   sweep overlaps the band (and any `--candidates`) are matched to each peak by
   chirp rate (within 0.3% or 3 lag bins, `--match-tolerance`). A match is used
   exactly as documented: bandwidth and sweep rate. Its bandwidth is still
   scanned ±100 Hz once it is found, but only as a check drawn in the plot (on
   060287_010274515 both scans peak at the table value). The reset measurement is
   then a consistency check, reported in the summary. When documented waveforms
   of different sweep rates share the chirp rate (−99.26 kHz at 2 Hz and
   −49.63 kHz at 4 Hz), the measured rate picks between them, or the dechirped
   test when the resets cannot be measured. Documented waveforms that match no
   lag peak are dechirped too, in case the lag spectrum missed a weak transmitter.
4. **Not in the table.** A lag peak with no match takes its measured sweep rate,
   snapped to a CODAR rate within 3σ and 2% (the rare 2.007735 Hz of the OSU
   12.2 MHz stations only when 2 Hz does not fit), or the dechirped test if the
   resets cannot be measured. Its bandwidth is then scanned ±100 Hz on whole
   sweeps (`--fine-span`), since the lag peak fixes it only to some tens of Hz and
   whole sweeps need it to ~1 Hz. These are flagged "not in table".
5. **Present or not.** Each waveform is compressed on 10 s of whole sweeps. It is
   present when the delay profile peaks (contrast ≥ `--min-contrast-db`) and the
   peak needs that bandwidth: its local contrast (peak over the median of the
   ±5 ms around it) must drop ≥ 3 dB at the bandwidth error where a real echo of
   that waveform loses 6 dB. That is ±50 Hz for the −99.26 kHz / 2 Hz CODARs, but
   ±400 Hz or more for −220.58 kHz / 4 Hz, whose echo hardly defocuses at ±50 Hz.
   The test rejects profiles whose floor alone gives a high contrast, including the
   broad hump a strong station on another waveform leaves in the profile.

The dechirped test: when the sweep is wider than the 100 kHz band, the same chirp
rate also compresses at other sweep rates with the bandwidth scaled to keep k.
On 25 ms pieces tiling a sweep, the true rate puts every piece's echo in one
delay bin; a wrong rate splits it between delays. Its result for every rate is
printed as the "cross-check" line of each waveform and kept in the JSON.

The plot has four panels: the lag-product spectrum (waveforms found in colour, #1 blue,
#2 cyan, #3 purple; table waveforms dotted; the picked lag peaks as triangles, in a found
waveform's colour; an open triangle where a waveform was found by testing the station table
rather than from a picked peak: the 4 strongest peaks above 8 dB, `--lag-peaks`/`--lag-min-db`), the reset coherence against trial
sweep rate, the bandwidth scan, and the delay profile (echo delays labelled; after the
sideband CLEAN, the profile before it drawn faintly behind).

On 060287_010274515 (13.5 MHz) the two lag peaks match the table: −99.259 kHz at
2 Hz (ARG1/DCSR/ESTR/…; resets 1.998 ± 0.002 Hz) and −51.468 kHz at 2 Hz (BML1,
GCVE, PPNS, PREY, SLID; resets 1.98 ± 0.01 Hz). The other two lag peaks and the
seven table waveforms with no lag peak do not compress. Use the bandwidths it
reports for `--bandwidth`.

The whole-sweep profiles use the matched filter, so every delay is reachable. (The
25 ms pieces of the rate test are dechirped, which is what that test needs.)

Copies are not echoes. The compressed delay profile has weaker copies of each
echo at the same Doppler: gating sidebands in symmetric pairs at ±s around it
(±5.18 ms for the 13.5 MHz CODARs, ±10.31 ms for BML), and, in dechirped data only,
the sweep-wrap replica at +(fs−|B|)/|k| when |B| ≠ fs. The scan lists them under their echo
in its report and JSON, and does not count them as echoes; plot_delay_doppler
does the same with the strongest cells, and the summary folds any that slip
through into the echo's `copies` column.

`scan_lfm.py` removes the comb from its delay profiles by default (the same CLEAN on the
whole-sweep matched filter, every order that fits in half a sweep; `--keep-sidebands` turns it
off). The plot draws the profile before the CLEAN faintly behind it. The comb spacing is measured to a fraction of a lag bin (a parabola
through each first-order peak), so the predicted position of order n stays on its peak; Peter's
`detect_comb` keeps whole bins, which puts the higher orders a few bins off.

To remove the gating comb instead of only labelling it, add `--suppress-sidebands` when
exporting RDC1 from the raw file (a port of `detect_comb` and the adaptive `sideband_clean`
in Peter's `lwa_radar.py`; matched filter only). The first 32 sweeps of 8 channels find the
strongest echo (or the one near `--sideband-echo MS`), the comb spacing from the symmetric
pair around it (1.5–40 ms), and each order's level and coherence. Then, per block of
`--sideband-block` sweeps (default 20) and per channel, every sideband bin's complex ratio to
the echo is measured and the echo times that ratio is subtracted. Only what moves exactly with
that echo goes: another echo at a sideband delay with a different Doppler decorrelates over
the block and stays, one with the same Doppler would be partly removed. An echo exactly n
comb spacings from the cleaned one also loses r(n)·r(−n) of its amplitude (its own copy sits
on the cleaned echo; about −0.9 dB when the orders are 10 dB down). One echo's comb is
removed per export; the comb found is recorded in `sideband_suppression` in the metadata.

The full-delay profile shows where the echoes are. Then choose `--d-min/--d-max`.

### 3. Export the session (RDC1)

```bash
python tools/export_rdc1.py raw.dat --sweep-frequency 2 --bandwidth=-99.259377e3 \
    --pol both --bad-stands status --gap-fill zero --d-min 12 --d-max 20 \
    --output s13p5_rdc1.h5 --dry-run        # prints the size; run again without --dry-run
```

RDC1 is the product to keep. Every later step computes its Doppler frames from
it with whatever `--integration-time/--hop-time` it is given: delay-Doppler plots
and videos, Doppler-time, calibration and RDC3. Each frame reads only its own
sweeps, so memory stays at about one frame. In the commands below,
`s13p5_rdc1.h5` can be replaced by an RDC2 file; the commands are the same.

`export_rdc2.py` is optional. It also stores one set of Doppler frames (its
`--integration-time/--hop-time`) as a cache. That saves the FFTs when the same
frames are plotted many times, at the cost of size: overlapping frames are
stored several times over, zero-padded to `nfft`. Plots use the cache only when
their settings match it, and otherwise recompute from the RDC1 the file keeps.
With `--no-keep-rdc1` the cache is all there is, and integration/hop are fixed.

**Size (float32, uncompressed; gzip saves little on noisy data):**

    RDC1 = delay bins x sweeps x channels x 8 bytes
    RDC2 = frames x delay bins x nfft x channels x 8 bytes      (in addition, when RDC1 is kept)

* Delay bins: one per 10.07 us at 100 kHz, about 99 per ms of window.
* Sweeps: 1792 per 15 minutes at 2 Hz.
* Channels: up to 520 inputs.
* Frames: (900 - integration) / hop + 1, i.e. 27 for 120 s / 30 s.
* nfft: the next power of two of the sweeps per frame, i.e. 256 for 120 s at 2 Hz.

For one 15-minute file with all 520 inputs:

| Window | RDC1 (`export_rdc1.py`) | RDC1 + RDC2 cache at 120 s/30 s |
| --- | --- | --- |
| 3 ms | 2.2 GB | 11 GB |
| 10 ms | 7.4 GB | 36 GB |
| 22 ms | 16 GB | 80 GB |
| 108 ms | 80 GB | — |

`--dtype float16` is exact for RDC0 only: dechirped values exceed its range, and
the export stops with an error if they do.

### 4. Single-receiver and incoherent plots

`--stands all` sums the power of every selected input. Without it, the plot uses
the first stand. `--pol x|y|both` selects polarizations.

```bash
python tools/plot_power_delay_profile.py s13p5_rdc1.h5 --stands all --navg 4 --output pdp.png  # delay vs time + mean
python tools/plot_doppler_time.py s13p5_rdc1.h5 --stands all --integration-time 60 --hop-time 10 --output dt.png
python tools/plot_delay_doppler.py s13p5_rdc1.h5 --stands all --tstart 0 --tend 120 --output dd.png
python tools/sliding_delay_doppler.py s13p5_rdc1.h5 --stands all --integration-time 120 --hop-time 30 \
    --output dd_video
python tools/plot_phase_doppler.py s13p5_rdc1.h5 --stands all --kind doppler-time --output pd.png
python tools/sliding_phase_delay_doppler.py s13p5_rdc1.h5 --stands all --output pd_video
```

Delay-Doppler plots and videos default to one frame over the whole selection;
give `--integration-time/--hop-time` (e.g. 120 / 30) for sliding frames, and
`--tstart/--tend` to restrict the time range.

### 5. Calibrate the array (once per file and polarization)

```bash
python tools/calibrate_array.py s13p5_rdc1.h5 --pol x --integration-time 10 --hop-time 10 \
    --output cal_s13p5_x.h5 --csv cal_s13p5_x.csv
python tools/calibrate_array.py s13p5_rdc1.h5 --pol y --integration-time 10 --hop-time 10 \
    --output cal_s13p5_y.h5
```

* Use non-overlapping frames, so the held-out validation really is held out.
* Check the report: the held-out fit should rise (2023-12-09: 0.56 → 0.84 → 0.96)
  and few cells should get worse.
* Recalibrate when the tuning, the session or the SSMIF changes. A file is
  refused at another frequency.
* Each polarization needs its own file.
* For an independent check, calibrate on one time range (`--tend 300`) and test
  another:
  `check_array_calibration.py s13p5_rdc1.h5 --tstart 300 --calibration cal.h5`.

### 6. Array plots (one polarization, calibrated)

```bash
# sliding array delay-Doppler: beam re-aimed each frame at the strongest echo
python tools/sliding_delay_doppler.py s13p5_rdc1.h5 --pol x --beamformer conventional \
    --calibration cal_s13p5_x.h5 --integration-time 120 --hop-time 30 --output dd_beam_video
# ... plus sliding sky (angle) maps: whole window, or the N strongest cells per frame
python tools/sliding_delay_doppler.py s13p5_rdc1.h5 --pol x --beamformer conventional \
    --calibration cal_s13p5_x.h5 --integration-time 120 --hop-time 30 \
    --angle-output sky_video --angle-cells 4 --output dd_beam_video
# fixed beam instead of auto-aim; MVDR; beam pattern
python tools/plot_delay_doppler.py s13p5_rdc1.h5 --pol x --beamformer mvdr --look-az -86 --look-el 22 --tend 120 \
    --calibration cal_s13p5_x.h5 --beam-pattern-output bp.png --output dd_mvdr.png
# stored beams for later (RDC3)
python tools/export_rdc3.py s13p5_rdc1.h5 --pol x --calibration cal_s13p5_x.h5 --look -86,22 \
    --integration-time 120 --hop-time 30 --output s13p5_rdc3.h5
```

**Naming the HF radar behind a peak.** Add `--codar-stations` to any sky-map
command. It uses the HFRnet station table that ships with the code
(`tools/resources/hfrnet_stations.csv`); give CSV paths after the flag to use other tables
instead. The sky map then makes room for a panel on the right that lists, for
each peak, the candidate stations with their bearing, azimuth error and
distance, and the sky-wave path that fits the elevation. Peaks that can be named
get a label and small triangles at the stations' bearings:

```bash
python tools/sliding_delay_doppler.py s13p5_rdc1.h5 --pol x --beamformer conventional \
    --calibration cal_s13p5_x.h5 --integration-time 120 --hop-time 30 --angle-output sky_video \
    --angle-cells 4 --codar-stations --output dd_beam_video
```

The built-in table is the union of every HFRnet export added to it. Each
distinct station configuration is kept, along with the exports it appeared in
(the `Snapshots` column). Stations with no published waveform (-9999) are left
out. To add a newer export (download the CSV from the HFRnet station list):

```bash
python tools/codar_stations.py --add HFRnet-station-list-<date>.csv   # then commit the table
python tools/codar_stations.py                                        # summary of the table
```

How a station is chosen:

1. **Active:** it was added before the observation date and still produced
   radials then.
2. **Waveform:** it uses the same sweep rate and signed bandwidth as the dechirp.
   Other sweeps do not compress into echoes.
3. **Band:** at least half of its sweep band falls inside the receive band.
4. **Direction:** its bearing is within `--station-az-tol` (default 4°) of the
   peak's azimuth, and the peak's elevation fits a 1–3 hop path reflecting at
   90–450 km.

**Hop count.** For each candidate the panel shows the hop count and virtual
height the measured elevation implies (mirror model, spherical Earth), e.g.
`1F 257km or 2E`. More hops mean a lower reflection, so the choice is the hop
count whose height is plausible: F region (180–450 km) first, then E / low F1
(90–180 km), then either only within the elevation tolerance (marked `?`). An E / low-F1
hop is offered only when the frequency can reflect there: its equivalent vertical frequency
f·cos(incidence) must be at most 4.5 MHz below 150 km or 6 MHz at 150–180 km (a little
above daytime foE and foF1), so at 13–26 MHz on these paths it is usually ruled out.
The station panel beside the sky map lists the matching stations by network, then per
peak the verdict and a small table: station, great-circle bearing from the receiver,
Δaz (peak azimuth minus that bearing), distance, and fit (hop count, layer and virtual
height). Stations that pass the azimuth and elevation tests are in bold; `~` marks a
station listed with the opposite sweep sign, `?` a fit only within the elevation tolerance.
Other hop counts that also fit are listed after "or": elevation alone cannot
tell one F hop from two E hops, and the group delays of the alternatives differ
by only ~0.1 ms. For any station and elevation:

```bash
python tools/codar_stations.py --hops FOCF 10.3        # 1 hop needs 560 km -> 2 F hops at 212 km
```

**Map of the paths.** `plot_station_map.py` draws the receiver (LWA1 by default),
the stations, their great-circle paths, the one-hop midpoints, and the sky
reflection points and ground bounces of n-hop paths. With `--from-summary` the
stations and their elevations come from the processing summary: every signal that
array processing gave an azimuth/elevation (sky-map peaks, or the beam look
direction) is matched to the stations whose waveform, band and date fit its file
and whose bearing and a 1–3 hop path fit its direction (the same test as the sky
maps), and each is drawn with the hop count its elevation gives. Paths are
coloured per network and hop count, with the elevation range and number of
signals in the legend. Run it after the delay-Doppler jobs; `--files 4515` and
`--min-snr` narrow it down. Labels are placed clear of the paths, markers and each
other (with a thin leader line when moved out): one file's map, or any map of up to
8 stations, labels each station; a bigger one labels each network once (the legend
lists the codes); `--labels stations|networks|none` overrides that. Stations can
also be given by hand (`CODE@ELEV` or `CODE:HOPS`):

```bash
python tools/plot_station_map.py --from-summary --min-snr 10 \
    --output ../plots/paths.png --csv ../plots/paths.csv
python tools/plot_station_map.py --from-summary --files 5465 --band 24.55 --bandwidth -150727.2 \
    --sweep-rate 2 --date 2023-12-09 --output ../plots/paths_5465.png    # plus every matching station, in grey
```

**Ionosondes (GIRO).** The GIRO ionosondes that set a hop count on the map are drawn as
stars (`--ionosondes none` hides them); ionosondes loaded but not used are not drawn. Their list comes from
`tools/resources/giro_stations.txt` (the DIDBase Fast Station List). With GIRO
FastChar files in `tools/resources/giro/` (the default `--iono-data`), the hop count comes from
the measured ionosphere instead of a fixed range of layer heights. Each file is one
station and day, saved as `<URSI>_<date>.txt` from

    https://lgdc.uml.edu/fastchar/getbest?ursiCode=BC840&charName=foF2,foF1,foE,foEs,MUF%28D%29,M%28D%29,hmF2,hmF1,hmE,B0,B1&DMUF=3000&fromDate=2023%2F12%2F09+15%3A30%3A00&toDate=2023%2F12%2F09+19%3A00%3A00

For each path and hop count, `tools/ionosonde.py`:

1. takes the ionosonde nearest any of the hop's reflection points (within 1500 km)
   at the recording's time, interpolated between its 5-minute soundings, dropping
   low-confidence and mis-scaled rows;
2. builds an electron-density profile from its characteristics: a Chapman E layer,
   an F1 parabola, and the IRI F2 bottomside from hmF2, B0 and B1 (no magnetic field);
3. finds the mirror heights where the virtual height of the equivalent vertical
   frequency f·cos(φ) equals the reflection height (secant law with Martyn's theorem,
   spherical Earth). Per layer there is a low ray and a high ray, and none above
   that hop's MUF.

The hop count drawn is the one whose predicted elevation is within 5° of the
measured one, closest first. Without an ionosonde near the path, or when nothing fits,
the fixed-height mirror model is used and the path table says so. The table and the
summary note name the ionosonde used, which is needed for the acknowledgement GIRO's
CC-BY-NC-SA 4.0 terms require. On 2023-12-09 only Boulder (BC840) and Austin
(AU930) have data, about 950–1250 km from most reflection points, so the profiles
are representative rather than local. Run `python tools/ionosonde.py --data
tools/resources/giro --path RXLAT,RXLON,TXLAT,TXLON --freq 13.5 --time 2023-12-09T16:00Z
--elevation 21` for one path's options.

Coastlines, borders and states come from `tools/resources/map_outlines.npz` (Natural
Earth 1:50m, public domain, cut to North America). To rebuild or widen it from
the Natural Earth downloads: `python tools/map_utils.py --build ne_50m_coastline.zip
ne_50m_admin_0_boundary_lines_land.zip ne_50m_admin_1_states_provinces_lines.zip`.

A label is given only when every other candidate fits at least 3° worse in
azimuth. The label is one station, or one network when several of its
GPS-synchronised stations fit equally well. Anything else is listed as
ambiguous and not drawn.

Every configuration in the table is a candidate, because the one in force on the
observation date is not recorded. Exports from close to your observation dates
make the results sharper.
Delay cannot help: our delays are relative to our own sweep timing, and the
tables list no sweep offsets.

On 2023-12-09 at 13.5 MHz:

* the echoes near az −84°, el 19° are the SLO network (ARG1, DCSR, ESTR, FBK1,
  LUIS, PTC1, about 1,260 km away; 1 hop at a virtual height of about 260 km);
* those near az −92° are USC (SCCI, SCDH, about 1,070 km away);
* the interferer at az −65° matches no station.

Auto-aimed videos write `look_directions.csv` (az/el per frame) into the
`--output` directory. Sky maps are in dB relative to their own peak
(`--angle-range-db`).

## Everything for every file (cluster)

`slurm/slurm_all.sh` reruns the standard plots for all ten 2023-12-09 files, one
after another, in one job. Submit it from the `slurm` folder:

    cd ~/project/$USER/lwa_radar/contrib/onohlson/slurm
    mkdir -p out                  # once: SLURM does not create the log folder
    sbatch slurm_all.sh

Its log is `slurm/out/slurm_all.out` and is replaced on each run (a job whose log
can't be opened fails without output, so `out/` must exist). The raw recordings are
read from `RAW` (`sbatch --export=ALL,RAW=/other/folder slurm_all.sh` to change it);
everything else is relative to the project folder. Per file:

1. spectrogram of the first 5 s;
2. `scan_lfm` (with `--json`);
3. for each strong waveform (best echo SNR ≥ 15 dB, at most 3 per file, picked by
   `tools/strong_waveforms.py`): an RDC1 holding only the delays around its echoes,
   named by its waveform (`<file>_rdc1_bw99p259_fsweep2.h5`); the PDP; Doppler vs
   time; the x-pol calibration (`<file>_x_cal_<tag>.h5`); and the sliding array
   delay-Doppler video (one MVDR beam at the strongest arrival) with sky maps (up to 3
   peaks marked and named), plus the middle frame of each video as a PNG.

Then it redraws the station maps (all files, and one per file) from the array
directions in the summary, and prints the merged summary. Steps that finished in
an earlier run are skipped, so a job that hits its time limit can simply be
submitted again. To redo steps or run a subset:

    sbatch --export=ALL,SKIP_EXISTING=0 slurm_all.sh
    sbatch --export=ALL,FILES="060287_010274515 060287_010275465" slurm_all.sh

A failed step is reported, the steps that need its output are skipped, and the rest
carry on.

Existing files are reused (`REUSE=0` turns this off). An RDC1, or an RDC2 that kept
its RDC1, already in `../data` is used instead of a new export when it matches. To
match, it must be the same recording with the same bandwidth (within 1 Hz) and sweep
rate, cover the waveform's delays, hold x-pol channels and the whole file (no time
cut), and have been made with the same station description. A file's existing
`<file>_x_cal.h5` is used for every waveform of that file, because the stand gains
do not depend on the waveform. `python tools/rdc_info.py ../data/*.h5` lists what
each file holds (stages, bandwidth, sweep rate, delays, channels, station
description), and `--full` adds every metadata key and the processing history:

    python tools/rdc_info.py ../data/*.h5
    python tools/rdc_info.py --find ../data --file 060287_010274515 --bandwidth -99259.377 \
        --sweep-rate 2 --d-min 12.7 --d-max 22.1 --verbose    # what would be reused, and why not

Outputs (`~/project/$USER/lwa_radar/contrib/onohlson/`):

```
plots/2023-12-09/
  processing_summary.csv, processing_summary_merged.csv   every finding / one row per signal
  station_map_all.png, station_map_all.csv                paths of every file's signals
  .done/                                                  markers of finished steps
  <file>/                                                 e.g. 060287_010274515/
    <file>_spectrogram.png
    <file>_lfm_scan.png, <file>_lfm_scan.json             waveforms, echoes, SNR
    <file>_pdp_<tag>.png                                  one per strong waveform (tag: bw99p259_fsweep2)
    <file>_doppler_time_<tag>.png
    <file>_x_ADD_mvdr_<tag>/                              sliding array delay-Doppler
      delay_doppler.mp4, delay_doppler_frame.png, look_directions.csv
      angle_plot/angle_maps.mp4, angle_maps_frame.png     sky maps
    <file>_station_map.png, <file>_station_map.csv
data/
  <file>_rdc1_<tag>.h5                                    RDC1 of one waveform, delays around its echoes
  <file>_x_cal_<tag>.h5, <file>_x_cal_<tag>.csv           x-pol calibration
slurm/out/slurm_all.out                                   the job's log
```

## Processing summary

`scan_lfm.py`, `plot_delay_doppler.py` / `sliding_delay_doppler.py` and
`plot_station_map.py` add what they find to `processing_summary.csv` in the folder
of their `--output` (the parent folder for videos), so every plot written to one
folder shares one summary. `--summary PATH` or `$LFM_SUMMARY` pick another file,
`--summary none` skips it. Re-running a command with the same input and output
replaces its earlier rows; several jobs can write at once.

The log has a few rows per file and command:

| kind | from | what |
| --- | --- | --- |
| `waveform` | scan_lfm | bandwidth, sweep rate (measured, with how), echo delay and SNR, its copies, HFRnet stations with that waveform in the band |
| `echo` | delay-Doppler, sky maps | one row per echo for the whole run: median delay, Doppler (with its range), SNR, direction (sky-map peaks, or the beam look direction) with its spread, the station named most often, `n_frames` |
| `path` | station map | station, coordinates, distance, bearing, hop count, virtual height, reflection points |

SNR (`snr_db`; merged: `scan_snr_db`, `dd_snr_db`) is 10·log10((P − N)/N): P the
echo's power (its delay-profile bin, or its delay-Doppler cell) and N the mean
noise power per bin, taken from the bins within ±25 ms of delay of the echo,
leaving out ±1 ms around every echo and copy and anything above 10× their median.
N is local because the profile's floor follows the receive filter and varies by
several dB across the sweep. The scan's contrast (peak over the profile median) is
kept in its notes.

A delay-Doppler run collects the 3 strongest cells and the sky-map peaks of every
frame, then consolidates them before writing: gating/sweep-wrap copies are
removed frame by frame, cells within 0.5 ms of delay are one echo whatever the
frame (the exact time in the file is not kept, only the first and last frame),
echoes seen in fewer than 20% of the frames are dropped, and at most 5 are kept
per file and waveform. Logs written before this are compacted the next time
anything records into them.

After each write the log is merged into `processing_summary_merged.csv`: one row
per signal (file, bandwidth, sweep rate, echo delay within 1 ms mod the sweep),
with the scan contrast, the median delay-Doppler peak, Doppler, the median
direction and its spread over frames, the station and its path. Delays are put
on the UTC-aligned sweep grid (the export `--offset` is added back), so scan and
delay-Doppler delays agree. Mapped stations not tied to a recording get their
own rows. Gating and sweep-wrap copies (a weaker row at the same Doppler, at a
pair offset ±s or at the wrap offset from a stronger echo of the same waveform)
are folded into that echo's row and listed in its `copies` column rather than
kept as signals of their own. To read it:

```bash
python tools/summary_utils.py ../plots/processing_summary.csv --min-db 15
```

## Examples

```bash
python tools/preprocess_tbn.py raw.dat --report-only
python tools/preprocess_tbn.py raw.dat --tstart 60 --tend 960 --output clean.dat

python tools/export_rdc2.py clean.dat --sweep-frequency 2 --bandwidth=-99.259377e3 \
  --pol x --bad-stands status --d-min 217.5 --d-max 219.5 --gap-fill zero \
  --integration-time 120 --hop-time 30 --output clean_rdc2.h5

python tools/plot_delay_doppler.py clean_rdc2.h5 --stands 5 --output dd_stand5.png
python tools/sliding_delay_doppler.py clean_rdc2.h5 --beamformer conventional \
  --angle-output sky --output dd_video
python tools/plot_delay_doppler.py clean_rdc2.h5 --integration-time 30 --output dd_30s.png
python tools/export_rdc3.py clean_rdc2.h5 --look 166,58 --output clean_rdc3.h5
python tools/check_array_calibration.py clean_rdc2.h5 --pol x

export LWA_SSMIF=tools/resources/ssmif/LD021_0001.tgz      # station description for 2023-12-09
python tools/calibrate_array.py clean_rdc2.h5 --output cal_13p5.h5 --csv cal_13p5.csv
python tools/plot_delay_doppler.py clean_rdc2.h5 --beamformer conventional \
  --calibration cal_13p5.h5 --angle-output sky_cal.png --output dd_cal.png
```

Tests: see "Environment" above.
