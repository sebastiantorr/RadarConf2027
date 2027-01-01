# Weather Radar Signal Processing: From Raw Returns to Operational Data Products

Interactive notebooks for the tutorial taught at the IEEE Radar Conference 2027 (Bangalore, May 2027) by Sebastián Torres and Rakshith Jagannath (CIWRO, University of Oklahoma).

The notebooks run in the browser with JupyterLite, so there is nothing to install:

https://sebastiantorr.github.io/RadarConf2027/

Start with `nb0_start_here.ipynb`. It checks that your browser runs the notebooks and has the course map, the notation and a description of the data. Each notebook can take 30 to 60 seconds to start the first time while the browser loads Python, so please open them once before the tutorial.

## Notebooks

| File | Topic |
|---|---|
| `nb0_start_here.ipynb` | Start here: browser check, course map, notation |
| `nb1_random_signals.ipynb` | Random signals from a distributed target |
| `nb2_doppler_spectrum.ipynb` | The Doppler spectrum and the autocorrelation |
| `nb3_moment_estimators.ipynb` | Spectral moment estimators |
| `nb4_polarimetric.ipynb` | Polarimetric variables |
| `nb5_ground_clutter.ipynb` | Ground clutter |
| `nb6_range_velocity_ambiguities.ipynb` | Range and velocity ambiguities |
| `nb7_data_quality_scan_design.ipynb` | Data quality and scan design |

Every notebook imports `content/wxr.py`, the course module with the simulator, the estimators and the plotting panels. `content/data/ktbw_sector.npz`, used by notebooks 1, 4, 5 and 6, is a short extract of WSR-88D (KTBW) time series from 28 September 2022, and `content/data/ktbw_ppi.npz` holds the reflectivity and velocity images of the same scan, from the NEXRAD Level II archive. `content/data/ktbw_zdr.npz`, used by notebook 4, holds that archive's calibrated differential reflectivity at the same gates. `content/data/ktbw_rv.npz`, used by notebook 6, holds its echo powers and velocities along five radials and around the eyewall. The radar images that open the notebooks also come from the NEXRAD Level II archive: `content/data/moore.npz` (the Moore, Oklahoma, tornado of 20 May 2013 from four radars; notebooks 1, 2, 4 and 7), `content/data/krax_scans.npz` (Hurricane Matthew, KRAX, 8 October 2016; notebook 3) and `content/data/ktbw_filter.npz` (Hurricane Ian, KTBW; notebook 5). The other time series in `content/data/` are simulated, in the course's data format, so those notebooks can show the true values next to the estimates.

## Running locally

```
conda env create -f environment.yml
conda activate radarconf27
cd content
jupyter lab
```

The site is rebuilt from `content/` and published to GitHub Pages on every push to `main` (`.github/workflows/deploy.yml`).

## License

© 2027 Sebastián Torres and Rakshith Jagannath. The notebooks, code and data in this repository are licensed under the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0); see `LICENSE` or https://creativecommons.org/licenses/by-nc/4.0/.

The exceptions are `content/data/ktbw_sector.npz`, `content/data/ktbw_ppi.npz`, `content/data/ktbw_zdr.npz`, `content/data/ktbw_rv.npz`, `content/data/ktbw_filter.npz`, `content/data/moore.npz` and `content/data/krax_scans.npz`, extracts of NEXRAD (WSR-88D) data. NEXRAD data are freely available, and the license above does not restrict their use.

## Contact

Sebastián Torres, sebas@ou.edu
