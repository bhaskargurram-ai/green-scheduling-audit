# green-scheduling-audit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25144748.svg)](https://doi.org/10.5281/zenodo.25144748)

Code, survey coding and results for:

> B. Gurram, *When green scheduling backfires: a critical survey and trace-driven audit of carbon-aware scheduling for AI clusters* (submitted to Sustainable Computing: Informatics and Systems).

The audit replays public GPU-cluster traces (Helios, Alibaba spot-GPU, MIT SuperCloud) against hourly EIA-930 grid data for 14 US balancing authorities (2021–2024). Each schedule is chosen with one carbon signal and then accounted under an average emission factor and two open marginal estimators, with job-only and facility energy and the embodied carbon of headroom. Everything runs on a CPU; the full experiment set (about 7,400 simulations) takes under ten minutes on four cores.

## Layout

| Path | Contents |
|---|---|
| `code/grid.py` | Builds hourly generation, emissions and AEF per BA from EIA-930 (PUDL) |
| `code/mef.py` | Marginal emission factors (MEF-SE, MEF-D): Fourier hour-of-day regression, day-block bootstrap (200 draws) |
| `code/mef_k.py` | Same estimators with K harmonics, for the sensitivity analysis |
| `code/prep.py` | Signal alignment and trace loaders (Helios, Alibaba, SuperCloud) |
| `code/sim.py` | Numba finite-capacity hourly simulator: FCFS, deferral, suspend–resume, agreement gate |
| `code/run_main.py` | All experiments: `main capacity window overhead years gate ideal flexfrac baselines sens sc` |
| `code/boot.py` | Re-accounts 2023 schedules under the bootstrap MEF draws |
| `code/figs.py`, `code/tabs2.py` | Figures and appendix tables |
| `survey/survey_coding.csv` | Coding of the 32 surveyed studies (9 dimensions) |
| `survey/tools/` | OpenAlex / Semantic Scholar search and snippet scripts used for the survey |
| `out/` | Every result table behind the paper (`res_*` raw runs, `S_*` reductions vs FCFS) |
| `paper/` | Generated figures and LaTeX tables |

## Reproduce

```bash
pip install -r requirements.txt
./download_data.sh                 # public inputs into ./data (not redistributed here)
python code/grid.py
python code/mef.py
for e in main capacity window overhead years gate ideal flexfrac baselines sc; do python code/run_main.py $e; done
for k in 1 5; do python code/mef_k.py $k; SIGNALS_FILE=out/sens/signals_K$k.parquet OUTTAG=_K$k python code/run_main.py sens; done
OUTTAG=_K3 python code/run_main.py sens
python code/boot.py
python code/figs.py && python code/tabs2.py
```

Set `GSA_ROOT` to run from another directory.

## Data sources and licences

- EIA-930 hourly grid data via the PUDL nightly release (Catalyst Cooperative), public domain / CC-BY.
- Helios traces: Hu et al., SC'21, https://github.com/S-Lab-System-Group/HeliosData.
- Alibaba spot-GPU trace: Duan et al., ASPLOS (GFS), https://github.com/alibaba/clusterdata.
- MIT SuperCloud dataset: Samsi et al., HPEC 2021, licensed CC BY-NC-ND 4.0. Only derived aggregate results are included here.

Code: MIT licence. Result tables and survey coding: CC BY 4.0.

## Version 2 (extended audit)

`code_v2/` extends the audit to all 35 qualifying US balancing authorities, seven grid years (2019-2025),
seven GPU traces (adds Microsoft Philly), three day-ahead AEF forecasts (persistence, weekly naive,
gradient-boosted), a temporal hold-out and an EPA AVERT check of the marginal signals, a
pre-deployment diagnostic, and bootstrap re-accounting. Results are in `out_v2/`.

```bash
bash download_data.sh                          # now also fetches Philly and AVERT
python code_v2/grid2.py && python code_v2/mef2.py   # 35 BAs, 2019-2025 signals
python code_v2/philly_prep.py
python code_v2/forecast2.py                    # learned AEF forecasts
python code_v2/run2.py main                    # 24,010 simulations, ~7 min on 4 cores
python code_v2/analyze2.py && python code_v2/mech2.py && python code_v2/val2.py
python code_v2/boot2.py && python code_v2/tabs_v2.py && python code_v2/figs2.py
```
`gpu_bench/` (branch `gpu-bench`) measures GPU power and checkpoint/restore cost on real hardware.
