# Full-simulation analyses (`fullsim`)

Analyses of reconstructed EventNtuple files (`EventNtuple/ntuple`) with MC
truth. Today there is one, `fullsim_sensitivity`, the full-simulation
counterpart of `approx_ce_sensitivity`. It computes the same S/sqrt(B) in
the best momentum window, with the same DIO background, but measures the
signal efficiency, shape and detector response from reconstructed CE mixed
with pileup, after a CE-like cut set (`run1a_v01`, pyfitter's `run1a_tsda`, with a
540-1650 ns time window), and the cosmic background on the cosmic sample
`cosmic_source` names (dataset names or files), through the same cuts
(`cosmic_source` `rate` keeps `approx_ce_sensitivity`'s flat rate).
The repo README.md, under `fullsim_sensitivity`, says how each step is
computed.

| module | what it holds |
|---|---|
| `sensitivity.py` | `fullsim_sensitivity` (the registered `SPEC`): per-file reduction, the signal/DIO/cosmic spectra (`build_spectra`) |
| `eventntuple.py` | the branch set and reader (`read_eventntuple`), trigger paths, surface ids and process codes, and `origin_codes`: what made each event's first track |
| `normalization.py` | stopped mu- per POT from the stop chain's stage efficiencies, computed from their SAM datasets as `CreateSimEfficiency.sh` does (`sim_efficiencies`, `stopped_muons_per_pot`), and the captures/DIO per stopped mu-, as Production's `normalizations.py` |
| `provenance.py` | events generated to make a file: `dh.gencount` of its nearest SAM ancestor that has one (`generated_events`) |
| `cosmics.py` | the cosmic background, shared by `fullsim_sensitivity` and `cosmic_rate`: the files grouped by dataset (`dataset_groups`), each dataset's livetime as its ntuples store it (`read_livetime`), the sample with each event's weight, rate weight and error group (`load_sample`, `count_summary`), which events count (`cosmic_counts`), the spectrum the scan sees (`cosmic_spectrum`), and the shape factor with its table (`shape_factor`, `SHAPE_FACTORS`) |
| `tune.py` | the optimize mode's table: the preselection's first track per event, the tuned variables, signal and per-event DIO weights in 0.1 MeV bins, the cosmic rows; the momentum-window scan and the window/cut alternation. The cut search is the shared optimizer `tools/analyses/optimize.py` (M. MacKenzie's port of `optimize_selection_fast.C`, also behind `optimize_selection_ntuple`); `tune.py` converts its cuts to and from that optimizer's `CutVar`s |
| `cuts.py` | pyfitter's `Analyze.define_cuts` with the cut-set versions' thresholds (`CUT_SETS`: added, never edited; one so far, `run1a_v01`), as track-level masks (`cut_masks`), its default cuts and time window, toggling by name, and the cut flow |

The window scan and DIO spectrum are imported from `approx_ce_sensitivity`,
as is the flat cosmic rate `cosmic_source` `rate` falls back to. The signal and DIO normalization is Production's:
counts for the stopped mu- NPOT gives (`normalization.py`).

## Setup

```bash
source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh
pyenv ana
cd /path/to/analysis-mcp
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # shared interactive nodes
```

No mu2e job is run. The analysis reads the ROOT files with uproot.

## Input: CE mixed with pileup

CeMLeadingLogMix1BB EventNtuple files, e.g.
`/pnfs/mu2e/tape/phy-nts/nts/mu2e/CeMLeadingLogMix1BB/MDC2025au_best_v1_1-001/root/*/*/nts.*.root`
(about 8k events and 470 MB each). The digitization filter keeps about 41%
of the generated events, so the efficiency's denominator is the events
generated, not the events in the file: each file's `dh.gencount`, looked up
in SAM on its parent mcs file (20000 for the file below). Where SAM cannot
be reached, pass the sum as `n_generated`.

## Running `fullsim_sensitivity`

```python
import glob
from tools.analysis_tools import run_analysis

D = "/pnfs/mu2e/tape/phy-nts/nts/mu2e/CeMLeadingLogMix1BB/MDC2025au_best_v1_1-001/root"
result = run_analysis(
    "fullsim_sensitivity",
    output_dir="output/cemix",
    data_files=sorted(glob.glob(f"{D}/*/*/nts.*.root"))[:10],
    parameters={"cosmic_source": "rate"},   # required. The flat rate: this
                                            # campaign's cosmic mix stores
                                            # no livetime
    timeout_s=7200,                         # ~6 s per 8k-event file
)
print(result.status, result.message)   # message: one-line summary, or the error
result.metadata["sensitivity"]         # every metric is in metadata
```

On `nts.mu2e.CeMLeadingLogMix1BB.MDC2025au_best_v1_1-001.001430_00000000.root`
alone: 20000 events were generated and 8212 reached the ntuple (acceptance
0.41), and 3595 give a CE passing the `run1a_v01` cuts in 540-1650 ns
(efficiency 0.18). For 1e18 POT (46.7 conversions at R_mue = 1e-13) the
best window is [103.5, 104.7] MeV/c with S = 5.62, cosmics 1.90 and DIO
0.0011: S/sqrt(B) = 4.07 (cosmics from the flat rate, as the test runs it).

The run above (first 10 files, default `run1a_v01` cuts, 540-1650 ns)
gives efficiency 0.178 from 35670 CE and, for 1e18 POT, cosmics 1.90 and
S/sqrt(B) = 3.98. Measuring the cosmics instead (`cosmic_source` dataset
names or paths) needs a cosmic sample whose ntuples store the livetime: the
MDC2025au cosmic mix made like these files
(`nts.mu2e.CosmicSignalMix1BB.MDC2025au_best_v1_1-001.root`) stores none
and is refused.

### Parameters

| parameter | default | what it does |
|---|---|---|
| `npot`, `mean_pot_per_event` | as `approx_ce_sensitivity` | NPOT, and the on-spill time they imply, which the cosmics are scaled to. |
| `cosmic_source` | required | One or more comma-separated SAM dataset names: measure the cosmics on those, e.g. the official cosmic mix made with the inputs' configuration and mix. A path (anything with a `/`): comma-separated EventNtuple `.root` files, directories or globs on disk, each file name once and each a Mu2e file name. `rate`: flat at `cosmic_rate_per_s_per_mev`, reading no cosmic files. Each dataset is one part of the cosmic flux: its events count against its own livetime and the datasets' rates add (a split sample's main and decay streams go in together). An event's weight is the `FamilySplit` weight where its file stores one (a FamilySplitSource split sample; copies of one input event, event // 4000, count once in the error), else 1. `cut_mode` `optimize` refuses a split or multi-dataset sample. The livetime is the one the ntuples store per subrun; ntuples older than EventNtuple 6.17 store none and are refused. A setting that cannot work is refused before any file is read. |
| `cosmic_max_files` | 0 (all) | Read only the first this-many files by name of each cosmic dataset; the livetime counts only those. With `cut_mode` `optimize` the sample is read too, for the fixed-cut result. |
| `cosmic_shape` | `flat` | `flat`: the weighted cosmic count in [100, 110) MeV/c spread evenly per MeV/c, never below 2.303 tracks of the weight one track carries (the 90% CL limit for none seen; the largest over datasets of mean event weight x on-spill time / livetime), so a track seen never lowers the rate; for one unweighted dataset, max(n, 2.303) x the weight. `measured`: binned as they are, weighted, with no floor; the scan then finds windows between single events, so read it as a check. |
| `cosmic_rate_per_s_per_mev` | as `approx_ce_sensitivity` | The flat rate, with `cosmic_source` `rate` only; any other value is refused when the cosmics are measured. |
| `cosmic_rate_rel_err` | -1 (unknown) | With `cosmic_source` `rate`: the given rate's relative error (`cosmic_rate`'s `rate_rel_err`), which `sensitivity_rel_err` carries. -1: unknown, and `sensitivity_rel_err` is -1. Below 0 other than -1, or any value other than -1 when the cosmics are measured, is refused. |
| `stopped_muons_per_pot` | 0 (compute from SAM) | Stopped mu- per POT: MuBeamCat x MuminusStopsCat efficiency x 1000. Signal and DIO scale with NPOT times this. 0 computes it in SAM from the chain `stop_datasets` gives; a number (7.67e-4 for the MDC2025 chain) skips SAM. |
| `stop_datasets` | `auto` | The stop chain. `auto` traces it from the inputs' SAM ancestry: the MuminusStopsCat dataset the CE were generated from, then the MuBeamCat dataset that came from (for the MDC2025au_best_v1_1 CE mix, `sim.mu2e.MuBeamCat.MDC2025ab.art, sim.mu2e.MuminusStopsCat.MDC2025ac.art`). Or name the datasets, one per stage, for inputs whose ancestry is not in SAM. Each stage's efficiency is events in the dataset over events generated (`event_count` / `dh.gencount`, summed over its files), as `mu2eGenFilterEff` computes it, so no conditions-database table is needed. |
| `rmue` | 1e-13 | R_mue, relative to capture: the expected CE count is NPOT x `stopped_muons_per_pot` x 0.609 x `rmue`. |
| `n_generated` | 0 (look up in SAM) | Events generated to make the inputs: the efficiency's denominator. |
| `upstream_eff` | 1 | An extra efficiency factor for a loss `dh.gencount` does not count. Scales the signal and the DIO. |
| `cut_set` | `run1a_v01` | The cut-set version: `run1a_v01` (pyfitter's `run1a_tsda`: Run 1A selection, signed d0 in (-60, 94) mm, TSDA veto), the only one so far; any other name is an error. Versions are added, never edited. Sets the thresholds, the default cuts and the default `time_window`. |
| `time_window` | empty (the cut set's) | `t_low,t_high` (ns) a CE's time at the tracker front must fall in: 540,1650 for `run1a_v01`. The momentum window is scanned. |
| `trigger_paths` | `apr_TrkDe_80m70p, cpr_TrkDe_80m70p` | Paths for `or_trigger`: an event passes if any of them fired. With or without the `trig_` prefix. A path the file does not record is an error that lists the ones it does. |
| `enable_cuts`, `disable_cuts` | empty | Comma-separated cut names to add to or drop from the default set. An unknown name is an error that lists the known ones. |
| `trkqual_min`, `trkpid_min` | -1 (the cut set's) | Thresholds of `good_trkqual` and `good_trkpid`: 0.145, 0.574 for `run1a_v01`. |
| `cut_windows` | empty (the cut set's) | Limits to use instead of the cut set's, as `name=low:high,...`, e.g. `tandip=0.50:0.8787,d0=-60:94`. Names: `tandip` (`pz_over_pt`), `d0` (`within_d0`, mm), `t0err` (`within_t0err`, ns, high only), `nactive` (`has_hits`, low only). A side left empty keeps the cut set's. For example, the CE of a target moved toward the tracker start in a lower field and arrive at lower tan(dip). Give `cosmic_rate` the same limits, and reconstruct its cosmics with the target at the same position too: `has_st` and `st_boundary` extrapolate the track to the target of the job's geometry, so a rate measured at the standard position is too low for a target moved toward the tracker. `cut_mode` `optimize` starts its search from the cut set's limits either way. |

### Cuts

The cut set `run1a_v01` is pyfitter's `run1a_tsda` (`VERSION_CUTS['run1a_tsda']` in
pyfitter's `config.py`, applied as its `analyze.py` does), in pyfitter's
order: `has_a_track`, `is_good_track`, `has_trk_front_seg`,
`is_reco_electron_or_positron`, `has_downstream`, `charge_selection`,
`or_trigger`, `upstream_veto`, `no_multi_trk_veto`, `good_trkpid`,
`pz_over_pt`, `within_d0`, `st_boundary`, `has_st`, `no_opa`, `no_tsda`,
`good_trkqual`, `has_hits`, `within_t0err`, `no_crv_veto`. `within_d0`
(the signed d0 = maxr - 2|rad| at the tracker front, as Mu2eEvtAna
`Track_t::D0Front`) and `no_tsda` (`trk.tsdainter == 0`) are on by
default. A file without `trk.tsdainter` is refused unless `no_tsda` is
disabled. On the CE mix file above,
`run1a_v01`'s relative cut efficiencies match pyfitter's `au_run1a_tsda`
cut flow within the file's statistics. Its
fit ranges, `in_mom_range` (100-110 MeV/c) and `within_t0` (540-1650 ns),
are available with `enable_cuts` but off by default: here the momentum
window is scanned and the time window is `time_window`. With every cut on,
the cut flow on the file above is pyfitter's, cut for cut.

`no_early_calo` is ours, not pyfitter's, and off by default
(`enable_cuts=no_early_calo`; give `cosmic_rate` the same). It vetoes a track
with a calorimeter cluster above 50 MeV 5-150 ns before it: the cosmic muon
that made the electron crossed the calorimeter first (about 190 MeV). A
conversion electron has its own cluster only after the tracker. On
`CeMLeadingLogMix1BB.MDC2025bi_best_v2_0` it costs 0.34% of the selected CE
(93 of 27,043), all by chance pileup; at 20 MeV it would cost 30%.

Two cuts follow what pyfitter's code does rather than what its comments
say. The upstream and multi-track vetoes ask for `trk.t0`, which pyfitter
never reads, so they time each track by its tracker-front segments (the
first one, and the mean). `good_trkpid` also requires a calorimeter
cluster with energy above 0 in the event. `CUT_DESCRIPTIONS` in `cuts.py`
defines each cut, and the log prints them next to the cut flow.

### Outputs

In `output_dir`:

- `fullsim_sensitivity.log`: the inputs and assumptions, the cut flow, the
  selected events by origin, the efficiency, the best window and the top
  windows scanned.
- `cut_flow.csv`: events with a track passing each cut so far.
- `figures/`: `sig_vs_bkg.png`, `response.png` (reconstructed minus true
  momentum), `mom_vs_time.png`.

| metric | meaning |
|---|---|
| `sensitivity` | S/sqrt(B) in the best window |
| `sensitivity_rel_err` | its relative error from the window's CE count (binomial, `n_signal_window` of `n_events_generated`) and the cosmic rate's error times the cosmic share of B, halved by the square root; leaves out the DIO and stopped-muon errors, any cosmic shape inside 100-110 MeV/c and the best-window optimism. -1 when the cosmic error is unknown: `rate` without `cosmic_rate_rel_err`, the `measured` shape, or a scored upper limit |
| `signal_mom_low_mevc`, `signal_mom_high_mevc` | the momentum window (bin centres, as `approx_ce_sensitivity`) |
| `signal_time_low_ns`, `signal_time_high_ns` | the time window |
| `signal_rate`, `dio_background`, `cosmic_background`, `total_background` | S and B in the window, for `npot` |
| `signal_efficiency`, `signal_efficiency_window` | CE passing cuts and time window per CE generated, overall and in the momentum window |
| `n_signal_window` | reconstructed CE in the window's bins, the events `signal_rate` counts |
| `n_events`, `n_events_processed`, `n_events_selected`, `n_events_counted` | events read, processed by the ntuple job, with a selected track, and counted as signal |
| `n_events_generated`, `acceptance` | events generated for the inputs, and the fraction of them that reached the ntuple |
| `n_files`, `npot`, `upstream_eff`, `cosmic_rate_per_s_per_mev`, `stopped_muons_per_pot`, `rmue` | the inputs behind the numbers (`cosmic_rate_per_s_per_mev` is the measured one unless `cosmic_source` is `rate`) |
| `cosmic_livetime_s`, `n_cosmic_datasets` | the cosmic sample's livetime (summed over its datasets) and its datasets (-1 with `rate`) |
| `cosmic_n_eff`, `cosmic_rate_rel_err` | the effective number of cosmic tracks in 100-110 MeV/c and the rate's relative error, copies of one input event counted once (0 and -1 with no track; with `rate`, `cosmic_n_eff` is -1 and `cosmic_rate_rel_err` echoes the `cosmic_rate_rel_err` parameter) |
| `n_cosmic_files`, `n_cosmic_events`, `n_cosmic_counted`, `n_cosmic_flat_range`, `cosmic_upper_limit` | cosmic files and events read, cosmic tracks passing in the time window, those in 100-110 MeV/c, and 1 if fewer than 2.303 were seen and the limit was scored (-1 with `rate`). The files read are in `cosmic_sample.files` |
| `n_stopped_muons`, `n_conversions` | stopped mu- for `npot`, and the CE they give at `rmue` before any efficiency |
| `opt_*` | `cut_mode="optimize"` only, -1 otherwise: see below |

### Tuning the selection: `cut_mode="optimize"`

With `cut_mode="optimize"` the fixed result above is reported unchanged, and
the selection is also tuned on the inputs:

- **Preselection**: the active cuts' vetoes and requirements (trigger,
  upstream and multi-track vetoes, a calorimeter cluster, no OPA, no TSDA,
  CRV), as `enable_cuts` and `disable_cuts` leave them, and the time window,
  fixed. The cosmic mix passes the same preselection, so any of them can be
  kept or dropped. The stopping-target cuts are dropped, as in
  M. MacKenzie's `optimize_target_selection_fast`: they assume the standard
  target. The time window is not tuned: it stands against radiative pion
  captures and the beam flash, which this background model does not hold.
- **Tuned**: rectangular cuts on cos(theta) (from tan(dip)), R(max), signed
  d0, TrkQual, TrkPID, t0err and N(active), from the cut set's thresholds,
  and the momentum window, alternating with the cuts.
- **Signal**: the inputs' true CE, as in the fixed mode.
- **DIO**: each CE event, with its own momentum change, stands in for a DIO
  electron: its DIO weight is the theory spectrum integrated over the true
  energies that land in the window. Summed over events this is the fixed
  mode's folded DIO; per event it passes or fails the cuts with its CE.
- **Cosmics**: the cosmic nts sample the fixed mode measures on
  (`cosmic_source`, e.g. the `CosmicSignalMix1BB` made like the inputs),
  read once for both modes: each file's first preselected track per event,
  kept where a cosmic made it, in the time window and 100-110 MeV/c, flat
  over that range and scaled to the window. Each track stands for (on-spill
  time / the sample's livetime) run tracks, the livetime being the fixed
  mode's (stored in the ntuples); it takes one unweighted dataset. The mix is
  reconstructed with the inputs' own code, conditions and pileup, so its
  TrkQual, TrkPID, N(active) and t0err match the CE rows'. Every species is
  kept at that same weight: many of the preselected cosmic tracks are muons,
  and without them the search would drop TrkPID for free. Optimize mode
  needs the mix: `cosmic_source` `rate` is an error in it.
- **Search**: the shared optimizer (`tools/analyses/optimize.py`, as
  `optimize_selection_ntuple`): the macro's greedy path and five randomized
  paths from no cut, the cut set and the previous round as further starts,
  each refined by a local search; on the Punzi FoM `S/(1.28/2 + sqrt(B))`. Cuts and window
  are chosen on even event numbers and every `opt_*` FoM below is on odd
  ones, so the gain is not the search's own optimism.

| metric | what it is |
|---|---|
| `opt_punzi_test`, `opt_punzi_train` | Punzi FoM of the tuned selection on the odd (reported) and even (chosen) events |
| `opt_seed_punzi_test`, `opt_seed_punzi_train` | the same for the cut set's own selection (no stopping-target cuts) in its best window |
| `opt_gain_test` | `opt_punzi_test / opt_seed_punzi_test` |
| `opt_signal_test`, `opt_background_test`, `opt_seed_*` | S and B behind them, for `npot` |
| `opt_window_*_mevc`, `opt_seed_window_*_mevc` | the momentum windows |
| `opt_cut_<var>_low`, `opt_cut_<var>_high` | the tuned cuts; an edge never placed (no cut there) is NaN |
| `opt_n_ce_rows`, `opt_n_cosmic_rows` | CE and cosmic rows of the table |
| `opt_cosmic_livetime_s` | the cosmic sample's stored livetime (s), as `cosmic_livetime_s` |

The search was checked against the macro itself: on the macro's own
in-memory table for `st37plus6up6dn` (dumped from it), the port finds S/sqrt(B)
2.296 (train) and 2.443 (test) against the macro's 2.299 and 2.451, with the
same cuts within their flat directions.

### Stopped muons per POT for another campaign

Nothing to set: with `stop_datasets` at `auto`, the chain is traced from
the input files' SAM parents. The CE mix file's ancestry is

```
nts.CeMLeadingLogMix1BB -> mcs -> dig -> dts.CeMLeadingLog.MDC2025ap
  -> sim.MuminusStopsCat.MDC2025ac -> sim.TargetStopsCat -> sim.TargetStops
  -> sim.MuBeamCat.MDC2025ab
```

and each generation follows one file per parent dataset, so it takes a few
SAM lookups however many parents a concatenated file has. Files of one
input dataset are traced once. Inputs that trace to different chains, or a
generation with two MuminusStopsCat datasets, are an error. For inputs
whose ancestry is not in SAM (e.g. a renamed local file), name the chain:
`"sim.mu2e.MuBeamCat.<config>.art, sim.mu2e.MuminusStopsCat.<config>.art"`.

The efficiencies are computed from SAM as Production's
`Scripts/CreateSimEfficiency.sh` computes them with `mu2eGenFilterEff`,
before anything is loaded into the SimEfficiencies2 table, so a chain that
was never put in the database works. The log and `metadata.sim_efficiencies`
give each stage's dataset, file count, passed and generated events.

The same from Python:

```python
from tools.analyses.fullsim import normalization
chain = normalization.stop_chain_of_inputs([nts_file_name])  # SAM file names
stages = normalization.sim_efficiencies(chain)
normalization.stopped_muons_per_pot(stages)   # 7.67e-4
```

A table that is in the database (`dbTool print-run --purpose Sim_best
--version v1_1 --run 1430 --table SimEfficiencies2 --content`) or a
`mu2eGenFilterEff` output file can still be read with
`normalization.parse_sim_efficiencies` and passed to `stopped_muons_per_pot`.

## Using the pieces directly

```python
from tools.analyses.fullsim import cuts, sensitivity
from tools.analyses.fullsim.provenance import generated_events

active = cuts.active_cuts(enable="", disable="has_st")
ev = sensitivity.reduce_file(path, active, cuts.TRKQUAL_MIN, cuts.TRKPID_MIN)
# one entry per selected event: p, t at the tracker front, p_true, origin
ce = ev["origin"] == 168
n_generated = generated_events(path.name)        # SAM dh.gencount
spectra = sensitivity.build_spectra(ev["p"][ce], ev["p_true"][ce],
                                    n_generated, 1.0, 1e18, 1.6e7, 1.282e-5)
```

Read files one at a time (`reduce_file`) and `combine` the results, so the
jagged arrays for many files never sit in memory at once.

## Adding a full-simulation analysis

Read the input with `read_eventntuple`, and add any branches you need to
`BRANCHES` there. Select tracks with `cut_masks` / `apply_cuts`, so every
analysis applies the same cuts. The EventNtuple already pairs each track
with its truth (`trkmcsim`, `trksegsmc`), so no kinematic matching is
needed. Then write a module here that defines a `SPEC`, add
`"fullsim.<module>"` to `_ANALYSIS_MODULES` in `tools/registry.py`, and add
tests. The tests build EventNtuple groups in memory (`_eventntuple` in
`tests/test_tools.py`), because uproot cannot write EventNtuple's nested
branches.

## Tests

`python3 tests/test_tools.py` covers the cuts, the track-pair vetoes, the
trigger OR, origins, reduction, the generated-event lookup (with a fake SAM), stopped muons per
POT and the signal/DIO/cosmic normalization on
synthetic events. When the CeMLeadingLogMix1BB file above is on disk it
also checks pyfitter's cut flow, the measured efficiency, the window and
the acceptance and `upstream_eff` scaling on it (with `n_generated`
given and `cosmic_source` `rate`, so it needs no network). The cosmic
tests cover grouping files by dataset, the stored livetime and what is refused (a subrun listed twice,
no value or a non-positive one), event weights and their errors, which
tracks count, the flat and measured spectra with the 2.303 floor, datasets
adding, `cosmic_max_files`, path sources, and bad settings refused before
any file is read. One test names the real MDC2025au cosmic mix and expects
it refused for storing no livetime; it skips only when
SAM or the files cannot be reached. The optimize mode's search is tested on toy events through the
shared optimizer (the obvious cuts, the cut conversion and unplaced edges,
half-integer edges, tiny DIO weights beside large cosmic ones), its DIO
weights against the spectrum, the cosmic mix's rows (in range and time,
muons kept, weighted by livetime), a toy in which TrkPID must stay cut
against cosmic muons, the preselection following
`enable_cuts`/`disable_cuts`, the seed's run1a d0 window, and, on the CE
mix file, a full run with toy cosmic-mix tracks.
