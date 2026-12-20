# analysis-mcp

An example MCP server that exposes Mu2e analyses as agent tools. An agent asks
which analyses exist, then runs one — either a mu2e job over art file(s):

```bash
mu2e -c <the analysis' fcl> -s <data file>     # one file
mu2e -c <the analysis' fcl> -S <file list>     # several, one path per line
```

or a Python computation over a ROOT file. Fourteen analyses ship: energy
deposition and approximate step-count occupancy (`edep`), event counts
(`count`), muon stopping rate (`muon_stop_rate`), approximate CE sensitivity
(`approx_ce_sensitivity`) and its full-simulation counterpart
(`fullsim_sensitivity`), the cosmic-ray background rate after its cuts
(`cosmic_rate`, counted in its range, or in a wider one carried there by
the sample's own fitted shape) and the shape factor that can carry it
instead (`cosmic_shape`), muon stops per material (`stop_materials`), the
online trigger's efficiency, rate and processing time (`trigger_efficiency`,
`trigger_rate`, `trigger_timing`), the trigger efficiency read from
EventNtuples, overall and as a function of a variable
(`trigger_efficiency_ntuple`, `trigger_efficiency_ntuple_binned`), the
Offline signal-track efficiency (`offline_efficiency_ntuple`), paired
comparisons of two ntuple sets (`paired_comparison_ntuple`), and
detector occupancy from digi, reco and EventNtuple files
(`occupancy_digi`, `occupancy_reco`, `occupancy_ntuple`). Adding more is one
small module each.

Built to the same pattern as
[`spectra-mcp-server`](https://github.com/HEP-KE/spectra-mcp-server), so the
`multiagent-client-demo` client in `../multiagent-client-demo` (or Claude
Code, Claude desktop, Codex, Cursor) can drive it unchanged.

## The one idea

> **The science code stays in usual Python. The MCP wrapper only publishes it.**

- `tools/` is an ordinary package that never imports MCP.
- `analysis_mcp_server/` is a generic wrapper: it reads one line of config from
  `pyproject.toml`, imports the science package, and registers every function
  in its `__all__` as an MCP tool.

```toml
[tool.mcp-server]
tool_modules = ["tools"]
```

Type hints, Pydantic `Field` constraints, and docstrings become the tool
schema agents see.

## Layout

```
tools/
  spec.py             AnalysisSpec, ParamSpec, RunContext/RunOutcome, ArtifactResult
  mu2e_env.py         where Offline comes from: work area, Musing, or tarball
  mu2e_job.py         running mu2e: -s/-S inputs, logs, timeouts
  catalog.py          SAM definitions, metacat datasets and registered file
                      names -> /pnfs paths; tape staging check
  spectrum.py         bin contents on a uniform grid: rebin, regrid, smear
  selection.py        event selections: a safe cut expression over arrays
  registry.py         the catalogue: name -> AnalysisSpec
  analyses/
    edep.py                    energy deposition: fcl + summary parser
    count.py                   events, gen events, optional prescale + the
                               parsing/job muon_stop_rate builds on
    muon_stop_rate.py          stopping rate: count.py + the mu-/mu+ split
                               + POT scaling
    approx_ce_sensitivity.py   CE sensitivity from the EdepAna tree
    stop_materials.py          stops per material from <module>/stopmat
    trigger.py                 the trigger job (paths + prescales) and its
                               parsing, shared by the three below
    trigger_efficiency.py      fraction of signal events triggered
    trigger_rate.py            trigger rate on pileup, overall and per path
    trigger_timing.py          trigger processing time per event on pileup
    trigger_efficiency_ntuple.py  trigger efficiency from EventNtuple
                               trig_<path> branches, for a track selection
    trigger_efficiency_ntuple_binned.py  the same, in bins of a track or
                               MC variable (p_front, mc_p_front, mc_npot, ...)
    occupancy.py               the OccupancyAna job (per-run fcl, summary
                               table, tree), shared by the two below
    occupancy_digi.py          digi occupancy of dig files
    occupancy_reco.py          hit/cluster occupancy of mcs/rec files
    occupancy_ntuple.py        the same counts read from an EventNtuple
    edep_occupancy.py          EdepAna's occupancy histograms: per-microbunch
                               scaling, peak channel rates, plots; reuses
                               edep.py's job and fcl
    edep_occupancy_combine.py  adds those histograms over pileup components
    fullsim/                   full-simulation analyses of EventNtuple
      eventntuple.py           reading EventNtuple/ntuple; MC origin of a track
      cuts.py                  the CE-like track cuts (cut set run1a_v01)
      cosmics.py               the cosmic background: datasets, stored livetime, weights
      sensitivity.py           fullsim_sensitivity: S/sqrt(B) in the best window
  analysis_tools.py   the MCP tools: list_analyses, run_analysis
  __init__.py         __all__ — ONLY these names become tools
analysis_mcp_server/  generic drop-in wrapper (FastMCP): server.py, cli.py
fcl/                  the fcl the art_files analyses run (spec.FCL_DIR)
tests/test_tools.py   parsers, registry, input handling — no mu2e, no MCP
```

The split that matters: **the shared machinery (`mu2e_job.py`, `spectrum.py`)
knows how to run jobs and handle binned spectra but nothing about physics;
`analyses/*.py` knows the physics.** The registry joins them, and the two tools
are generic over it.

Each analysis declares an `input_kind`, which is the only thing the generic
layer needs to know about the difference between them:

| input_kind | what it consumes | what its runner does |
|---|---|---|
| `art_files` | mu2e art file(s) | runs an fcl with `mu2e`, parses the job's stdout |
| `root_file` | a ROOT file from an earlier analysis | Python computation over its histograms or tree |

## Tools

| tool | what it does |
|---|---|
| `list_analyses(analysis=None, detail=False)` | catalogue. With no arguments, short: each analysis' description, `input_kind`, metric names, `takes_data_files`, and its `parameters` (required, kind, default, range; no descriptions). `analysis="<name>"` gives that one in full (parameter descriptions, defaults and ranges, units, input hint, fcl); `detail=True` gives every analysis in full (~120 kB, more than an agent's tool-result limit) |
| `run_analysis(analysis, output_dir, data_file=None, data_files=None, dataset=None, max_files=None, reference_file=None, reference_files=None, reference_dataset=None, parameters=None, max_events=None, timeout_s=900)` | run one analysis, return its metrics |

Both return the same `{status, files, message, metadata}` contract, so a
workflow can chain several runs and collect `metadata` uniformly.

### The analyses

| analysis | input | reports |
|---|---|---|
| `edep` | art file(s) | average calo/tracker energy deposition per event and per generated event, the events passing a `selection`, and (with an Offline that has the step counts) approximate calo/tracker hit counts from detector steps |
| `count` | any art file with subrun bookkeeping | events kept per generated event, dividing out a prescale only if you name the filter |
| `muon_stop_rate` | `sim.*.TargetStops.*.art` | stopped muons per generated event and per POT, from the file's event count, generated-event count and output prescale |
| `approx_ce_sensitivity` | `nts.*.root` from `edep` | `S/sqrt(B)` for the best momentum window (or, with `cut_mode="box"`, the best momentum/time/R(max)/d0/cos box), with the cuts and its signal/DIO/cosmic counts; and the median expected 90% CL limit on R_mue in its own momentum window |
| `stop_materials` | `nts.*.root` file(s) from the stop-finding job (e.g. MuBeam) | muon stops per material, and per generated event for the `n_gen_events` you supply |
| `fullsim_sensitivity` | reconstructed CE-mixed-with-pileup EventNtuple `nts.*.root` file(s), e.g. CeMLeadingLogMix1BB | `S/sqrt(B)` for the best momentum window, as `approx_ce_sensitivity`, with the signal efficiency and detector response measured after the CE-like cuts |
| `cosmic_rate` | cosmic EventNtuple `nts.*.root` file(s), e.g. a design point's split main and decay streams | the cosmic-ray background rate per second per MeV/c after `fullsim_sensitivity`'s cuts, each event counting its weight over its dataset's stored livetime, datasets adding; feeds `fullsim_sensitivity` with `cosmic_source` `rate` |
| `cosmic_shape` | cosmic EventNtuple `nts.*.root` file(s) | the share of the cosmic rate in 90-130 MeV/c that falls in 100-110, per MeV/c, after `fullsim_sensitivity`'s cuts; feeds `cosmic_rate`'s `shape_factor` (`shape_method` `factor`) |
| `trigger_efficiency` | signal digi art file(s) | fraction of events in which a given trigger path fired on the simulated primary (or, with `require_signal_match=0`, on anything), and per path |
| `trigger_rate` | pileup digi art file(s); default: mu2e-trig-config's CI sample | trigger rate in Hz averaged over the cycle (duty factor from `batch_mode`) and on spill, overall and per path |
| `trigger_timing` | pileup digi art file(s); default: mu2e-trig-config's CI sample | trigger processing time per event: mean, median, tail; per path and per module |
| `trigger_efficiency_ntuple` | EventNtuple file(s) with `trig_<path>` branches | of events with a track passing a selection (every event, for an empty one), the fraction any given path accepted, and per path |
| `trigger_rate_ntuple` | pileup EventNtuple file(s) with `trig_<path>` branches, e.g. NoPrimaryMix1BB | trigger rate in Hz, as `trigger_rate`, from the recorded decisions: per entry (a path, or an OR of paths `a \| b`) and for any entry |
| `trigger_efficiency_ntuple_binned` | EventNtuple file(s) with `trig_<path>` branches | the same, in bins of a track variable or expression (reco or true momentum at the tracker front, beam intensity, ...), with a figure, CSV table and ROOT histograms |
| `offline_efficiency_ntuple` | simulated signal EventNtuple file(s) (MC truth), optionally with `trig_<path>` branches | share of events with a truth-matched CE track (found / reco / loose / quality), and with `trigger_paths` the trigger efficiency overall and given a reco track, with binomial errors |
| `paired_comparison_ntuple` | EventNtuple file(s) of the same events as `reference_file(s)`, with `trig_<path>` branches | events matched by (run, subrun, event): for a path or OR of paths the events gained/lost, McNemar z, efficiency change with its paired error and, for a background sample, the rate change in Hz; optionally the same for an Offline level |
| `selection_efficiency_ntuple` | EventNtuple file(s) | fraction of events with a track passing a selection, of all ntuple events or of those passing a `denominator` cut |
| `momentum_resolution_ntuple` | simulated EventNtuple file(s) (MC truth) | momentum resolution and energy loss before the tracker for tracks passing a selection: plots, histograms, mean/rms/median/sigma68 |
| `calo_cluster_resolution_ntuple` | simulated EventNtuple file(s) (calo MC truth) | calorimeter cluster dE (reco minus true energy) and dT (reco time minus earliest true deposit) for clusters passing a selection: plots, histograms, mean/rms/median/sigma68 |
| `variable_comparison_ntuple` | two sets of EventNtuple file(s): the input (new) and a `reference_file(s)` (baseline) | one track or cluster variable compared: overlaid distributions with ratio, shifts and a KS test, and, for the same events, how many changed, gained or lost and by how much |
| `muon_stops` | `sim.*.TargetStops.*.art` (or PolyStops / IPAStops) | where (z, radius), when and with what momentum at ST_In the muons stopped: metrics, plots, ROOT histograms |
| `edep_occupancy` | dts art file(s) of ONE pileup component | detector occupancy and dose per microbunch, and the peak channel rates (straw, straw row over six panels, crystal, crystal-centre radius per calo disk) in kHz and MeV/s, with plots; needs an Offline with the EdepAna occupancy histograms |
| `edep_occupancy_combine` | `occupancy_per_microbunch.root` file(s) from `edep_occupancy` | the same metrics for the sum of the components (channel by channel, not a sum of peaks), and each component's share of the peak channels |
| `total_edep_per_pot` | none: parameters only (earlier `edep` and `muon_stop_rate` metrics) | the early electron-beam flash, early muon-beam flash and muon-stop pileup depositions per POT, their total and each one's share |

`approx_ce_sensitivity` declares `produced_by = ["edep"]`, so chaining is
discoverable: run `edep`, then pass the `nts.*.root` from its `files` to the
sensitivity.

### Parameters

Analyses declare their own physics knobs, passed as `parameters`:

```python
run_analysis(analysis="approx_ce_sensitivity",
             data_file=".../nts.owner.edep.Run1B.001800_00000000.root",
             output_dir=".../sens",
             parameters={"sig_eff": 0.1})     # npot and the cosmic rate
                                              # fall back to their defaults
```

`list_analyses` reports each parameter's description, default, range, and
whether it is required; unknown, missing, non-finite, or out-of-range values
come back as a plain error naming the offender. A parameter is a number unless
its `kind` is `"text"`, which is for the ones that name something in the job's output —
like `muon_stop_rate`'s `prescale_filter` — or, as with `selection`, are an
expression.

### Selections

`edep` and `approx_ce_sensitivity` take a `selection`: a cut over the
per-event tree EdepAna writes (`EDepAna/tree`), applied by `tools/selection.py`
and read by `read_edep_tree` in `tools/analyses/edep.py`, which also lists the
variables (`EDEP_VARIABLES`, repeated in each parameter's description):

```python
parameters={"selection": "event_calo_edep_vis > 10 && primary_start_z > 5400"}
```

Comparisons, arithmetic, `and`/`or`/`not` (or `&&`/`||`/`!`) and
`abs`/`sqrt`/`hypot`/`min`/`max`/`log`/`exp` are allowed. The expression is
parsed with `ast` and walked against a whitelist, never `eval`ed. Per-primary
variables are the first primary's, as EdepAna's own histograms use; derived
ones (`primary_start_r` in the detector frame, `primary_trk_front_energy_diff`,
`has_trk_front`, ...) are computed in Python. A missing value (no primary, or
no tracker-front step) is NaN, so any cut on it fails. `""` selects every event.

Six more variables, the per-event step counts `event_{calo,trk}_nsteps`,
`..._nsteps_ecut` and `..._nsteps_ecut_tcut` (see `edep` below), exist only in
a tree written by an EdepAna with the step counts. They are read only where the
file has them; a selection naming one against a tree without them is refused
with a plain error (for `edep` on an older Offline, before the job runs).

Likewise six helix variables exist only in a tree from an Offline with PR
#2092 (not yet in a Musing): `primary_trk_front_r_center`, `_radius`, `_cos` and
`_time` (read only if all four branches are in every file; EdepAna's -1 and
"no front step" values are NaN), and the derived `primary_trk_front_rmax`
(= r_center + radius) and `primary_trk_front_d0` (= r_center - radius, signed;
Mu2e's d0 = rmax - 2R). `approx_ce_sensitivity`'s `cut_mode="box"` needs them.

The defaults reproduce the fixed cuts the module's histograms and summary had:
`event_calo_edep_vis > 50` for `edep` (so `n_events_selected` equals
`n_events_calo_edep_above_50mev`) and `event_calo_edep_vis > 10` (the
`hist_2` set) for `approx_ce_sensitivity`. On the Run-1B CE sample the
histograms rebuilt from the tree match `hist_0`..`hist_3` bin for bin, and the
sensitivity is unchanged.

### Inputs

An analysis whose `input_kind` is `"parameters"` (`total_edep_per_pot`)
reads no file: pass only `parameters`, and any `data_file`, `data_files`,
`dataset` or `max_events` is refused.

Otherwise pass **exactly one** of the following — or neither, for an analysis that
`list_analyses` shows with `default_inputs` (`trigger_rate` and
`trigger_timing`, which then run over the files in the configured code's
`mu2e-trig-config/ci/data_files.txt`, found by following its `backing`
links):

- `data_file` — a single input file → `mu2e -s <file>`
- `data_files` — a list of input files → written one per line to
  `filelist.txt` in `output_dir` → `mu2e -S <filelist.txt>`
- `dataset` — a catalogued dataset, whose files run as with `data_files`:
  a SAM definition name, or a metacat DID `<namespace>:<name>`. A bare name
  that is not a SAM definition is looked up in metacat under its owner's
  namespace (`nts.mmackenz.X...` → `mmackenz:`). `max_files=N` takes the
  first N files by name; a dataset over 2000 files needs it.

Every `mu2e` job the server launches runs on one thread: the command line has
`--nthreads 1 --nschedules 1` and the job environment sets
`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to 1. mu2e
(through KinKal's OpenBLAS) would otherwise start one thread per core of the
shared interactive node.

A file is given either as an absolute path or as the name of a file
registered in SAM or metacat, bare or as a DID (`mu2e:<name>`). Names and
datasets are resolved by `tools/catalog.py` to `/pnfs` paths before
anything else happens:

- Where a file is comes from SAM's location records, then from Mu2e's
  standard dCache layout (mdh's: `<prefix>/<family>/<tier>/<owner>/<desc>/
  <config>/<format>/<h0h1>/<h2h3>/<name>`, `h` the sha256 of the name), so a
  file catalogued only in metacat is found too. The first copy that exists
  wins, preferring persistent disk, then scratch, then tape.
- A tape file that is not staged (dCache locality `NEARLINE`) would leave
  the job waiting on tape, so the run is refused with the command that
  stages it: `samweb prestage-dataset --defname=<def>` for a SAM
  definition, `mdh prestage-files <names>` otherwise.
- SAM and metacat are read over plain HTTPS, without a token or a client.
  A 500-file definition resolves in about 20 s, most of it the locality
  checks.
- The servers' certificates are checked against Python's default CA store.
  Where that store is empty, the catalogs trust the first CA bundle that
  exists: the Python environment's own (`<prefix>/ssl/cacert.pem`),
  certifi's, then the system's. This matters for the CVMFS `ana` 2.7.0
  Python started directly rather than through `pyenv` (which exports
  `SSL_CERT_FILE`): it was relocated from the directory it was built in, so
  its OpenSSL looks for CAs where none exist, and without the fallback every
  lookup fails with `CERTIFICATE_VERIFY_FAILED`. An `SSL_CERT_FILE` or
  `SSL_CERT_DIR` you set is used as it is.

```python
run_analysis(analysis="count",
             dataset="mmackenz:dts.mmackenz.CeEndpoint.MDC2025ax.art",
             max_files=2, max_events=10, output_dir=".../count")
```

With `data_files` the whole set runs as **one** job, so the metrics cover all
the inputs together, not one file each — call the tool once per file for
per-file numbers. Raise `timeout_s` (max 7200) when passing many files.
`max_events` applies only to `art_files` analyses. A `root_file` analysis
takes `data_files` only if `list_analyses` reports `takes_data_files: true`
for it (so far just `stop_materials`, which combines the files' histograms);
the others take a single `data_file`.

`max_events` (mu2e `--nevts`) caps events for a quick check before a full run.
Beware: generated-event counts come from the input's subrun bookkeeping and
cover the whole file regardless, so **any "per gen event" metric is
meaningless when `max_events` is set** — use it to confirm a job runs, not for
physics numbers. `edep` records the `max_events` it ran with next to each file
it writes (`<file>.edep.json`, not listed in `files`), and
`approx_ce_sensitivity` refuses such a file when given `stops_per_pot`.

An analysis that `list_analyses` shows with `takes_reference: true` (so far
`variable_comparison_ntuple`) compares its input with a second, baseline
sample, which it then requires: pass exactly one of `reference_file`,
`reference_files` or `reference_dataset`, given and resolved like
`data_file`, `data_files` and `dataset` (`max_files` cuts either dataset).
Any other analysis refuses them. The result's metadata lists them as
`reference_files`.

### Results

Every result carries `analysis`, `input_kind`, `data_files` (the resolved
paths), `n_input_files`, `log_path`, the resolved `parameters`, and — for the
`-S` case — `file_list_path`. Catalogued inputs add `inputs_from`: the
`dataset`, which `catalog` listed it (`sam` or `metacat`) and its
`n_files_in_dataset`, and how many files came from each dCache
`locations`. `output_dir` can be reused: a rerun overwrites the previous
run's ROOT output, log, file list and figures, and `files` reports what this
run wrote whether or not the name was there before. On success the analysis' metrics are merged into `metadata`
under the names `list_analyses` advertises. `files` lists what the run wrote:
the job's ROOT output for `edep`, the figures for `approx_ce_sensitivity`. On
failure `status="error"`, and for mu2e jobs `metadata.stdout_tail` holds the
last 20 log lines, so an agent can diagnose without re-running.

`edep` reports:

| metric | unit | from the module's print |
|---|---|---|
| `n_events` | | `Saw <N> events` (weighted, so a float) |
| `n_gen_events` | | `(<N> gen events)` |
| `event_rate` | events / gen event | `output rate = <N>` |
| `avg_calo_edep_per_event_mev` | MeV | `Average calo energy deposition per event` |
| `avg_calo_edep_per_gen_event_mev` | MeV | `... per gen event` |
| `n_events_calo_edep_above_50mev` | | `Events with calo Edep > 50 MeV` |
| `avg_trk_edep_per_event_mev` | MeV | `Average tracker energy deposition per event` |
| `avg_trk_edep_per_gen_event_mev` | MeV | `... per gen event` |
| `n_events_selected` | | weighted count of tree events passing `selection` |
| `selected_per_gen_event` | events / gen event | `n_events_selected / n_gen_events` |
| `{calo,trk}_nsteps[_ecut[_tcut]]_{total,per_event,per_gen_event}` (18) | steps, steps / event, steps / gen event | the `Calo` / `Tracker` `step counts` blocks, see below |

**Step counts** (Offline PR [#2067](https://github.com/Mu2e/Offline/pull/2067),
merged 2026-10-27; not yet in a Musing release). EdepAna counts detector steps
as an approximate hit count: `calo` is `CaloShowerStep`s (energy cut on
`energyDepBirks`), `trk` is `StrawGasStep`s (energy cut on `ionizingEdep`).
Three counts per detector: `nsteps` (all), `nsteps_ecut` (energy above the
threshold; strict) and `nsteps_ecut_tcut` (also with the step time inside the
inclusive window). Each is reported as the weighted `total`, `per_event` and
`per_gen_event`; the last two are -1 when the module had no events or no
generated events. Caveats: step times are raw Geant4 times, with no time
offsets and no microbunch folding; a `CaloShowerStep` is per particle per
crystal, so it is not a crystal-hit count; a `StrawGasStep` is roughly one
particle crossing one straw. The six parameters (defaults from the PR's example
fcl, all required by the module) are `trk_step_energy_threshold_mev` (0.0005),
`trk_step_time_min_ns` (500), `trk_step_time_max_ns` (1e9),
`calo_step_energy_threshold_mev` (0.5), `calo_step_time_min_ns` (500) and
`calo_step_time_max_ns` (1e9). What the module printed (thresholds and
windows) is in `metadata.step_count_windows`. The tree gets the same counts per
event, as the optional selection variables above.

The step counts depend on the Offline, which the server asks once per
environment (`mu2e --print-description EdepAna`, cached): with the PR the job
runs a per-run `edep_job.fcl` in the output directory (the shipped
`fcl/edep.fcl` plus the six parameter lines, since FHiCL cannot `#include` an
absolute path and an older EdepAna rejects the keys); without it the shipped fcl
runs unchanged, the step metrics are absent from the result (listed in
`list_analyses`, but not reported; `metadata.step_counts` says so), and
setting any step parameter away from its default is an error naming
Offline PR #2067. Existing metric names are the same either way.

`edep`'s `geometry_file` (default empty) runs EdepAna with your own geometry
file instead of `geom_common.txt`, and `fcl_overrides` (default empty) appends
any FHiCL to `fcl/edep.fcl`; the module's own parameters and `geometry_file`
come after the overrides and always win, and either one makes the job run a
per-run `edep_job.fcl`. The main use is the field: EdepAna turns the
tracker-front step into the helix (`primary_trk_front_r_center`, `_radius`)
with the field the job's GeometryService loads, so a sample simulated at a
scaled field must be analysed with the same field, or its helices come out at
the nominal one (and `approx_ce_sensitivity`'s box cuts with them). Pass the
geometry file the simulation used, by absolute path, e.g.

```
#include "Offline/Mu2eG4/geom/geom_common.txt"
double bfield.mapScale.DSMap       = 1.1;   // Offline PR #2079, v13_43_00+
double bfield.mapScale.DSExtension = 1.1;
```

Mu2e finds config files only through MU2E_SEARCH_PATH (an absolute
`GeometryService.inputFile` fails with "Can't find file", and the path holds
only the code and DataFiles), so the job appends the file's directory to
MU2E_SEARCH_PATH and names the file by its basename; files it `#include`s
beside it are found the same way. Appended, the code's own files win any name
clash. `fcl_overrides` can still point `services.GeometryService.bFieldFile` at
a file inside the code. An Offline without PR #2079 silently ignores the
`mapScale` keys: check the job log for `BFieldManagerMaker: map DSMap scaled
by`. Neither changes the steps in the file: they are not resimulated.

`count` runs `print_counts.fcl` and reports what any art file with subrun
bookkeeping can say about itself:

| metric | unit | from the job's print |
|---|---|---|
| `n_events` | | `<N> Event records found` — events kept in the file |
| `n_gen_events` | | `GenEventCount total: <N> events in <M> SubRuns` |
| `prescale` | | `with prescale fraction <P>`, for the `prescale_filter`, or 1 |
| `saved_per_gen_event` | events / generated event | `n_events / (n_gen_events * prescale)` |

Its one parameter, `prescale_filter`, is **optional and has no assumed name**:
most files were never prescaled, and a job that did prescale one chooses its
own module labels. Left unset (the default, `""`) the prescale is 1 and the
answer is the file's own events per generated event; name a filter and that
filter's prescale is divided out, giving the rate before the prescale threw
events away. A filter that is named but not in the job's output is an error
rather than a silent fallback to 1 — that fallback would report a prescaled
file's rate short by exactly the prescale, with nothing in the output to show
for it. Either way `metadata.prescale_filters` lists every block the job
printed, so an unset run is also how you discover what there was to name.

`muon_stop_rate` is `count` with the target-stop filter, the mu-/mu+ split
and one more factor. It shares `count.py`'s parsing, input check and job run —
`count.py` is the only place that knows how to read `print_counts.fcl`'s lines
— and adds what is about muon stops rather than about counting. Its job is
`fcl/stop_counts.fcl`: `print_counts.fcl` plus the two `ParticleCodeFilter`s of
Production's `MuonStopSelector.fcl`, run as trigger paths (`selectMuminus`: a
mu- captured at rest; `selectMuplus`: a mu+), whose passed counts it reads
from art's TrigReport. A stop file holds both charges (about 1% mu+ in
MDC2025), and only the mu- stops feed a conversion, DIO or RMC
normalization — Production splits them into `MuminusStopsCat` and
`MuplusStopsCat` before any primary is made — so use the `muminus_*` rates
for those. The selectors read the stream's SimParticles, named after its
prescale filter (`TargetStopPrescaleFilter` -> `TargetStopFilter`), through a
per-run `stop_counts_job.fcl`. It reports:

| metric | unit | from the job's print |
|---|---|---|
| `n_events` | | `<N> Event records found` — stopped muons kept in the file |
| `n_gen_events` | | `GenEventCount total: <N> events in <M> SubRuns` |
| `prescale` | | `with prescale fraction <P>`, for the `prescale_filter` |
| `stops_per_gen_event` | stops / generated event | `n_events / (n_gen_events * prescale)` |
| `stops_per_pot` | stops / POT | the above times the required `upstream_eff` parameter |
| `n_muminus`, `n_muplus` | | the events path `selectMuminus` / `selectMuplus` passed (TrigReport) |
| `muminus_stops_per_gen_event`, `muplus_stops_per_gen_event` | stops / generated event | `n_muminus / (n_gen_events * prescale)`, and for mu+ |
| `muminus_stops_per_pot`, `muplus_stops_per_pot` | stops / POT | the above times `upstream_eff` |

`stops_per_gen_event` and `stops_per_pot` count every stop, mu+ included, as
before the split was added.

It takes two parameters:

- `upstream_eff` (required) — the efficiency of everything upstream, i.e.
  generated events of this file's stage per POT, POT -> MuBeam for a Run-1B
  TargetStops file. No default: the rate per POT is only as meaningful as the
  number you supply.
- `prescale_filter` (optional, default `TargetStopPrescaleFilter`) — the
  module label of the filter whose stream the file belongs to. Pass
  `PolyStopPrescaleFilter` to read a poly-stop file's own rate, or another
  label for a job that named its filters differently. Unlike `count`'s
  same-named knob it will not take `""`: a target-stop file is always
  prescaled, so "no filter" is not an answer here — use `count` for a file
  that was not.

`metadata` carries every `PrescaleFilterFraction` block the job printed
(`prescale_filters`), not just the one used, so the other streams' fractions
are there to read off, alongside the `prescale_filter` that was applied.

The production job writes *all* of its filters' products into *every* output
stream, so a poly-stop file parses fine against the target filter and would
silently be divided by the wrong prescale. The input's Mu2e file name is
therefore checked before the job is started, against the stream named by
`prescale_filter` (`TargetStopPrescaleFilter` -> the description must contain
"targetstop"), and anything else comes back as an error naming what was
passed. A file whose name is not in Mu2e's
`<tier>.<owner>.<description>.<config>.<sequencer>.<format>` form is left
alone and run.

`approx_ce_sensitivity` reports `sensitivity` (S/sqrt(B)),
`signal_box_low_mev` / `signal_box_high_mev`, `signal_rate`,
`dio_background`, `cosmic_background`, `total_background`, the signal peak's
`signal_mpv_mev` / `signal_fwhm_mev`, and the two assumptions those rates are
built on — `npot` and `cosmic_rate_per_s_per_mev` — so a number never travels
without its normalization. The summary line carries them too. Its `metadata`
also records the rest of the assumptions (`sig_eff`, `signal_br`, the
`cosmic_rate_per_mev` the cosmic rate works out to over the live time, and
`onspill_seconds`; with `stops_per_pot`, also `stops_per_pot`,
`ce_acceptance`, `n_gen_events` and `edep_run_recorded`), and it writes the macro's figures — `sig_vs_bkg.png`,
`dio.png`, `response.png`, `res.png`, `ce_z.png`, `ce_r.png` — into
`<output_dir>/figures`.

`stop_materials` reads the TH1 `<stop_module>/stopmat` that a stop finder
books in its job's TFileService output — one alphanumeric bin per stopping
material, labelled with the material name, filled once per stopped muon. It
takes two parameters:

- `n_gen_events` (required) — the generated events the input is equivalent
  to, in total over all files when several are passed. The ntuple has no generated-event bookkeeping, so every rate is the
  stop count divided by this number.
- `stop_module` (optional, default `TargetMuonFinder`) — which finder's
  histogram to read, e.g. `PolyMuonFinder` or `IPAMuonFinder`. If you name
  one that has no `stopmat`, the error lists the modules that do.

It reports the totals as metrics:

| metric | unit | |
|---|---|---|
| `n_stops` | | stops summed over the labelled bins |
| `n_gen_events` | | the parameter, repeated so the rate carries its normalization |
| `stops_per_gen_event` | stops / generated event | `n_stops / n_gen_events` |
| `stops_per_gen_event_err` | stops / generated event | from the histogram's bin errors |
| `n_materials` | | materials with at least one stop |

Several files (`data_files`) are combined into one table, as `hadd` would.
Bins are matched by material *name*: each file's axis is labelled in the
order its own job met the materials, so the same bin number can be a
different material in two files. A material that one file never saw counts
as zero there. `metadata.per_file` gives each file's own stop count,
histogram entries and anything outside its labelled bins, and an error in any
one file names that file.

The breakdown is in `metadata.materials`, most stops first: one row per
material with `material`, `stops`, `stops_err`, `stops_per_gen_event`,
`stops_per_gen_event_err` and `fraction`. The same table is written to
`<output_dir>/stop_materials.log`. ROOT extends an alphanumeric axis by
doubling it, so unlabelled empty bins are normal and are dropped. Content in
an unlabelled bin or in the under/overflow is kept out of the total and
reported as `unnamed_stops`, with the details per file in `per_file`
(`unlabelled_bins`, `underflow`, `overflow`).

## The trigger analyses

`trigger_efficiency`, `trigger_rate` and `trigger_timing` run the online
trigger menu's paths over art files, as one job each, built in
`tools/analyses/trigger.py`. All three take `trigger_paths`, the paths and
their prescales:

```python
parameters={"trigger_paths": "apr_TrkDe_80m70p:1, cpr_TrkDe_80m70p:10, calo_photon"}
```

A path without `:N` has prescale 1. The job is `fcl/trigger.fcl`, which
builds on `mu2e-trig-config/test/timingTest.fcl` (the physics menu with a
Prefetch module, so reading the data is not charged to the first
reconstruction module). Each run writes `trigger_job.fcl` into `output_dir`:
that text with `physics.trigger_paths` and each path's prescale filter set.
FHiCL can only `#include` through `FHICL_FILE_PATH`, not an absolute path,
so the base is copied in rather than included.

- **Testing a trigger change.** All three also take `fcl_overrides` (FHiCL
  appended after the base, which may `#include` a tuning fcl found on
  `FHICL_FILE_PATH`), `base_fcl` (an fcl to use instead of the timing test)
  and `leading_paths` (paths put first in `physics.trigger_paths`, unprescaled
  and not reported). Overrides go before the paths and prescales, which
  always win. For example the reduced-tracker tuned trigger, re-digitizing
  an existing digi file:

  ```python
  parameters={"trigger_paths": "apr_TrkDe_80m70p, cpr_TrkDe_80m70p",
              "base_fcl": "trigger/reduced_tracker/redigi_trigger_tuned.fcl",
              "leading_paths": "TriggerablePath"}
  ```

  or a single cut on the default menu:
  `"fcl_overrides": "physics.producers.TrigCalHelixFinderDe.HelixFinderAlg.minNHit : 7"`.
  The files named must be in the configured code. A custom base has no
  Prefetch module, so `trigger_timing` then charges reading the data to the
  first module. The `trigger_job.fcl` written to `output_dir` is the exact
  job, and `metadata` echoes `base_fcl` and `fcl_overrides`.
- **Prescales are applied in the job**, by each path's `PrescaleEvent` filter
  (`event % prescale == 0`), as online. The overall count therefore carries
  the real overlap between prescaled paths, and a prescaled-away path costs
  no time. The filter's label follows the menu generator's convention
  (`apr_TrkDe_80m70p` → `AprTrkDe80m70pPS`); a test checks it against every
  path in the published menu except the `tpr_`/`mpr_` ones, which are not
  meant for the real trigger.
- **Counts** come from art's TrigReport: events, events passing any path,
  and each path's passes. Fractions carry the width of a uniform-prior
  posterior as their uncertainty, so a path that never fired on a short
  sample is not reported as exactly zero ± 0.
- **`trigger_efficiency`** counts a signal event as triggered only when a
  requested path fired *on the simulated primary particle*, not when anything
  in the event fired it. The job also runs ArtAnalysis's `TriggerMCMatch`
  analyzer (one tree entry per event, `trigMCMatch/events` in
  `triggerMCMatch.root`; the added fcl lines are in `trigger_job.fcl`). For
  each path that fired, it takes the objects of the last module's
  `TriggerInfo` (tracks, else helixes, cosmics, calo clusters) and the best
  one, and the server applies the decision: a **track** object (KalSeed,
  HelixSeed, CosmicTrackSeed) is signal if at least `min_hit_fraction`
  (0.5) of its straw hits come from the primary SimParticle; a **calo
  cluster** if at least `min_calo_energy_fraction` (0.5) of its energy is
  the primary's CaloShowerSim deposit. The primary's descendants (delta
  rays, showers, decays) count as the primary by default
  (`include_descendants=1`): in MDC2025 cosmic samples the primary particle
  never has straw hits, every hit is on a descendant, so the primary alone
  would match nothing. `include_descendants=0` counts the primary itself only. A path that fired on a TimeCluster, a
  CaloTrigSeed or no TriggerInfo cannot be matched: it never counts, and is
  reported per path as `unmatchable`.
  - *Denominator.* All events in the input by default. `denominator_paths`
    (`'Process:Path'` entries separated by `|`, OR'ed, e.g.
    `'Digitize:TriggerableLHPath'`) keeps only events an earlier process's
    paths accepted, and `min_primary_straw_hits` also requires that many
    straw hits from the primary. Fold in anything else the sample was
    already filtered by yourself.
  - *Metrics.* `n_events` is the denominator, `n_triggered` the
    signal-matched events (OR over the paths), `efficiency` and
    `efficiency_err` their fraction. `n_triggered_any`, `efficiency_any` and
    `efficiency_any_err` are the old any-firing count over the same events,
    and `n_input_events` every processed event. `metadata.paths` has per path
    `prescale`, `passed`, `passed_signal`, the two efficiencies, the counts of
    evaluated object types and `unmatchable`, and `best_pdg_counts` (a
    histogram of the PDG code owning most hits of the best object, for the
    signal-matched and for all passing events; absent if the tree has no
    `best_pdg_<path>` branch).
  - *Tags.* `primary_particle_tag`, `straw_digi_mc_tag` and
    `calo_shower_sim_tag` default to `compressDigiMCs` (MDC2025 dig files). A
    re-digitizing `base_fcl` makes its own StrawDigiMCs, so set
    `straw_digi_mc_tag` to `makeSD` then; the module's endJob line
    (`index_mismatches`) is parsed into `metadata.match_summary` and a
    warning is added if over 1% of the hits point at the wrong straw.
    `calo_shower_sim_tag=""` leaves the calo truth out.
  - *Checks.* Each path's flags in the tree must sum to its TrigReport pass
    count (and there must be one entry per event), else the run is an error.
  - *Environment.* `TriggerMCMatch` is in no Musing yet: use a work area built
    on the ArtAnalysis branch that adds it. The server probes for it
    (`mu2e --print-description`) and otherwise returns an error naming the
    fix. `require_signal_match=false` runs the old event-level count from
    art's TrigReport instead (no tree; `efficiency == efficiency_any`), and
    works in any environment.
  - `trigger_rate` and `trigger_timing` take none of this and run no analyzer.
- **`trigger_rate`** turns the accept fraction into Hz with the online event
  rate: the on-spill microbunch rate (`microbunch_rate_hz`, one per 1695 ns)
  times the spill duty factor. The duty factor follows `batch_mode` —
  `1BB` (default) 0.322, `2BB` 0.246 — unless `duty_factor` is given. `rate_hz`
  is averaged over the accelerator cycle, what the online system sees;
  `onspill_rate_hz` is the rate during the spill. The event rate, duty factor
  and microbunch rate are returned with every result.
- **`trigger_timing`** reads the per-event times from the TimeTracker
  database the job writes (`triggerTiming.db`, returned in `files`). An
  event's time is the **sum of its modules' times without fetching the
  data**: the Prefetch module (`PrefetchDAQData`) and the input source, which
  TimeTracker times apart, are left out, as `mu2eTimingPlotsMaker` totals an
  event. TimeTracker's own whole-event time includes the fetch, about 1 ms of
  ~6 ms per event on the CI pileup sample, so it is reported only for
  comparison (`metadata.fetch_time_mean_ms`, `metadata.full_event_time_mean_ms`).
  The first `skip_events` (default 1) are left out too: the first event
  carries the database and geometry initialization the running trigger
  does not pay, ~1 s against a few ms per event, and would double the mean
  of a few hundred events.
  `ignore_modules` (labels or module types, comma or space separated) leaves
  out work the real trigger would not do, such as `makeSD` re-making digis
  from MC truth in a `base_fcl` re-digitization job: they are timed apart
  like the fetch, listed in `metadata.modules` with `counted: false`, and
  their mean time is `metadata.ignored_time_mean_ms`. Names that never ran
  are in `metadata.ignored_modules_not_seen`, to catch typos.
  `metadata.modules` lists every module in the order it ran, with **N(seen)**
  (`n_seen`, the timed events it ran on after the filters and prescale
  upstream of it in its path, and `seen_fraction`), its time per run (mean,
  median, rms, max) and per timed event (`ms_per_event`). The data fetch is
  listed with `counted: false`. A module shared by several paths runs once
  per event, charged to whichever path reached it first, so its runs can be
  split over rows (e.g. `CaloHitMakerFast` under `calo_photon` on the events
  that path's prescale let through, under `apr_` on the rest);
  `n_seen_all_paths` and `ms_per_event_all_paths` add those up. `metadata.path_time_ms` is
  what each path adds: TimeTracker charges a module shared by several paths
  to the first that ran it. The times are wall-clock on whatever node runs
  the job, so they compare configurations run on the same node, not
  absolute online budgets.

Per-path results are in `metadata.paths`: prescale, passes, and the
efficiency or rate with its uncertainty. An unknown path name fails the job
with art's `Unknown path ... has been specified in 'trigger_paths'`, carried
in `metadata.stdout_tail`.

## trigger_efficiency_ntuple

The trigger efficiency without running anything: an EventNtuple records each
path's decision per event in a `trig_<path>` branch. Of the events with at
least one track passing `selection`, it reports the fraction any of
`trigger_paths` accepted, and each path's own (`metadata.paths`):

```python
run_analysis(analysis="trigger_efficiency_ntuple",
             data_file=".../nts.mu2e.CeMLeadingLogMix1BB.MDC2025au_best_v1_1-001.001430_00000000.root",
             output_dir=".../ntuple_eff",
             parameters={"trigger_paths": "apr_TrkDe_80m70p, cpr_TrkDe_80m70p",
                         "selection": "status == 1 and pdg == 11 and downstream "
                                      "and 100 < p_front < 110"})
```

`trigger_paths` are names separated by commas, with or without the `trig_`
prefix; a name with no branch is reported along with the ones the file has.
`selection` is a per-track cut in the `tools/selection.py` syntax over the
variables in `TRACK_VARIABLES` (repeated in the parameter's description):
the `trk` fields by name (`status`, `pdg`, `nactive`, `chisq`, `ndof`, ...),
`trkqual`, `pid`, momentum, angle and time at the tracker front and middle,
the helix fit parameters at TT_Mid (`d0`, `maxr`, `tandip`, `t0err`, ...),
and the matched calorimeter cluster. Two details:

- `*_front` quantities are at the **downstream-going** TT_Front crossing: a
  track can cross TT_Front twice, and the first crossing is usually the
  upstream leg. `downstream` means pz > 0 at TT_Mid.
- The fit parameters (`trksegpars_lh`) share the segments' indexing, so
  they are taken at the track's TT_Mid segment.

The default selection is a converged (`status == 1`) downstream electron fit
with p > 80 MeV/c at the tracker front, at least 15 active hits and
chi^2/dof < 5. On the CeMLeadingLogMix1BB example file it selects 7178 of
8212 events, of which 96.8% pass apr or cpr `TrkDe_80m70p`. The
track variables were checked against a per-track loop over the raw branches
(the same selected events, and identical TT_Mid fit parameters). Only the
leaves the variables need are read, about 2 s per file; `data_files`
combines several files into one result, with per-file counts in
`metadata.per_file`.

In a simulated file the selection can also use the track's **MC truth**
(`MC_VARIABLES`): its sim particle from `trkmcsim` (`mc_pdg`,
`mc_start_code`, `mc_p_start`, ...), its true crossings from `trksegsmc`
(`mc_p_front`, `mc_cos_front`, `mc_t_front`, `mc_p_mid`, ...; the MC
TT_Front crossing is the *earliest* with pz > 0, as the true steps are not
stored in time order), and the event's true beam intensity `mc_npot`
(`evtinfomc.nprotons`, protons on target in the microbunch; read by its full
path, since `evtinfo.nprotons` is a different, unfilled leaf). A file without
those branches is read without them, and naming an `mc_*` variable on it is
an error saying the file has no MC truth.

An **empty `selection`** selects every event, with or without a track, so a
calo-only path is counted over all events too. (Before this, it selected
every event *with a track*: on a pileup ntuple that was about 3% of the
events.) For a rate on pileup, use `trigger_rate_ntuple`.

## trigger_rate_ntuple

`trigger_rate` without a job: a pileup EventNtuple (e.g.
`nts.mu2e.NoPrimaryMix1BB.<version>.root`) holds every microbunch's
`trig_<path>` decisions, so the accept fraction becomes a rate with the
same online event rate (`batch_mode`, `duty_factor`, `microbunch_rate_hz`,
the same metrics as `trigger_rate`). Each comma-separated entry of
`trigger_paths` is one path or an OR of paths joined by `|`, reported on its
own in `metadata.paths` (passes, fraction, `rate_hz`, `onspill_rate_hz`);
the overall rate counts an event once if any entry fired:

```python
run_analysis(analysis="trigger_rate_ntuple",
             dataset="nts.mu2e.NoPrimaryMix1BB.MDC2025be_best_v2_0.root",
             max_files=100, output_dir=".../trigger_rate_ntuple",
             parameters={"trigger_paths":
                 "apr_TrkDe_80m70p | cpr_TrkDe_80m70p, "
                 "apr_TrkDe_75m70p | cpr_TrkDe_75m70p, calo_NNCE"})
```

Only the `trig_` branches are read: 100 files (200k events) take about 30 s.
On those, the example gives 143, 167 and 6 events: 136 ± 11, 159 ± 12 and
5.7 ± 2.5 Hz in 1BB. Two things it cannot check:

- **Prescales.** The decisions are those the ntuple's production made, with
  its prescales. None are applied here, and `path:N` is refused.
- **Every microbunch.** The fraction is over ntuple entries, so the ntuple
  must hold every event (no upstream filter). The subrun `procEventCount`
  counts only what the ntuple job saw, so it cannot reveal one.

## trigger_efficiency_ntuple_binned

`trigger_efficiency_ntuple` as a curve: the selected events are also binned
in `variable`, any track variable or an expression of them in the selection
syntax, and the efficiency (any path, and each path) is reported per bin:

```python
run_analysis(analysis="trigger_efficiency_ntuple_binned",
             data_file=".../nts.mu2e.CeMLeadingLogMix1BB.MDC2025au_best_v1_1-001.001430_00000000.root",
             output_dir=".../eff_vs_npot",
             parameters={"trigger_paths": "apr_TrkDe_80m70p, cpr_TrkDe_80m70p",
                         "variable": "mc_npot / 1e6", "low": 0, "high": 80,
                         "n_bins": 8})
```

- `variable` (default `p_front`): e.g. `mc_p_front`, `p_front - mc_p_front`,
  `cos_front`, or the beam intensity `mc_npot / 1e6`. An event with several
  passing tracks is entered once, at its **first** passing track's value.
- Binning: `n_bins` uniform bins over `[low, high)` (default 15 over 80-110,
  2 MeV/c), or explicit `bin_edges` (`"80, 95, 100, 103, 105, 110"`).
- `trigger_paths` and `selection` are as in `trigger_efficiency_ntuple`, with
  the same default. For a curve in a true quantity, loosen the cut on the
  reconstructed one so it does not sculpt the curve. Events without any
  track are never in the denominator, so a curve in `mc_p_front` is the
  efficiency given a selected reconstructed track, not the full
  reconstruction-plus-trigger efficiency.

The overall metrics (`n_selected`, `n_triggered`, `efficiency`, ...) are the
same as `trigger_efficiency_ntuple`'s at the same selection. Added to them:
`n_bins`, `n_in_range`, `n_triggered_in_range`, `efficiency_in_range(_err)`,
and the selected events outside the binning (`n_underflow`, `n_overflow`)
or with no value (`n_undefined`, e.g. NaN `mc_p_front` for a track with no
true downstream TT_Front crossing). `metadata.bins` has one row per bin:
`low`, `high`, `n_selected`, `n_triggered`, `efficiency`, `efficiency_err`
and `paths` (each path's `passed` and efficiency). Each run writes into
`output_dir`, overwriting a previous run's:

- `trigger_efficiency_binned.png`: the curve, any path and (for several
  paths) each one, with the selection as title;
- `trigger_efficiency_binned.csv`: the `metadata.bins` table;
- `trigger_efficiency_binned.root`: TH1Ds `selected`, `triggered` and
  `triggered_<path>` (sumw2 = counts), for a `TEfficiency` in ROOT.

On the CeMLeadingLogMix1BB example file at the default selection, apr or cpr
`TrkDe_80m70p` is 97-98% efficient up to 40M protons per microbunch and drops
to about 88% at 50-70M (few events); in `p_front` it rises from about 62% at
80-82 MeV/c to 97% above 98 MeV/c.

## offline_efficiency_ntuple

Offline reconstruction efficiency of the signal track, and the trigger
efficiency given it, from a simulated signal EventNtuple (the definitions of
TrkCondTuning's `offline` metric). One "CE track" is chosen per event: among
the tracks of `track_branch` (default `trk`) with `trk.pdg == pdg`, a
downstream-going TT_Front crossing (pz > 0) and a main MC particle that is the
primary (`trkmcsim[0].prirel` SAME), the one with the most active hits. Levels,
each as a fraction of *all* events in the file(s), with a binomial `*_eff_err`
and a count `n_*`:

| level | requirement |
|---|---|
| `found` | such a track exists |
| `reco` | found, p(TT_Front) > `pmin` (75 MeV/c) and nactive >= `nactive_reco` (15) |
| `loose` | found, p(TT_Front) > `pmin` and nactive >= `nactive_loose` (10) |
| `quality` | `reco` and the TrkQual-input box cuts: nactive/nhits > `min_active_frac` (0.8), fitcon > `min_fitcon` (1e-3), t0err < `max_t0err` (0.9 ns), momerr < `max_momerr` (0.5 MeV/c) |

With `trigger_paths` (one path, or an OR of paths joined by `|` or `,`;
the `trig_` prefix is optional, no prescales), the recorded decisions give
`trig_all_eff` (events the trigger accepted, whether or not there is a
track), `joint_eff` (reco AND trigger, over all events) and
`trig_given_reco_eff` (of the reco events, the share accepted); the joint
count at every level is in `metadata.joint`. Without `trigger_paths` those
metrics read -1.

```python
run_analysis(analysis="offline_efficiency_ntuple",
             dataset="nts.mu2e.CeMLeadingLogMix1BB.MDC2025au_best_v1_1-001.root",
             max_files=5, output_dir=".../offline_eff",
             parameters={"trigger_paths": "apr_TrkDe_80m70p | cpr_TrkDe_80m70p"})
```

Nothing is rerun. The errors use the same binomial posterior width as the
trigger analyses (not TrkCondTuning's `sqrt(max(e(1-e), 1/n)/n)`). A file
without `trkmcsim` (data) is refused, saying what the track branch lacks.

## paired_comparison_ntuple

Two EventNtuple sets made from the same events, e.g. before and after a
retuning: `data_file(s)` is the new sample, `reference_file(s)` the baseline.
Events are matched by (run, subrun, event); only those in both count
(`n_common`; the rest are `n_only_new`/`n_only_ref`), and a repeated id in
either sample is refused. For `trigger_paths` (a path or an OR joined by `|` or
`,`) an event passes if any path accepted it:

| metric | meaning |
|---|---|
| `gains`, `losses` | pass in new only, pass in the reference only |
| `mcnemar_z` | (gains - losses) / sqrt(gains + losses), 0 if none changed |
| `delta_eff`, `delta_eff_err` | (gains - losses) / n_common and its paired error sqrt(gains + losses) / n_common |
| `pass_ref`, `pass_new` | passing events among the common ones |
| `delta_rate_hz`, `delta_rate_hz_err`, `rate_ref_hz`, `rate_new_hz` | `role="background"` only (else NaN): `delta_eff` times the event rate `microbunch_rate_hz` x duty factor (`batch_mode`/`duty_factor`), as `trigger_rate_ntuple`; the same paired error |
| `offline_*`, `joint_*` | with `offline_level` (found/reco/loose/quality, selected by `offline_efficiency_ntuple`'s parameters): the same statistics for having that level, and for level AND trigger |

```python
run_analysis(analysis="paired_comparison_ntuple",
             data_file=".../new/nts.mu2e.CeMLeadingLogMix1BB.<tag>.root",
             reference_file=".../ref/nts.mu2e.CeMLeadingLogMix1BB.<tag>.root",
             output_dir=".../paired",
             parameters={"trigger_paths": "apr_TrkDe_80m70p | cpr_TrkDe_80m70p",
                         "offline_level": "reco"})
```

The paired error is the one that matters here: the unchanged events cancel,
so a handful of changed events is resolved far below the binomial error of
either sample. It takes no cost model: a trade-off such as
`delta_eff - delta_rate_hz / cost` combines a signal run and a background run,
so is left to the caller. `offline_level` needs simulated files with MC truth
in both samples.

## selection_efficiency_ntuple

A plain selection efficiency from EventNtuple file(s): the fraction of events
with a track passing `selection`, using the same track variables as
`trigger_efficiency_ntuple` (`TRACK_VARIABLES`), so a cut means the same thing
in both:

```python
run_analysis(analysis="selection_efficiency_ntuple",
             data_file=".../nts.mu2e.CeMLeadingLogMix1BB.MDC2025au_best_v1_1-001.001430_00000000.root",
             output_dir=".../sel_eff",
             parameters={"selection": "100 < p_front < 110",
                         "denominator": "status == 1 and pdg == 11 and downstream "
                                        "and p_front > 80 and nactive >= 15 "
                                        "and chisq / ndof < 5"})
```

`selection` is required. `denominator` defaults to `""`, which is every event
in the ntuple, including events with no track. An event passes when **one and
the same track** passes both cuts, so the passing events are always a subset
of the denominator events. The denominator counts ntuple entries, not
generated events: a production ntuple may already have dropped events
upstream. On the CeMLeadingLogMix1BB example file, the
`trigger_efficiency_ntuple` default cut passes 7178 of 8212 events (87.4%).
Of those, 6503 (90.6%) have a track at 100 < p_front < 110 MeV/c. Track
counts are in `n_tracks_denominator` and `n_tracks_passed`, and `data_files`
combines several files, with per-file counts in `metadata.per_file`. In a
simulated file both cuts can also use the MC truth variables (`mc_*`), as
in `trigger_efficiency_ntuple`; naming one on a file without truth is an
error saying so.

## momentum_resolution_ntuple

The two parts of the tracker's momentum response, from the MC truth in a
simulated EventNtuple, for every track passing `selection`:

- **resolution**: reconstructed minus true momentum at the tracker front
  (TT_Front), i.e. how well the fit measures the momentum it sees;
- **energy loss**: true momentum at creation minus true momentum at TT_Front,
  i.e. what the particle lost before reaching the tracker.

Their difference, reconstructed at TT_Front minus true at creation, is the
combined response `fullsim_sensitivity` folds the DIO spectrum with.

```python
run_analysis(analysis="momentum_resolution_ntuple",
             data_file=".../nts.mu2e.CeMLeadingLogMix1BB.MDC2025au_best_v1_1-001.001430_00000000.root",
             output_dir=".../resolution",
             parameters={"selection": "status == 1 and pdg == 11 and downstream "
                                      "and p_front > 80 and mc_start_code == 168"})
```

The truth is `trigger_efficiency_ntuple`'s MC variables: the true momentum
at creation (`mc_p_start`, the track's own particle in `trkmcsim`) and at the
downstream-going TT_Front crossing (`mc_p_front`, from `trksegsmc`, the
earliest such true step). The selection can use every track and MC variable
plus `resolution` and `energy_loss`, e.g. `mc_start_code == 168` for true CE
only. Its default is `trigger_efficiency_ntuple`'s default cut. A file
without `trksegsmc`/`trkmcsim` (e.g. data) is refused with a message saying
the analysis needs simulation.

Both distributions have long tails, so besides the mean and rms the metrics
give the median and `sigma68`, half the width of the central 68% (the sigma
of a Gaussian, without a fit), and `energy_loss_p90`. The metrics use every
track; the `*_min`/`*_max`/`*_bin_width` parameters set only the histograms
(`momentum_resolution.root`, TH1D `resolution` and `energy_loss`) and the
plots (`figures/resolution.png`, `figures/energy_loss.png`); the histograms
span `*_min` to `*_max` exactly, in the whole number of bins nearest
`*_bin_width` (the axis label gives the width used). How many tracks
fall outside them is in `metadata.outside_histogram_range`.

`tail_fraction` is the share of tracks with |resolution| > `tail_mev`
(default 1 MeV/c), with its binomial `tail_fraction_err`. `bins` adds, in
`metadata.bins`, `n`, `sigma68`, `median`, `tail_fraction` and
`tail_fraction_err` for each bin of `nactive` (active hits: `<15`, `15-19`,
`20-24`, `25-29`, `30-39`, `>=40`, as TrkCondTuning's resolution tables)
and/or `p_true` (true momentum at TT_Front, edges `p_true_edges`, open at both
ends), e.g. `bins="nactive, p_true"`; an empty bin has `n` 0 and null values.
The binned tracks are the selected ones with truth, as for the metrics.
On the
CeMLeadingLogMix1BB example file, with the default selection, 7192 tracks
in 7178 events give a resolution sigma68 of 0.22 MeV/c (median -0.005, rms
1.5) and an energy loss with median 0.73 MeV/c (mean 1.39, 90% below
2.5 MeV/c).

## calo_cluster_resolution_ntuple

The calorimeter's counterpart of `momentum_resolution_ntuple`: for every
cluster passing `selection`, its MC truth (`caloclustersmc`, one entry per
`caloclusters` entry) gives

- **dE** = reconstructed cluster energy minus `etot`, the true energy every
  particle deposited in the cluster's crystals;
- **dT** = reconstructed cluster time minus `tprimary`, the earliest true
  deposit of the cluster's leading particle (the one that deposited most).

```python
run_analysis(analysis="calo_cluster_resolution_ntuple",
             data_file=".../nts.mu2e.CeMLeadingLogMix1BB.MDC2025au_best_v1_1-001.001430_00000000.root",
             output_dir=".../calo_res",
             parameters={"selection": "mc_rel == 0 and energy > 50"})
```

The selection is per cluster, over `CLUSTER_VARIABLES` (repeated in the
parameter's description): the reconstructed `energy`, `time`, `disk`,
`size`, centroid radius `r` (in the disk's frame), ..., the truth (`mc_etot`,
`mc_eprimary`, `mc_tprimary`, `mc_nsim`, `mc_purity` = eprimary/etot), and
`de`, `de_frac`, `dt` themselves. Two things about the truth are easy to get
wrong:

- The truth's "primary" is the cluster's leading contributor, not the
  event's generated particle. `mc_rel` is how it is related to that
  particle (MCRelationship: -1 none, 0 same, 1 daughter, 2 mother,
  3 sibling), so the default `mc_rel == 0` keeps the clusters the generated
  particle made itself: the CE in a CE sample. Pileup clusters are -1.
- `tavg` is not used. Newer EventNtuple versions fill it with `tprimary`;
  older files carry something else, tens of ns away (on the example file it
  differs from `tprimary` for two thirds of the clusters).

A cluster without truth (`mc_nsim == 0`) has NaN MC values and never enters
the distributions. A file without `caloclustersmc` is refused, saying the
analysis needs simulation. The metrics are the mean, rms, median and
`sigma68` of dE and dT, and the median and sigma68 of `de_frac` (dE over the
true energy). The `de_*`/`dt_*` range and bin-width parameters set only
`calo_cluster_resolution.root` (TH1D `de`, `dt`) and the plots
(`figures/cluster_de.png`, `figures/cluster_dt.png`).

On the CeMLeadingLogMix1BB example file, the 6491 CE clusters above 50 MeV
(of 56159 clusters in 8212 events) give dE median -0.47 MeV, sigma68
1.35 MeV (1.6% of the true energy), and dT median +1.91 ns, sigma68
0.56 ns: the reconstructed time sits about 2 ns after the earliest true
deposit.

## variable_comparison_ntuple

Compares one variable between two sets of EventNtuple files: the input
(`data_file(s)`, "new") and a baseline (`reference_file(s)`, "ref"), e.g.
the same events before and after a code change, or two configurations of a
sample.

```python
run_analysis(analysis="variable_comparison_ntuple",
             data_file=".../nts.mu2e.CeMLeadingLogMix1BB.MDC2025au_best_v1_1-001.001430_00000000.root",
             reference_file=".../nts.mu2e.CeMLeadingLogMix1BB.MDC2025au_best_v1_1.001430_00000000.root",
             output_dir=".../compare",
             parameters={"variable": "p_front",
                         "selection": "status == 1 and pdg == 11 and downstream and p_front > 80"})
```

`level` says what the variable belongs to: `track` (the names of
`trigger_efficiency_ntuple`, `mc_*` included) or `cluster` (those of
`calo_cluster_resolution_ntuple`; the truth ones need `caloclustersmc`, the
rest work on data). `variable` is a name or an expression of them (a
true/false name such as `has_front` compares as 0/1), and
`selection` (empty by default: every object) picks the objects. Two
comparisons come out:

- **Distributions**, always: every selected object's value, overlaid with
  their ratio (`figures/variable_comparison.png`; a bin only the reference
  fills shows as ratio 0), scaled per event by
  default (`normalize`: `events`, `area` or `none`) so a change in how
  many objects pass shows. The metrics give each sample's count, mean, rms,
  median and sigma68, the mean shift (with its error as for independent
  samples) and median shift, and the two-sample KS statistic and p-value.
- **Matched events**, when the samples share events: each event's first
  selected object (the ntuple's order) in one sample against the other's.
  `n_events_gained` / `n_events_lost` count the matched events that have a
  selected object in only the new / only the reference sample,
  `n_events_changed` those whose value moved (by more than 1e-6
  relatively), and `diff_*` summarize new - ref over the events with a value
  in both (`figures/variable_difference.png`). "First" is the same object
  in both only when the objects come out in the same order, as they do for
  a reprocessing of the same events. With `match_events="auto"` events are
  matched when at least half of the smaller sample's (run, subrun, event)
  ids are in both, since independent samples can share a few by chance;
  `yes` insists, `no` skips it. A sample that repeats a (run, subrun,
  event), e.g. from files combined twice, cannot be paired: `auto` does
  not match it and `yes` is refused. Unmatched, the matched metrics are NaN
  (`n_events_matched` is 0).

One sample with nothing selected is still compared, since a reprocessing
can lose every object, or find the first ones: its statistics, the shifts
and the KS test are NaN, and the matched events count as gained or lost.
Only with nothing selected in either sample is it an error.

`range` (`'low, high'`; by default the 0.5-99.5% quantiles of both samples)
and `n_bins` set the histograms, not the metrics. `variable_comparison.root`
holds the unscaled TH1Ds `new`, `ref` and, when matched, `diff`; their
stored mean and RMS are the binned ones.

On the CeMLeadingLogMix1BB file 001430_00000000, the `MDC2025au_best_v1_1-001`
ntuple against the `MDC2025au_best_v1_1` one matches all 8212 events and finds
nothing changed, in tracks or clusters: the re-run reproduces the original.
Against the same CE sample without pileup (`CeMLeadingLogOnSpill.
MDC2025au_best_v1_5`, not the same events), cluster `energy` shows the
pileup clusters (below ~50 MeV, nearly all from the mixing) and the CE peak
near 90 MeV in both. Files from older EventNtuple versions (MDC2020) lack
branches the track and cluster readers need, and are refused saying which.

## muon_stops

The stop profile of a MuBeam-stage stop file: where the muons stopped (z
along the DS, radius from its axis), when, and what momentum they had where
they crossed ST_In, the virtual detector just upstream of the stopping
target.

```python
run_analysis(analysis="muon_stops",
             data_file=".../sim.mmackenz.TargetStops.Run1Bak_local0813111400.001800_00000000.art",
             output_dir=".../stops")
```

One mu2e job (`fcl/muon_stops.fcl`) runs two Offline modules on the stop
filter's collections. `StoppedParticlesDumper` writes each stop's position,
time and codes, as Offline's `TargetStopsDumper.fcl` and Production's
`Tests/TGTstops.fcl` do. `StepPointMCDumper` writes the stopped muons'
virtual-detector steps. `stop_filter` (default `TargetStopFilter`) points
both at another stream's collections: `PolyStopFilter` for PolyStops,
`IPAStopFilter` for IPAStops. The radius is from the DS axis, at
x = -3904 mm (`mu2e.solenoidOffset`). The ST_In momentum is that of every
downstream-going muon crossing of ST_In in the file. The dumpers write no
event number, so a crossing is not paired with its stop; in a stop file the
crossings are the stopped muons', and `n_st_in` is there to compare with
`n_stops`.

Outputs: the metrics (mean/rms/median of z and radius, mean/median time,
mean/median/rms of the ST_In momentum, with the stop and generated-event
counts), `muon_stops_hists.root` (TH1Ds `stop_z`, `stop_r`, `stop_time`,
`p_st_in` and the TH2D `stop_r_vs_z`) and the same as plots in `figures/`.
For a stopping *rate*, use `muon_stop_rate` on the same file: it divides out
the stream's prescale.

On the Run1Bak TargetStops example file, 735 stops from 12500 generated
events sit on the foils of its extended target, between z = 5000 and
6750 mm (mean 5415 mm), at a mean radius of 67 mm and a median time of
238 ns. Every stop has one ST_In crossing, with a median momentum of
32.8 MeV/c (5-49 MeV/c).

## approx_ce_sensitivity

A Python conversion of `Mu2eOptAna/scripts/rough_run1a_sensitivity.C`. Signal
is CE, background is DIO plus cosmics, and it estimates S/sqrt(B) for the best
momentum window:

1. **Signal shape** — `primary_trk_front_energy` (energy at the front of the
   tracker) for the events passing `selection` (default: >10 MeV visible in
   the calorimeter, the macro's `hist_2` cut), filled from `EDepAna/tree` with
   the binning of EdepAna's `trk_front_energy` histogram, rebinned x2 and
   scaled to a rate for `npot` protons at `SIGNAL_BR` (R_mue = 1e-13 per
   capture times 0.609 captures per stop on aluminum) and
   `sig_eff`, then smeared by a Gaussian tracker resolution (sigma = 0.2 MeV).
   Pass `stops_per_pot` instead of `sig_eff` to have it worked out:
   `sig_eff = stops_per_pot * acceptance`, the acceptance being the file's
   events passing `selection` (weighted) per generated CE event, from
   EdepAna's running `ngen` — so the selection sets the signal's size as well
   as its shape. Pass exactly one of the two. The file must come from one
   full `edep` run: one cut short by `max_events` undercounts the acceptance
   and is refused when `edep`'s record says so (a file without the record,
   e.g. from a production job, runs with a warning in the log), and a merged
   (hadd'ed) one is refused when `ngen` falls — not every merge shows that
   way, so do not merge `edep` outputs.
2. **DIO** — the Heeck/Szafron theoretical spectrum, scaled to a rate, then
   smeared by the *measured* energy-loss response
   of the same events (`primary_trk_front_energy_diff`) and the same
   resolution.
3. **Cosmics** — flat in momentum at `cosmic_rate_per_s_per_mev` (default:
   the rough Run-1A mu- -> e- rate), scaled by the on-spill live time implied
   by `npot`.
   For a configuration with a scaled detector-solenoid field, pass
   `ds_field_scale` (0.75 to 1.1, momentum mode only): the rate is multiplied
   by a measured factor (0.836 at 0.75, 1 at 1, 1.037 at 1.1), reported as
   `cosmic_ds_field_factor`. A lower field bends higher-momentum cosmic
   electrons, which are rarer, into the window.
4. **Window scan** — every `[x1, x2]` with `x1 >= 50 MeV`, keeping the best
   S/sqrt(B). The top 10 windows go to the log.

### Box cuts (`cut_mode="box"`)

`cut_mode="momentum"` (the default) is everything above: the momentum window
alone, with no time or geometry cut, and every number as it was before the box
option existed. `cut_mode="box"` also optimizes cuts on **time, R(max), d0 and
cos(theta)** next to the momentum window, by coordinate ascent on the Punzi
figure of merit S/(a/2 + sqrt(B)) with a = 1.28 (90% CL). Not S/sqrt(B): with
five cut variables the background can be cut to ~0 while keeping a sliver of
signal, where S/sqrt(B) diverges; the expected limit scales roughly as
1/FoM. It
needs a tree with the tracker-front helix branches (see the selection section;
an Offline with PR #2092, not yet in a Musing) and otherwise returns an error
saying so and that `cut_mode="momentum"` works on the file.

New parameters: `cut_mode`, `muon_lifetime_ns` (default 864, the bound-muon
lifetime in aluminum), `time_min_ns` / `time_max_ns` (default 525 / 1650: the
base time cut, which the time optimization may only tighten). In momentum mode
the time window is **not** applied.

`tsda_veto` (box mode only, default 0) set to 1 adds a fast-sim version of the
reco TSDA veto, which rejects a track whose upstream extrapolation reaches the
TS downstream absorber (an annulus, 235 < r < 525 mm) instead of reflecting
in the DS gradient. With rough nominal fields, 1 T at the tracker front and
2 T at the TSDA (no field map), a track reaches it if
sin^2(theta) x 2 T / 1 T < 1 (cos(theta) > 0.707, from p_T^2/B conserved). Its
helix center rc = (R(max) + d0)/2 and radius R = (R(max) - d0)/2 shrink by
sqrt(1/2) on the way, and with the phase at the TSDA unknown its chance of
hitting is the fraction of the turn inside the annulus. Each CE event and
cosmic sample point is weighted by 1 - that chance; DIO takes the CE's
efficiency. `ce_tsda_survival` and `cosmic_tsda_survival` report the
surviving fractions before the box cuts (-1 when off). A box whose cos cut
stays below 0.707 is unaffected, since nothing in it reaches the TSDA.

`front_time_min_ns` (box mode only, default 500; 0 turns it off) models the
production's digitization window: a CE event whose tracker-front time
(EdepAna `primary_trk_front_time`), folded into the 1695 ns microbunch, is
below it is dropped from the selection, so from the CE acceptance, the signal
shape and the DIO response alike. The events' own times carry the stopped
muons' arrival times, which shift with the stopping target (the alternate
designs' CEs arrive ~25-35 ns earlier, and the production keeps ~3% fewer of
them), something the exponential time model cannot see. To not count the
early loss twice, the box's CE time efficiency is then the exponential's share
of [t1, t2] above the cut, eps_t / eps(front_time_min_ns, T).
`ce_front_time_survival` reports the kept fraction of the selection (-1 in
momentum mode, which ignores the parameter).

`cosmic_field_scale` (box mode only, default 1; 0.5-2) reshapes the cosmic
geometry for a detector-solenoid field scaled by s from the one the shapes
were taken at. A field change leaves each track's momentum and cos(theta)
alone and scales its helix radius to R/s; the helix is pinned at its R(max)
point, so R(max) is unchanged, the center moves to |R(max) - R/s| and
d0 = R(max) - 2R/s (up for a stronger field). R(max) is the pin because the
loose shapes' R(max) ends sharply at the tracker's outer edge (95%/99% below
698/714 mm): an acceptance edge, not a production feature, and one a field
change does not move. Pinning the center instead would put 24% of the tracks
past 700 mm at s = 0.9, tracks the reconstruction would never have kept. So
R(max) cut efficiencies do not change with s; d0 cuts (and the TSDA veto,
through rc and R) do. Limits: it does not rescale the loose cosmic rate, it
cannot add tracks the nominal field kept out of the tracker, and it does not
touch the CE: pass an EdepAna file simulated at the same field. The log
prints the field the CE helices imply (median of p sin(theta)/(c R), truth at
the tracker front) to check that; compare it with a nominal-field CE run, not
with the shapes' 1.036 T, which is a reco fit's effective field. The TSDA veto keeps its 2 T / 1 T ratio, right for a field scaled
uniformly through the TS and DS.

Model. For the cosmics, momentum, time and the (helix-center radius rc, cos)
distribution are taken as mutually separable; for the CE only time is separable
from the rest, momentum and geometry are not (see S below). For a box [p1,p2] x [t1,t2] x
R(max) x d0 x cos:

- CE time follows the muon lifetime over one 1695 ns microbunch, density
  exp(-t/tau): eps_t = (e^(-t1/tau) - e^(-t2/tau)) / (1 - e^(-T/tau)).
  With `front_time_min_ns` = t_f > 0 this becomes the share above t_f,
  eps_t(max(t1, t_f), max(t2, t_f)) / eps_t(t_f, T), on top of the per-event
  front-time cut.
  Cosmic time is flat over the time range of the loose cosmic shapes (the `t0`
  axis of the shapes file, 400-1700 ns): eps_t = overlap / width.
- CE geometry is counted per event: the weighted fraction of the selected
  events that reached the tracker front whose (R(max), d0, cos) pass.
- Cosmic geometry is a fixed-seed sample (200k points) drawn from the shapes
  file's `rc_vs_cos` (bin by content, uniform inside it) with p flat over the
  signal bins inside the shapes' momentum range (100-110 MeV/c) and
  R = p sin(theta) / (0.299792458 B), B the effective field 1.036 T;
  R(max) = rc + R, d0 = rc - R. Each point keeps its momentum bin, so the
  geometry efficiency is counted in the box's own p window (R(max) and d0 grow
  with p: a high R(max) cut passes only high-momentum cosmics). The p window is
  therefore kept inside 100-110 MeV/c, where the loose rate is defined.
- S = eps_CE,t x the sum, over the CE events passing the geometry cuts, of
  weight x W(bin) x (the signal's per-entry normalization), W(j) being the
  fraction of a unit entry in signal bin j that the tracker-resolution smearing
  puts in the p window (a response matrix built with the same `Spectrum.smear`
  as the signal). That is the smeared signal spectrum of only the passing
  events: a d0 or R(max) cut removes low-energy-loss events preferentially, so
  the in-window fraction is not the momentum-integrated one. With open geometry
  it is the plain window sum. The log reports the in-window geometry
  efficiency (signal with the geometry cuts / without) next to the
  momentum-integrated one; `ce_box_efficiency` stays time x the
  momentum-integrated geometry efficiency.
  DIO = (DIO summed over the p window) x eps_CE,t x the CE's
  momentum-integrated geometry efficiency: **a known first-order
  approximation**, the DIO's time and geometry efficiencies are taken equal to
  the CE's; DIO is a different momentum spectrum, so the CE's in-window
  correlation does not transfer. Cosmic = eps_cos,t x the sum over the p
  window of (cosmic spectrum in the bin) x (the sample's geometry efficiency
  in that bin), with no further scaling; `cosmic_box_efficiency` is eps_cos,t
  x the geometry efficiency in the window. Window sums are direct slice sums.
- Because the box applies the time/R(max)/d0/cos cuts explicitly, `sig_eff`
  must **not** include their efficiency (nor may `selection`, when
  `stops_per_pot` takes the acceptance from it).

**The cosmic rate.** In box mode `cosmic_rate_per_s_per_mev` is the
cosmic-electron rate for the *loose* selection the shapes were extracted with
(ConvAna set 81: e-, APR/CPR trigger, upstream-reflection and multi-track
vetoes, 100 < p < 110 MeV/c; no t0, cos, R(max) or d0 cut). Its default (0
means "the recommended rate for `cut_mode`") is the Run-1A rate 10/7.8e5 times
the loose/tight yield ratio of the shapes file (`reference_cuts.combined`:
0.0320 of the loose set passes the tight Run-1A cuts 540 < t0 < 1650 ns,
0.525 < cos < 0.649, 482 < R(max) < 642.6 mm, so about 31x, ~4.0e-4 per s per
MeV/c). In momentum mode the default is 10/7.8e5, applied as-is: the rate after
whatever fixed selection the result is meant to represent. A value you pass
overrides either; the metric and log report the value used, and the run's
`cosmic_rate_source` says `mode default` or `user` (`cosmic_loose_to_tight_ratio`
reports the ratio). In box mode `momentum_only_sensitivity` is computed with
this loose-selection rate, so it is not the number momentum mode gives by
default.

Optimization. It starts from the momentum-only window (clipped to the cosmic
sample's 100-110 MeV/c), the tight Run-1A cuts (time clipped to the base
window) and no d0 cut; if no CE passes those geometry cuts it starts from open
geometry instead, since a step that moves one variable could not leave it. Each step re-optimizes one
variable's (low, high) pair jointly on a grid with the others fixed, by
histogramming the variable for the events/sample points passing the other cuts
and using cumulative sums outward from each lower edge (O(N + G^2)); a step is
kept only if it does not lower the FoM. Order p, t, R(max), d0, cos.
Grids: p = the spectrum bins in 100-110 MeV/c, t 5 ns steps inside the base window,
R(max) 400-1100 mm in 5 mm, d0 -700..700 mm in 5 mm, cos 0..1 in 0.005 (the
d0 and cos grids have under/overflow bins, so a cut at a grid end is open on
that side). R(max) is never open below: a track needs R(max) > 400 mm to have
hits in the tracker, so `RMAX_MIN_MM` is the floor of its lower cut for CE and
cosmics alike (applied wherever the geometry is counted, so `ce_geometry` is
relative to all selected events, including those below 400 mm). Sweeps stop when one gains < 1e-6 relative or after 20.

Metrics. In box mode `sensitivity`, `signal_box_low_mev` / `_high_mev` (bin
centers, as in momentum mode), `signal_rate`, `dio_background`,
`cosmic_background` and `total_background` describe the optimized box. The new
metrics are always reported, -1 in momentum mode: `time_low_ns`,
`time_high_ns`, `rmax_low_mm`, `rmax_high_mm`, `d0_low_mm`, `d0_high_mm`,
`cos_low`, `cos_high`, `ce_box_efficiency` (eps_CE,t x eps_CE,geom) and
`cosmic_box_efficiency`; `momentum_only_sensitivity` is the momentum-only
result in both modes, and `punzi_fom` is the Punzi FoM of the headline window
or box in both modes. The log lists the final cuts, efficiencies, the
loose/tight ratio and each sweep's FoM. Box mode adds one PNG per
variable in `figures/` (`box_p.png`, `box_t.png`, `box_rmax.png`,
`box_d0.png`, `box_cos.png`): the cosmic distribution as expected counts per
bin in the optimized configuration, "nominal" (base time window, p in 100-110
MeV/c, no box cuts) and "after the other cuts" (all optimized cuts but this
variable's), with the selected range shaded. The CE signal is overlaid on a
right-hand axis ("Expected CE counts / bin", dashed blue for "after", dotted
for "nominal") in the same normalization as `signal_rate`: the smeared
spectrum of the passing events for p, the lifetime model binned in time, and
for the geometry variables the events' in-window signal.

The cosmic shapes are `data/cosmic_shapes.json` and `data/cosmic_shapes.root`,
found relative to the module. Regenerate them with
`scripts/extract_cosmic_shapes.py` (read its docstring for the input and
options).

The numbers are rough by construction: this is a figure of merit for comparing
beamline configurations, not a sensitivity calculation. Note it needs a **CE
signal** sample — given a file where no event passes the selection and
reaches the tracker it reports that plainly instead of dividing by zero. It
also needs an ntuple from EdepAna in Offline v13_39_00 or later (the step
counts, from PR #2067, are not needed): older ones
have only the histograms, and are refused with a message saying to rerun
`edep`.

Three deviations from the macro, all deliberate:

- It logs the best window for each of the 10 best lower edges rather than all
  ~100k scanned — the top 10 overall only ever differ by a bin.
- Window sums are accumulated from each window's own edge, never as
  differences of whole-spectrum prefix sums. The DIO spectrum spans ~18 orders
  of magnitude, and differencing totals of ~4e17 to get a count of order 1
  loses it entirely to float cancellation (it silently reported
  `dio_background = 0`). `tests/test_tools.py` locks this in.
- Smearing is `np.convolve` against a kernel resampled onto the smeared
  spectrum's own binning (`spectrum.py`), not a bin-by-bin redistribution: the
  Gaussian resolution is integrated over each offset bin and the measured
  response is interpolated rather than snapped to the nearest bin. On the
  Run-1B CE sample that moves `dio_background` by ~2% and `sensitivity` by
  0.01%.

### Expected limit

Besides S/sqrt(B), `approx_ce_sensitivity` reports `expected_limit`: the median
expected 90% CL CLs upper limit on R_mue for the `npot` given, from a counting
experiment on the Asimov data (the background alone, without fluctuations).
The signal-count limit s solves q(s, b) = 1.645^2, with q from Cowan, Cranmer,
Gross and Vitells (Eur. Phys. J. C 71, 1554) or, with a background uncertainty
sigma, Bhattiprolu, Martin and Wells (arXiv:2009.07249); the limit on R_mue is
s / S x 1e-13, S being the window's signal at R_mue = 1e-13. Its momentum
window is scanned like S/sqrt(B)'s (bin centers, from 50 MeV) but chosen to
minimize the limit, and it is computed on the momentum spectra in either
cut mode. `expected_limit_box_low_mev` / `_high_mev`, `expected_limit_signal`
and `expected_limit_background` describe that window.

S/sqrt(B) is the limit's large-background, no-uncertainty limit. With a few
background events, or with a background uncertainty, the two rank windows and
designs differently, and the ranking then depends on `npot` (the run length):
the background uncertainty grows with the background while its statistics grow
with its square root, so a long run favours narrower windows. One parameter,
used by the limit only, sets the uncertainty: `background_uncertainty`, the
relative uncertainty on the window's background (0.1 for 10%). It defaults to
0 (statistics only); how well the background is known is an analysis choice,
so pass the value your study assumes. The limit is only as good as the
background: `cosmic_rate_per_s_per_mev` must describe the cosmics left after
the selection and veto the result stands for.

## fullsim_sensitivity

The full-simulation counterpart of `approx_ce_sensitivity`, built the same
way: `sensitivity` = S/sqrt(B) in the best momentum window, with a DIO and
a cosmic background. Where `approx_ce_sensitivity` takes the signal shape
and energy loss from EdepAna's truth-level tree and assumes an efficiency
and a Gaussian resolution, this measures all of them from reconstructed CE
mixed with pileup: CeMLeadingLogMix1BB EventNtuple files, e.g.
`/pnfs/mu2e/tape/phy-nts/nts/mu2e/CeMLeadingLogMix1BB/MDC2025au_best_v1_1-001/`.
`fullsim/README.md` says how to run it.

1. **Cuts**: the cut set `run1a_v01` (`cut_set`; pyfitter's `run1a_tsda`,
   the only version so far; versions are added, never edited), track by track, as its `Analyze.define_cuts` applies them
   and in its order (`fullsim/cuts.py`): the Run 1A track selection with the
   signed-d0 window and the TSDA veto (ConvAna set 79) and a 540-1650 ns
   time window (pyfitter's `within_t0_540`). On by default: every cut pyfitter switches on for the set
   except its fit ranges (`in_mom_range`, `within_t0`), which the momentum
   scan and `time_window` stand in for. Add or drop cuts by name with
   `enable_cuts` / `disable_cuts`, and move the `trkqual_min` / `trkpid_min`
   thresholds (default: the set's, 0.145 and 0.574 for `run1a_v01`). `or_trigger` passes an event that any of
   `trigger_paths` accepted, by default the production tracker paths
   `apr_TrkDe_80m70p` or `cpr_TrkDe_80m70p`, as in pyfitter. With every cut
   on, the cut flow on a CE mix file matches pyfitter's cut for cut. The cut
   flow goes to `cut_flow.csv` and to `metadata.cut_flow`.
2. **Signal**: each event with a selected track is represented by its
   first selected track: momentum and time at the tracker front, MC origin,
   and true momentum at birth. An event whose first track has more than one
   front segment is not counted, as in pyCount. The signal is the true CE
   among these with a time inside `time_window` (default the cut set's:
   540-1650 ns; open),
   so a pileup track passing the cuts is not signal. Their reconstructed
   momentum, binned as `approx_ce_sensitivity`'s signal (0.2 MeV/c), is
   scaled as Production's `normalizations.py` has it: NPOT x
   `stopped_muons_per_pot` x 0.609 captures per stopped mu- x `rmue`
   (default 1e-13) x efficiency. `stopped_muons_per_pot` is
   MuBeamCat x MuminusStopsCat efficiency x 1000, computed by default from
   the stop chain's SAM datasets (7.67e-4 for the MDC2025 chain) as
   Production's `CreateSimEfficiency.sh` does with
   `mu2eGenFilterEff`: events in each dataset over events generated
   (`fullsim/normalization.py`). The chain is traced from the input files'
   SAM ancestry (`stop_datasets` `auto`): the MuminusStopsCat dataset the
   CE were generated from and the MuBeamCat dataset behind it. No SimEfficiencies2 table is needed, so a
   new iteration of the simulation works before it is in the database;
   pass a number to skip SAM. The
   efficiency is measured: CE counted over the events generated to make the
   input files, so it includes the digitization filter's acceptance. The
   generated count is each file's `dh.gencount` in SAM, from its nearest
   ancestor that has one (the parent mcs file; `fullsim/provenance.py`),
   or the `n_generated` parameter where SAM cannot be reached.
   `upstream_eff` (default 1) multiplies in any further loss.
   No resolution is added; the reconstruction already has it.
3. **DIO**: `approx_ce_sensitivity`'s Heeck/Szafron spectrum, as a count per
   0.01 MeV bin for NPOT x `stopped_muons_per_pot` x 0.391 DIO per stopped
   mu-, folded with the measured response of the signal
   events (reconstructed momentum at the tracker front minus true momentum
   at birth: energy loss and resolution together). The response integrates
   to the measured efficiency, so DIO electrons pass the selection as CE do.
4. **Cosmics**: measured on the cosmic sample `cosmic_source` names
   (required; `fullsim/cosmics.py`): one or more comma-separated SAM
   dataset names, e.g. the official cosmic mix made with the inputs'
   configuration and mix (`CosmicSignalMix1BB` for `CeMLeadingLogMix1BB`),
   or a path (anything with a `/`: comma-separated `.root` files,
   directories or globs) for EventNtuple files on disk, each a Mu2e file
   name. The files pass the same cuts,
   trigger and time window; an event counts when a cosmic made its first
   selected track (pileup DIO in a cosmic mix is already in the DIO
   background). Three rules, the same for every sample:
   - **Livetime**: the one the ntuples store per subrun
     (`EventNtuple/subrunNtuple` `cosmicLivetime`), summed over the subruns
     read. Stage 2 recomputes it from the events it resampled, so it is
     right for any events per job. Samples made before Offline `52ff4a0d`
     (2026-08-24) store one that is too low (an integer division in
     `Mu2eProductMixer::endSubRun`; the official MDC2025be cosmic mixes by
     22%), and ntuples older than EventNtuple 6.17 (MDC2025au) store none
     and are refused. A subrun listed twice, or a stored value that is not
     positive, is refused.
   - **Datasets**: each dataset (file name without its sequencer) is one
     part of the cosmic flux; its events count against its own livetime
     and the datasets' rates add, so a split sample's main and decay
     streams go in together. Two datasets that differ only in
     configuration are the same sample twice and are refused.
   - **Weights**: an event's weight is the `FamilySplit` weight where its
     file stores one (a FamilySplitSource split sample, whose copies of one
     input event, event // 4000, count once in the error), else 1. The file
     decides; there is no setting. A stripped copy's weight is 0 or negative
     when its families' weights add up to 1 or more (Mu2e/Offline#2154); it
     is kept and summed. A stored weight that is not a finite number is
     refused. With `cosmic_max_files`, a SAM definition holding
     several datasets is capped per dataset.
   Each counted event stands for its weight x (on-spill time NPOT implies)
   / (its dataset's livetime). `cosmic_max_files` reads only the first
   files by name of each dataset. `cosmic_shape` `flat` (default) spreads
   the weighted count in [100, 110) MeV/c evenly per MeV/c, never below the
   90% CL limit for none seen (2.303 tracks of the weight one track
   carries, so one or two tracks score it too and a track seen never
   lowers the rate), since the window scan would otherwise chase the gaps
   between single events; `measured` bins them as they are. `cosmic_source`
   `rate` keeps the old model, flat at `cosmic_rate_per_s_per_mev` over the
   on-spill time, as `approx_ce_sensitivity` has it (`cosmic_rate` measures
   such a rate); `cosmic_rate_per_s_per_mev` is refused unless at its
   default when the cosmics are measured.
   Settings that cannot work (a missing path, a rate with a measured
   source) are refused before any file is read. The files read are
   listed in `cosmic_sample.files`. This is the fixed-cut result; `cut_mode`
   `optimize` tunes against the same cosmic sample's tracks, read in the
   same pass and weighted the same way (`opt_cosmic_livetime_s`), so it
   needs one unweighted cosmic dataset (`cosmic_source` not `rate`).
5. **Window**: `approx_ce_sensitivity`'s `scan_signal_box` over momentum. The
   time window is fixed.

The metrics carry `approx_ce_sensitivity`'s meanings: `signal_rate`,
`dio_background`, `cosmic_background`, `total_background` in the window,
and `npot`, `stopped_muons_per_pot`, `n_stopped_muons`, `rmue`,
`n_conversions` and `cosmic_rate_per_s_per_mev` (measured, per second per
MeV/c of on-spill time, unless `cosmic_source` is `rate`) behind them. The
cosmic sample: `cosmic_livetime_s` (summed over its datasets),
`n_cosmic_datasets`, `cosmic_n_eff` and `cosmic_rate_rel_err` (the
effective number of tracks in 100-110 MeV/c and the rate's relative error),
`n_cosmic_files`, `n_cosmic_events`, `n_cosmic_counted` (in the
time window, any momentum), `n_cosmic_flat_range` (in 100-110 MeV/c) and
`cosmic_upper_limit` (1 when fewer than 2.303 were seen, so the limit was
scored); all -1 with `rate`, except `cosmic_rate_rel_err`, which then
reports the `cosmic_rate_rel_err` parameter (the given rate's error;
default -1, unknown; refused with a measured sample). From `cosmic_rate`
pass `rate_rel_err` for a plain count or `shape_method` `fit`, where it is
the whole error; with `shape_method` `factor` it leaves out the shape
factor's error, and with an added rate the added part's, enough to rank
designs that share them, and `rate_total_rel_err` is the one for an
absolute error. `sensitivity_rel_err` is the relative error of
`sensitivity` from the two counts measured here: the reconstructed CE in
the window (binomial, `n_signal_window` of `n_events_generated`) and the
cosmic rate's error, times the cosmic share of B, halved by the square
root. It leaves out the DIO error, the stopped-muons-per-POT error, any
shape of the cosmic rate inside 100-110 MeV/c (the rate's error is carried
unchanged into the window, as the flat model says) and the optimism of
choosing the best window, and it is -1 when the cosmic error
is unknown: `rate` without the parameter, the `measured` shape (the
window's cosmics are not the 100-110 MeV/c count the error belongs to), or
a scored upper limit. Also
`signal_efficiency` (overall) and `signal_efficiency_window`,
`n_signal_window` (reconstructed CE in the window's bins, the events
`signal_rate` counts), and the event counts.
Outputs: `fullsim_sensitivity.log` (with the top windows scanned),
`cut_flow.csv`, and `figures/`: signal vs background, the measured
response, and momentum vs time.

On `nts.mu2e.CeMLeadingLogMix1BB.MDC2025au_best_v1_1-001.001430_00000000.root`
(20000 generated, 8212 reaching the ntuple: acceptance 0.41; about 6 s),
3595 CE pass the `run1a_v01` cuts in 540-1650 ns: efficiency 0.18. For
1e18 POT (7.67e14 stopped mu-, 46.7 conversions at R_mue = 1e-13) the best
window is [103.5, 104.7] MeV/c with S = 5.62, DIO 0.0011 and, with
`cosmic_source` `rate`, cosmics 1.90: S/sqrt(B) = 4.07. The MDC2025au cosmic
mix made like this file is refused: its ntuples store no livetime.
With stopped muons per POT in, the DIO is negligible and the cosmics set
the window. `tests/test_tools.py` locks both in.

Unlike `approx_ce_sensitivity`, whose normalization is its macro's (signal
NPOT x BR and DIO NPOT x (1 - capture fraction), with no stopped muons per
POT), the signal and DIO here are counts for the stopped muons NPOT gives.

## cosmic_rate

The cosmic-ray background rate per second per MeV/c after
`fullsim_sensitivity`'s own cuts, measured from cosmic EventNtuple files
given as the inputs, with the score's selection (`reduce_file`, not a copy)
and its cosmic rules (`fullsim/cosmics.py`): the events whose first track a
cosmic made, in `p_window` (default 100,110 MeV/c, as [low, high), the
range the score's flat rate is counted in) and the time window, each
counting its event weight (the `FamilySplit` weight where its file stores
one, else 1) over the livetime its dataset's ntuples store; datasets add. It takes the score's
`cut_set`, thresholds, cuts, trigger paths and time window. No track in
the windows is an error (the rate is unmeasured, not zero). Metrics:
`cosmic_rate_per_s_per_mev`, `rate_rel_err`, `n_tracks`, `sum_w` (event
weights), `n_eff`, `max_weight_share`, `livetime_s`, `n_subruns`,
`n_datasets`, `n_files`, `n_events`; each dataset's rate is in the extra.
The rate goes to `fullsim_sensitivity` as `cosmic_rate_per_s_per_mev` with
`cosmic_source` `rate`.

With `count_window` (e.g. 90,130, about 3 times the tracks), tracks are
counted there and their rate is carried to `p_window` as `shape_method` says.

`count_window` can take its top from the sample: `90,95%` counts from
90 MeV/c up to the momentum below which 95% of the rate above 90 lies
(`fullsim/cosmics.py` `window_top`). Counted cosmics end in a thin tail,
the top 5% (130-140 MeV/c at the nominal field), that a quadratic does not
follow, and the tail moves with the DS field. With `90,95%` the window is
90-130 at the nominal field (its top is 128-131 on the official sample, on
two Mu2eBO nominal samples and on five target designs) and follows the tail
elsewhere, so one setting serves target and field studies. When the tracks
end inside `p_window` there is nothing above it to fit, and the run counts
in `p_window` (`shape_method` `none`, the reason in `shape_factor_source`).
The window used is `count_window` in the result. Checked on the official
sample's tracks shifted to a DS field scaled by 0.75-1.10 (a model: each
momentum times the scale, not a simulation): in 1000 samples of 180 tracks
per field value every fit gave a rate and the reported error matched the
spread; the run counts in `p_window` in 3% of samples at 0.85 and 97% at
0.80. A fixed 90-130 holds the tail at a lower field (chi2 10-16 for 5 at
0.93-0.97): use it at the nominal field only.

`shape_method` `fit` (the default) uses the sample's own shape: a quadratic
in momentum fitted to its tracks in `count_window`, averaged over
`p_window` (`fullsim/cosmics.py` `shape_fit`). The fit is the Legendre
projection of the tracks onto a quadratic, so it is unbinned and is itself a
weighted count: each track counts with a weight g(p), larger near
`p_window` and smaller or negative near the window's edges. It needs no
optimizer, and its error is grouped by input event exactly as a plain
count's. `shape_factor` is the fitted S, and `rate_rel_err` and
`rate_total_rel_err` are both the fitted rate's error, since S is the
sample's own. Three checks, for a shape a quadratic does not follow:
`shape_fit_chi2` for `shape_fit_ndf` degrees of freedom (bins of 5 MeV/c,
Pearson with the sample's effective weight; a bin the quadratic is negative
over joins its neighbour, and chi2 is -1 with 0 degrees of freedom when
that would leave no bin free), `shape_fit_cubic_pull` (the cubic's share minus the
quadratic's, over its error) and `shape_closure_pull` (the direct share of
`p_window` minus the fit's, over its error, as one ratio so their
correlation is in it). For a sample the quadratic describes,
`shape_fit_chi2` comes out about 1.2-1.6 per degree of freedom on the
cosmic spectrum, not 1: the fit is a projection, a chi2 minimum only for a
flat spectrum. It needs tracks from at least 3 input events. On
toys drawn from the official sample's tracks, at 180 tracks in 90-130 the
fit's error on the 100-110 rate is 8.3%, a direct 100-110 count's 13.0%,
and a fixed S's 7.1% plus S's own 5%. A fixed S is wrong where a design
changes the shape: the DS field moves S by about 1.2-2.4% per 1% of field.

`shape_method` `factor` scales by the shape factor S (`cosmic_shape`):
`shape_factor` when given (with its error `shape_factor_rel_err`, as
`cosmic_shape` reports it), else the table's (`fullsim/cosmics.py`
`SHAPE_FACTORS`, add-only), which holds only for the cut set's default
selection; another selection is refused. `rate_rel_err` leaves out S's
error, which is the same for every sample compared; `rate_total_rel_err`
includes it, for an absolute rate (-1 for a given S passed without its
error). Each run checks S on its own sample: `shape_factor_sample` is the
sample's own S (its error `shape_factor_sample_rel_err`), and
`shape_closure_pull` is (own share - S's share) over the spread the own
share would have if S held, with S's error in quadrature. The `p_window`
tracks are a subset of the counted ones, so this is the conditional test; a
direct rate is the scaled one times `shape_factor_sample` / `shape_factor`.
One sample sees only a large shift (about 25% at 2 sigma for 180 tracks):
combine the pulls over many samples.

Without `count_window` the shape outputs are -1.

`added_rate_per_s_per_mev` adds a rate measured elsewhere on another part of
the same cosmic flux, with its relative error `added_rate_rel_err` (required
with it). It is for points that simulate only the events that can reach a
target region: a stage-1 skim with `CosmicTargetRegionFilter`
(Mu2e/Offline#2226, Production `S1TargetRegionSkim.fcl`) keeps those, and
the main stream's outside part, which a target design cannot change, is
measured once at the nominal with this analysis and the same settings, then
added to every point. `cosmic_rate_per_s_per_mev` is the sum;
`rate_rel_err` is the sample's own error over the total, the part that
differs between points sharing the added rate; `rate_total_rel_err`
includes the added part's error, for an absolute rate; `added_share` is the
added part's share of the total (0 without one). The count window and the
fit act on the sample's own tracks; the fit is a weighted count, so the two
parts add. Each dataset's rate in the extra stays the sample's own.

## cosmic_shape

S = (rate in `p_window`) / (rate in `count_window` x width of `p_window`),
defaults 100,110 and 90,130 MeV/c, with `cosmic_rate`'s selection. A ratio
within one sample, so a wrong stored livetime cancels; its error groups copies
of one input event. Metrics: `shape_factor`, `shape_factor_rel_err`,
`n_tracks_count`, `n_tracks_p`, `n_files`, `n_events`; `default_selection` in
the extra says whether a table row may come from it. The table's `run1a_v01`
row is 0.03142 per MeV/c (relative error 0.050, 279 of 888 tracks) from all
500 files of `nts.mu2e.CosmicSignalOnSpill.MDC2025be_best_v1_5.root` (on tape:
prestage it). A second row counts in 90-140 (no track is counted above 140):
0.02974 per MeV/c (0.050, 279 of 938), 6% more tracks. Do not count below
90: there, split per-design samples hold rare unsplit tracks of weight about
1. A study that changes the field or the geometry measures its own.

![S on the official cosmic sample](docs/cosmic_shape.png)

The spectrum peaks around 100-110 MeV/c, so the 100-110 average and a smooth
fit read at the signal window give the same S (0.0314); the fit changes by
under 1.6% for window centres 101-108.

## The occupancy analyses

How many hits, digis and clusters an event holds: `occupancy_digi` (dig files),
`occupancy_reco` (mcs/rec files) and `occupancy_ntuple` (EventNtuple files).
The first two run `fcl/occupancy.fcl`, i.e. the `OccupancyAna` analyzer of
Offline PR #2070 (merged 2026-10-28, in no Musing release yet, so they need a
work area built on an Offline with it; on any other, the result says so and
names the PR). It needs no geometry or conditions. Both are configured by
a tag per collection, `<collection>_tag`, where an empty string skips the
collection:

| analysis | collections (default tag) |
|---|---|
| `occupancy_digi` | `strawdigis` (`makeSD`), `calodigis` (`CaloDigiMaker`), `crvdigis` (`CrvDigi`) |
| `occupancy_reco` | `strawhits` (`makeSH`, the single-straw ComboHits), `combohits` (`makePH`, the panel ComboHits), `calohits` (`CaloHitMaker`), `caloclusters` (`CaloClusterMaker`), `calorecodigis` (off) |

The defaults are the production labels; check a file's with
`mu2e -c Offline/Print/fcl/dumpDataProducts.fcl -s FILE -n 1`. An mcs file's
digi, CRV pulse and CRV cluster collections are SelectReco subsets, kept for
the reconstructed objects, not the full occupancy, so `occupancy_reco` does not
offer them, and CaloRecoDigis only as an option that is off by default. Use
`occupancy_digi` on a dig file for digi occupancy. `occupancy_reco` also takes
a window, `hit_time_min`, `hit_time_max` (ns) and `calo_hit_energy_min` (MeV),
default everything, applied to the straw hit and panel ComboHit corrected time
and the calo hit time and energy.

```python
run_analysis(analysis="occupancy_reco",
             data_file=".../mcs.mu2e.CeEndpointMix1BB-KL.Run1Baw_best_v1_5.001470_00000001.art",
             output_dir=".../occupancy", max_events=50,
             parameters={"hit_time_min": 700, "calo_hit_energy_min": 10})
```

Each run writes its own `occupancy_job.fcl` in `output_dir`: the shipped
`fcl/occupancy.fcl` (which configures no collection) with the tags and window
appended. For every collection of the analysis there are `<c>_mean`, `<c>_rms`
and `<c>_max` (per event, over the events that have it), and
`<c>_events_found` and `<c>_events_missing`, from the summary table
OccupancyAna prints. From the per-event tree come `n_events`, the mean count in
the busiest tracker plane (`strawdigis_`/`strawhits_busiest_plane_mean`, with
every plane's mean in `metadata.per_plane_mean`) and in each calorimeter disk
(`calodigis_disk0_mean`, `calohits_disk1_mean`, ...), and for `occupancy_reco`
the windowed counts `strawhits_sel_mean`, `combohits_sel_mean`,
`calohits_sel_mean` and `combohit_straws_mean` (the straw hits in the panel
ComboHits). A skipped collection's metrics are -1 so every listed metric is
always there, and so are the statistics of a collection no event had. A
configured collection missing from every event is flagged in
`metadata.warnings` and the message, since it nearly always means a wrong tag.
There is no per-generated-event normalization: OccupancyAna has no gen count.

`occupancy_ntuple` runs no job. From an EventNtuple it reads `hitcount` (the
whole event, not a SelectReco subset: `nsd`, the straw digis, and the straw
hits flagged energy-, radius-, time-selected and background, `nesel`,
`nrsel`, `ntsel`, `nbkg`), the sizes of `calohits`, `caloclusters` and
`crvcoincs`, `crvsummary` (`nHitCounters`, `totalPEs`) and `tcnt.ntrk`, each
as `<q>_mean`, `<q>_rms` and `<q>_max` (`strawdigis`, `strawhits_esel`,
`calohits`, `crv_total_pes`, `ntracks`, ...). The calo window
parameters give `calohits_sel_mean`. Every group is optional: what a file
lacks is listed in `metadata.missing` and its metrics are -1, and it is an
error only if none is there. `data_files` combines several files; a quantity
missing from one of them is dropped for the set. It has no per-generated-event
normalization either: the `n_gen_events` histogram counts the generated events
behind the file, but the ntuple holds only the events that survived
production (622 of 1e6 in the Run1B example), so a per-gen-event rate would
mix occupancy with that filtering.

On the Run1B `CeEndpointMix1BB-KL` dataset, `occupancy_reco` (50 events of
`...001470_00000001.art`) gives about 779 straw hits, 276 panel ComboHits
(410 straws), 56 calo hits (46 on disk 0) and 5.5 clusters per event, and
`occupancy_ntuple` (622 events of `...001470_00000010.root`) gives
749 straw digis, 54 calo hits and 5.7 clusters, CRV and background
branches all zero.

## edep_occupancy and edep_occupancy_combine

How busy are the detectors in the pileup, and how busy is the busiest
channel? `edep_occupancy` runs EdepAna over the dts files of ONE pileup
component and reads the `EDepAna/occupancy/` histograms the module fills for
every StrawGasStep and CaloShowerStep (a `<name>_occ` step count and a
`<name>_edep` deposited energy per observable, plus "hit" histograms of steps
above the step energy threshold whose folded time is inside the hit window).
The job itself is `edep`'s: the same fcl, per-run step parameters and Offline
probe, so a step parameter means here what it means there. **It needs an
Offline whose EdepAna has the occupancy histograms with their hit windows**
(Offline PR #2097, merged 2026-11-03: the Musings released after it, or a work
area on Offline main since then); on any other, including a build of the PR
from before its last revision, it returns an error that says so.

**Hit windows.** Step times are folded like the digitizers' `microbunchTime`:
raw time plus `fold_time_offset_ns` (default -200 ns, the nominal proton bunch
time minus `TimeFromProtonsToDRMarker`), modulo the microbunch period, so the
folded times are in the event-window frame. A hit counts when it is above the
step energy threshold and its folded time is inside `trk_hit_time_min_ns` /
`trk_hit_time_max_ns` (default 250-1505 ns) or `calo_hit_time_min_ns` /
`calo_hit_time_max_ns` (250-1595 ns): the digitization windows (450-1705 and
450-1795 ns from the marker) minus 200 ns, as in Offline's
`Analyses/test/edep.fcl`. The raw-time step windows (`*_step_time_*_ns`) cut
only edep's tree and step counts, not the hit histograms. Plain `edep` sets
the windows to their defaults on an EdepAna that has them, since the module
requires them. `edep_occupancy_combine` refuses files made with different
windows, as for any step cut.

Per event becomes per microbunch and then a rate:

```
per microbunch = per event * events_per_microbunch
rate           = per microbunch / microbunch_ns     (kHz for hits, MeV/s for dose)
```

`events_per_microbunch` is the mean number of dts events of this component per
microbunch (POT per microbunch times the component's events per POT). It
defaults to 1, so without it every number is per event. At 1.58e7 POT per
microbunch (SimEfficiencies2 Sim_best v1_1, Run 1A) it is 92.78 for
EleBeamFlashCat, 173.25 for MuBeamFlashCat, 226.57 for MuStopPileupCat, 3746.4
for EarlyEleBeamFlashCat and 276.6 for EarlyMuBeamFlashCat. Run each component
with its own value and give it a `label`.

**Normalizing from the sample's generated events.** For a sample you made
yourself (a geometry scan, where the events per POT are what changes), give
`gen_events_per_pot` instead of `events_per_microbunch`: the generated events
per POT of the job that made the dts, i.e. the upstream stage's efficiency
(MuBeamCat or EleBeamCat events per POT for a flash sample resampled from
them, stopped muons per POT for a stop sample). Then

```
events_per_microbunch = n_events / (n_gen_events * prescale)
                        * gen_events_per_pot * pot_per_microbunch
```

`n_gen_events` is the sum of the input's subrun GenEventCounts (EdepAna's
summary; subruns with no events left still count). `pot_per_microbunch`
defaults to 1.58e7, the value behind the table above. `prescale` is 1 unless
`prescale_filter` names the producing job's prescale filter (the Early*
samples' `EarlyPrescaleFilter`, kept fraction 1/30 for MuBeam): GenEventCount
counts before the prescale, so a prescaled sample without it comes out low by
the prescale. The filter's fraction is read from the file by `count`'s
print_counts job, which runs first and refuses a file of another stream; run
`count` on a file to list its filters. The mode needs a full run (`max_events`
is refused: a job stopped inside a subrun has already added its whole
GenEventCount) and refuses `events_per_microbunch` set as well. The result
reports `n_gen_events` and `prescale` as metrics and the inputs in its
`normalization` metadata (also stored in `occupancy_per_microbunch.root`).
As a check, SimEfficiencies2 Sim_best v1_1 gives MuBeamCat 0.00213816 per POT
and MuBeamFlashCat 0.00512832 per MuBeamCat event, which at 1.58e7 POT is the
173.25 above.

**Dose needs different samples than occupancy.** The regular
`dts.mu2e.EleBeamFlashCat` and `MuBeamFlashCat` are time-filtered
(DetStepFilter keeps events with a step folded after 250 ns or before 10 ns),
so they miss the prompt flash. Their hit metrics are right, their `*_edep_*`
metrics are not. Dose needs the `Early*FlashCat` samples, which are
unfiltered and prescaled: their events per POT are the stage efficiencies
times the prescale (1000 / 30 / 20), which is why the values above differ.

**Metrics** (all also in `list_analyses`; `*_err` is the statistical error):

| group | metrics |
|---|---|
| totals per microbunch | `trk_steps_per_ub`, `trk_edep_mev_per_ub`, `trk_hits_per_ub`, and `calo_*` likewise (a hit is a step above threshold and in the folded time window; tracker edep is StrawGasStep `ionizingEdep`, calo is `energyDepG4`, the true deposit) |
| tracker straw | `trk_peak_straw_hit_rate_khz` and the straw it is (`trk_peak_straw_plane/panel/straw`), `trk_mean_straw_hit_rate_khz` (over all 20736), `trk_peak_straw_edep_rate_mev_per_s` |
| tracker row | `trk_peak_row_hit_rate_khz` (+ `plane`, `straw`, `radius_mm`), `trk_peak_row_edep_rate_mev_per_s` |
| tracker region | `trk_peak_region_hit_rate_khz` (+ `plane`, the region's first, and `radius_mm`, its mean straw radius), `trk_peak_region_edep_rate_mev_per_s`, and the region size `trk_region_planes`, `trk_region_straws` |
| calorimeter crystal | `calo_peak_crystal_hit_rate_khz` (+ `id`, `disk`), `calo_peak_crystal_edep_rate_mev_per_s` |
| calorimeter radial | `calo_disk{0,1}_peak_radial_hit_rate_khz` (+ `hit_r_mm`), `calo_disk{0,1}_peak_radial_edep_rate_mev_per_s` (+ `edep_r_mm`), per crystal |

The peak channel of the dose (where the edep peak is) can differ from the hit
peak; it is in the result's `peak_channels` metadata.

**Averaging over phi.** The peak of ~20000 straws or ~1350 crystals with few
counts each is biased high and noisy, so the phi-averaged peaks are the ones to
quote for a trend. A tracker **row** is one plane and one straw number in all
six panels: panels are rotated copies, so those straws sit at the same radius
(r = 380 + 3.125 x straw mm in every plane, checked on `geom_common.txt`;
panel faces differ only in z, by 13.9 mm), and the row rate is their mean. The
calorimeter has no z structure inside a crystal, so its average is radial: per
disk, in 35 mm bins of the **crystal-centre** radius (385-665 mm, so every bin
holds crystals), divided by the crystals in the bin (EdepAna fills
`calo_disk<d>_ncrystals_r` once from the geometry).

**Coarse tracker regions.** A row is still a peak over ~3500 noisy bins,
so at low statistics it is biased high and noisy: a geometry scan with a few
tens of microbunches' worth of each component puts only tens of hits in the
busiest row. The busiest *region* averages more straws: `region_planes`
consecutive planes x `region_straws` consecutive straw numbers over all six
panels (both analyses take them; defaults 12 and 8, i.e. a third of the
tracker and 25 mm in radius). Each must divide 36 / 96, so the regions tile
the tracker; anything else is refused. 1 x 1 is the row, 36 x 96 the mean
straw. On the Run 1A totals below the 12 x 8 region peaks at 26.18 kHz
(planes 0-11, r = 380-402 mm; MuStopPileup 65%, MuBeamFlash 28%,
EleBeamFlash 7%) against 31.67 kHz for the row: the region measures the hot
area's mean rate, not its hottest row. Toys drawn from those maps at ~8 /
15 / 53 microbunches of EleBeamFlash / MuBeamFlash / MuStopPileup put the
row at +100-220% bias and 20-40% spread, the 12 x 8 region at 0-2% and 4-6%
(the range covers 1-3 hits per independent cluster).

**Uncertainties** are the square root of the summed squared weights of the
bins, scaled to the microbunch. They treat steps as independent. The steps of
one event are correlated, so they underestimate the true error.

**Artifacts** (`files`): EdepAna's own file, `occupancy_per_microbunch.root`
(the scaled histograms, with variances, and a JSON of the settings), and four
PNGs: `occupancy_trk_row_hit_rate.png` (plane vs straw radius),
`occupancy_calo_radial_rate.png`, `occupancy_folded_time.png`,
`occupancy_rz.png` (per-microbunch r vs z, occupancy and dose).

`edep_occupancy_combine` adds components. The busiest channel of the sum is
not the sum of the components' busiest channels, so it adds the per-channel
histograms of each component's `occupancy_per_microbunch.root` (already scaled
to a microbunch, so it needs no per-file factors), and reports the same
metrics, plus `n_components`, for the total. The result's `components`
metadata gives, per component, its totals, its rate in the channel where the
SUM peaks, and its share there, for the straw, row, crystal and radial peaks.
Its own output, `occupancy_total_per_microbunch.root`, can be combined again.
Files made with different step cuts or microbunch periods are refused.

The numbers below predate the hit windows: they were made with an earlier
revision of PR #2097 (raw time folded, no offset, hits at folded time >= 500
ns). The windows count more hits (on 20000 MuStopPileupCat events, 23702
tracker and 14582 calorimeter hits against 22098 and 13169); dose has no time
cut and is unchanged.

On Run 1A MDC2025ac dts (EleBeamFlashCat 795k events, MuBeamFlashCat 2.05M,
MuStopPileupCat 2.24M, all events, regular samples, defaults) the total is
829.6 tracker steps and 350.2 hits per microbunch, a peak straw of 40.46 +- 1.5
kHz (unique straw 2784: plane 4, panel 5, straw 0; MuStopPileup 21.5, MuBeamFlash
15.8, EleBeamFlash 3.2), a mean straw of 9.96 kHz, a peak row of 31.7 +- 0.6 kHz
(plane 2, straw 0, r = 380 mm), a peak crystal (hit rate) of 392 kHz (crystal 2,
disk 0 inner ring) and radial peaks of 256 kHz (disk 0) and 154 kHz (disk 1) per
crystal at r = 402 mm. **Statistics matter for the peak straw**: the same
analysis on the first 300k events of each gives 55 kHz, because the maximum of
20736 noisy straws is biased high. The phi-averaged row (34.5 kHz at 300k) is
less affected, the radial calo peaks hardly at all; use the row and radial
numbers, or many events, for the peak.

```python
for name, per_ub in (("MuStopPileupCat", 226.57), ("MuBeamFlashCat", 173.25),
                     ("EleBeamFlashCat", 92.78)):
    run_analysis(analysis="edep_occupancy", dataset=f"dts.mu2e.{name}.MDC2025ac.art",
                 output_dir=f"/scratch/occ/{name}", max_files=3,
                 parameters={"events_per_microbunch": per_ub, "label": name})
run_analysis(analysis="edep_occupancy_combine", output_dir="/scratch/occ/total",
             data_files=[f"/scratch/occ/{n}/occupancy_per_microbunch.root"
                         for n in ("MuStopPileupCat", "MuBeamFlashCat", "EleBeamFlashCat")])
```

## total_edep_per_pot

The dose from the three beam-related sources, per POT. Each source is
simulated from its own sample and `edep` reports it per generated event: a
resampled beam electron (early electron-beam flash), a resampled MuBeamCat
event (early muon-beam flash, unprescaled), or a muon stop (MuStopPileup on
the target stops). This puts them on one footing and adds them:

```
per POT = ebeam / pot_per_ebeam_event      (default 11.5367: Run1Baa EleBeamCat, 25.0M POT / 2.17M electrons)
        + mubeam * mubeam_events_per_pot   (default 0.01278168: muon_stop_rate's upstream_eff)
        + mustop * stops_per_pot           (muon_stop_rate on the same geometry)
```

Pass the same detector's deposition (`avg_trk_edep_per_gen_event_mev`, or
the calo one) for all three. It reports `total_edep_per_pot_mev`, each
source's `*_edep_per_pot_mev` and `*_fraction`. A workflow chains it by
passing the earlier metrics as its parameters; Mu2eBO's
`foilsflash_col5bf_ax` uses the tracker total as its dose objective.

## Adding an analysis

1. Write `tools/analyses/<name>.py` with a `run(context) -> RunOutcome` and a
   `SPEC`. For a mu2e job, hand `run_mu2e_job` your fcl and parse its stdout:

```python
def run(context: RunContext) -> RunOutcome:
    outcome = run_mu2e_job(fcl=FCL, input_paths=context.input_paths,
                           outdir=context.outdir, timeout_s=context.timeout_s,
                           single=len(context.input_paths) == 1
                                  and not context.wants_file_list,
                           max_events=context.max_events)
    if outcome.failed:
        return RunOutcome(error=f"mu2e exited {outcome.returncode}",
                          log_path=outcome.log_path)
    return RunOutcome(metrics=parse_stops_summary(outcome.stdout),
                      files=outcome.written_root_files, log_path=outcome.log_path)

SPEC = AnalysisSpec(
    name="stops",
    input_kind="art_files",
    fcl=FCL_DIR / "stops.fcl",          # i.e. fcl/stops.fcl in this repo
    description="Muon stops per POT.",
    metrics=("n_stops", "stops_per_pot"),
    units={"stops_per_pot": "stops / POT"},
    parameters=(ParamSpec(name="pot_per_event", description="...",
                          default=1.6e7, minimum=0.0),),
    run=run, summarize=lambda m: f"{m['n_stops']:g} stops",
    input_hint="art file(s) with ...",
)
```

   For a ROOT-file analysis use `input_kind="root_file"`, name the analysis
   that produces the input in `produced_by`, read `context.input_path`, and
   leave `fcl` unset — `approx_ce_sensitivity.py` is the worked example.

2. Add `"stops"` to `_ANALYSIS_MODULES` in `tools/registry.py`.
3. Extend `tests/test_tools.py` (a stdout sample in `SAMPLE_STDOUT` for an
   `art_files` analysis; direct tests of the computation for a `root_file` one).

That's it — the `analysis` enum, `list_analyses`, and the registry tests pick
it up. Step 3 is not optional in practice: the registry tests loop over every
analysis and fail until each one is covered.

Physics knobs go in `parameters` as `ParamSpec`s (validated, with defaults and
ranges, and reported by `list_analyses`) rather than into the tool signature,
which stays the same however many analyses exist.

## Environment

No installs needed on the mu2e machines — the `ana` python already has the
`mcp` SDK:

```bash
source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh
pyenv ana            # Python 3.12 with mcp + pydantic
```

The server sets up mu2e **itself**, once per job, in a fresh bash subprocess,
so it does not care whether the shell that launched it had the Offline
environment. Where that Offline comes from is one setting, fixed when the
server starts — `tools/mu2e_env.py` is the only place that knows how:

| flag | environment variable | what a job runs |
|---|---|---|
| `--work-area <dir>` | `MU2E_WORK_AREA` | `cd <dir> && muse setup` |
| `--musing 'SimJob MDC2025ay'` | `MU2E_MUSING` | `muse setup SimJob MDC2025ay` |
| `--code-tarball <file>` | `MU2E_CODE_TARBALL` | unpack it, then `muse setup` in the tree |

```bash
python3 -m analysis_mcp_server --transport stdio \
    --work-area /exp/mu2e/app/users/mmackenz/mu2eopt
python3 -m analysis_mcp_server --transport stdio --musing 'SimJob MDC2025ay'
python3 -m analysis_mcp_server --transport stdio --code-tarball ~/code.tar
```

The flags are mutually exclusive; with none of them (and no environment
variable) the server falls back to `DEFAULT_WORK_AREA` in `tools/mu2e_env.py`.
A work area that is not a directory, a tarball that is not a file, or a Musing
without a version is a startup error naming itself, not a failure inside the
first job. `list_analyses` reports the environment in use, and every mu2e
result carries it in `metadata.environment`, so a number can be traced to the
code that produced it.

A tarball is unpacked once — into `<output_dir>/code` by default, so runs stay
self-contained, or into `--code-dir <dir>` to share one unpacking between
them. A `<dir>.unpacked` marker beside it means later jobs reuse it rather
than unpacking again. `muse setup` runs in the unpacked root, or in its single
top-level directory if that is all the tarball holds; `--code-subdir` says so
explicitly when it holds something else.

### Which analyses a given environment can run

The analyses here ship their fcl with the server, in `fcl/` (`FCL_DIR` in
`tools/spec.py`), and name it by absolute path — the same file whichever
environment is configured, checked before the job starts and reported by
`list_analyses` as `fcl_exists`. Its `#include`s (`Offline/...`,
`Production/...`) are resolved by art on `FHICL_FILE_PATH`.

An analysis may instead name its fcl **relative** to the configured code. For
a work area or an unpacked tarball that is a path on disk and is checked the
same way; a Musing has no directory of ours to look in, so the relative path
goes to `mu2e`, art resolves it on `FHICL_FILE_PATH`, `fcl_exists` comes back
`null`, and a fcl that is not there fails in the job with art's own
`Can't find file "..."`, which the result carries in `metadata.stdout_tail`.

> **What the analyses here need from the environment**: `EdepAna` is in
> Offline (`Offline/Analyses/src/EdepAna_module.cc`) from v13_39_00, so any
> Musing built on it — `SimJob MDC2025ay` and later — or a work area backed by
> one runs `edep` as is, without the step counts: those need an EdepAna with
> Offline PR #2067 (merged 2026-10-27), and `SimJob MDC2025ay` predates it.
> With an older Offline, art stops with `Library
> specification "EdepAna" does not correspond to any library`, and the result
> carries it in `metadata.stdout_tail`.

> `occupancy_digi` and `occupancy_reco` need `OccupancyAna`, which is in Offline
> only after PR #2070 (merged 2026-10-28, in no Musing release yet). On an
> Offline without it the job fails with the same `Library specification
> "OccupancyAna" does not correspond to any library`, and the result says that
> it needs the PR. `occupancy_ntuple` runs no job and works anywhere.

## Test

```bash
python3 tests/test_tools.py
```

421 tests, none of which start a mu2e job. Only one reaches SAM:
`test_fullsim_measures_cosmics_on_the_cosmic_mix`, which needs SAM to
list the cosmic mix (and expects it refused for storing no livetime); it
skips only when SAM or metacat cannot be reached or the files are not on
disk or staged, and any other failure fails it;
the others use fakes (the catalog tests) or pass the numbers SAM would give. (The `ana` env has no pytest, so
these are bare asserts.)

## Run the server

**stdio** — the client spawns the server; nothing to start by hand:

```bash
python3 -m analysis_mcp_server --transport stdio
```

**Streamable HTTP** — the server is a visible process with a URL:

```bash
python3 -m analysis_mcp_server --transport streamable-http --port 8000
```

Clients connect to `http://127.0.0.1:8000/mcp`. Stop it with **Ctrl+C**
(Ctrl+Z only suspends it and keeps the port; just start again — a leftover
`analysis_mcp_server` holding the port is cleared automatically).

## A worked example

`examples/simple_client.py` is a small MCP client that does what an agent
would: start the server, list the tools, `list_analyses`, run `edep` over an
art file you name, optionally run `muon_stop_rate` over a target-stop file,
then feed the `nts.*.root` `edep` wrote to `approx_ce_sensitivity`.

```bash
source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh
pyenv ana 2.7.0

# the client starts the server itself over stdio
python3 examples/simple_client.py ../dts.mmackenz.CeEndpoint.<...>.art
```

A quick check that skips the full job (and so the chained sensitivity, whose
per-gen-event normalization `--max-events` invalidates):

```bash
python3 examples/simple_client.py path/to/some.art --max-events 200 --no-chain
```

Against a server you started by hand, same code over HTTP:

```bash
python3 -m analysis_mcp_server --transport streamable-http --port 8000 &
python3 examples/simple_client.py path/to/some.art --url http://127.0.0.1:8000/mcp
```

The input path may be relative or use `~`; the client resolves it, since the
tool itself takes only absolute paths (the job runs in `output_dir`, not in
your shell's directory).

`muon_stop_rate` needs an input of its own, so it runs only when you name
one:

```bash
python3 examples/simple_client.py path/to/a/CeEndpoint/dts.art \
    --stops-file ../sim.mmackenz.TargetStops.<...>.art
```

That run passes `upstream_eff` (`--upstream-eff`, default 0.012) and leaves
`prescale_filter` out, so the server's default target-stop label applies;
`--prescale-filter PolyStopPrescaleFilter` overrides it, for a poly-stop file.

`stop_materials` works the same way, over the ntuple of a job that ran the
stop finders. It needs `--n-gen-events`, the generated events that file is
equivalent to. The art file is optional, so leave it out and nothing but
`stop_materials` runs (no mu2e job):

```bash
python3 examples/simple_client.py \
    --stopmat-file ../nts.mmackenz.mubeam.Run1Bak_local0818120248.001800_00000000.root \
    --n-gen-events 1e5
```

`--stopmat-file` takes several paths too (a shell glob works), combined into
one table; `--n-gen-events` is then their total. `--stop-module
PolyMuonFinder` (or `IPAMuonFinder`) reads another finder's histogram; left
out, the server's default `TargetMuonFinder` applies.

Other flags: `--output-dir` (defaults to `output/example`), `--sig-eff`
(handed to `approx_ce_sensitivity`), `--timeout-s`. There is no default input
file: `edep` runs over any art file with the right products, while
`approx_ce_sensitivity` only means anything for a CE signal sample.

The trigger analyses run only with `--trigger` (`--batch-mode 2BB` for the
two-batch duty factor in the rate; the timing prints the module table). Rate and timing then run
over the server's default pileup sample (or `--trigger-pileup-file`), and the
efficiency over `--trigger-signal-file` when given. The default
`--trigger-paths` are `cpr_TrkDe_80m70p` and `apr_TrkDe_80m70p`. The menu's
TPR (`tpr_`) and MPR (`mpr_`) paths are left out of the defaults and the
tests: they are not meant for the real trigger.

```bash
python3 examples/simple_client.py --trigger --max-events 1000 \
    --trigger-signal-file /pnfs/.../dig.mu2e.CeEndpointOnSpill.<...>.art \
    [--trigger-paths 'apr_TrkDe_80m70p, cpr_TrkDe_80m70p:10, calo_photon:10']
```

The trigger efficiency from EventNtuples needs no mu2e job and runs on its
own with `--trigger-ntuple` (one file or several). It reads the decisions
already in the ntuple's `trig_<path>` branches for `--trigger-paths`, minus
their prescales, over events with a track passing the server's default
selection or `--ntuple-selection`:

```bash
python3 examples/simple_client.py \
    --trigger-ntuple /pnfs/mu2e/tape/phy-nts/nts/mu2e/CeMLeadingLogMix1BB/MDC2025au_best_v1_1-001/root/a8/50/nts.mu2e.CeMLeadingLogMix1BB.MDC2025au_best_v1_1-001.001430_00000000.root \
    [--ntuple-selection 'status == 1 and pdg == 11 and downstream and 100 < p_front < 110']
```

On that file the defaults give 0.968: 6951 of 7178 selected events pass apr
or cpr `TrkDe_80m70p`.

## Use it from a client

**Claude Code** — the checked-in `.mcp.json` already wires it up, work area
and all; or:

```bash
claude mcp add mu2e-analysis -- python3 -m analysis_mcp_server \
    --transport stdio --work-area /exp/mu2e/app/users/mmackenz/mu2eopt
```

**`multiagent-client-demo`** (`../multiagent-client-demo`), stdio — the
client spawns the server:

```python
CONFIG = {
    "mu2e-analysis": {
        "transport": "stdio",
        "command": "python3",
        "args": ["-m", "analysis_mcp_server"],
        "cwd": "/path/to/analysis-mcp",
    }
}
tools = await load_tools(CONFIG)
```

or over HTTP, against a server started as above:

```python
CONFIG = {"mu2e-analysis": {"transport": "streamable_http",
                            "url": "http://127.0.0.1:8000/mcp"}}
```

(Note the spelling: the adapter config says `streamable_http`, the server CLI
says `--transport streamable-http`.)

A task for the agent, once connected:

```
List the available analyses, then evaluate the average energy deposition in
the detectors for
/exp/mu2e/app/users/mmackenz/mu2eopt/dts.mmackenz.EarlyMuBeamFlash.Run1Bak_local0818120248.001800_00000000.art
writing outputs to /exp/mu2e/data/users/mmackenz/localtest/agent-output.
Report the average calo and tracker Edep per event and per generated event.
```

Chaining `edep` into the sensitivity, which is what `produced_by` is for:

```
Run the edep analysis on <a CE signal art file>, then feed the nts.*.root it
produces to approx_ce_sensitivity with sig_eff = 0.1, and tell me the best
momentum window and its S/sqrt(B).
```
