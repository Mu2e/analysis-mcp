"""Trigger efficiency: the fraction of signal events the trigger keeps.

Runs the requested trigger paths, with their prescales, over a signal art file
(trigger.py has the job). By default a signal event counts as triggered only
if a path fired *on the simulated primary particle*: the job also runs
ArtAnalysis's TriggerMCMatch, which writes, per event and path, how many of
the straw hits (or how much of the calo cluster energy) of the objects the
path accepted came from the primary's SimParticle. A path that fired on
something else in the event (pileup, a delta ray not from the primary) does
not count. `require_signal_match=False` is the older event-level count, any
firing from art's TrigReport.

The decision rule is the tree contract (documented in TriggerMCMatch, and
README.md here); this module holds it in `signal_fired`.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..spec import AnalysisSpec, ParamSpec, RunContext, RunOutcome
from .trigger import (FCL, MC_MATCH_FILE, MC_MATCH_TREE, MCMatchConfig, TrigReport,
                      TriggerError, TriggerRun, binomial,
                      per_path_fractions, run_trigger_job, trigger_job_params)

METRICS = ("n_events", "n_triggered", "efficiency", "efficiency_err",
           "n_triggered_any", "efficiency_any", "efficiency_any_err",
           "n_input_events")

# Defaults for MDC2025 dig files, where the digitization's MC truth is the
# compressed one. A base_fcl that re-digitizes makes its own StrawDigiMCs
# ("makeSD"), which the caller must then name.
DEFAULT_PRIMARY_TAG = "compressDigiMCs"
DEFAULT_STRAW_DIGI_MC_TAG = "compressDigiMCs"
DEFAULT_CALO_SHOWER_SIM_TAG = "compressDigiMCs"

# Object types in the tree's obj_<path> branch.
OBJECT_TYPES = {0: "none", 1: "KalSeed", 2: "HelixSeed", 3: "CosmicTrackSeed",
                4: "CaloCluster", 5: "CaloTrigSeed", 6: "TimeCluster"}
TRACK_TYPES = (1, 2, 3)
CALO_TYPE = 4
UNMATCHABLE_TYPES = (0, 5, 6)      # no straw hits or calo energy to match

# endJob: events, straw hits matched, hits whose index pointed at the wrong StrawId
_SUMMARY_LINE = re.compile(
    r"TriggerMCMatch summary: events (\d+) hits (\d+) index_mismatches (\d+)")
MISMATCH_WARN_FRACTION = 0.01

_SELECTION_ENTRY = re.compile(r"^[A-Za-z][A-Za-z0-9_]*:[A-Za-z][A-Za-z0-9_]*$")

EVENT_BRANCHES = ("nprim", "prim_nsh", "prim_nsh_fam", "prim_calo_e",
                  "prim_calo_e_fam")
# a debug branch of newer analyzers: read when present, never required
OPTIONAL_PATH_BRANCHES = ("best_pdg",)
PATH_BRANCHES = ("trig", "obj", "nobj", "nhit", "nprim", "nfam", "ecl",
                 "eprim", "efam")


class MatchError(ValueError):
    """The match tree cannot be used, worded for the caller."""


def efficiency_metrics(report: TrigReport) -> dict[str, float]:
    """The event-level efficiency from the job's TrigReport (no matching).

    Any firing is the only count there is, so the `_any` metrics repeat it.
    """
    efficiency, err = binomial(report.n_passed, report.n_events)
    return {"n_events": float(report.n_events),
            "n_triggered": float(report.n_passed),
            "efficiency": efficiency, "efficiency_err": err,
            "n_triggered_any": float(report.n_passed),
            "efficiency_any": efficiency, "efficiency_any_err": err,
            "n_input_events": float(report.n_events)}


# --- the request --------------------------------------------------------------

def parse_denominator_paths(text: str) -> list[str]:
    """'Digitize:TriggerableLHPath|Digitize:Other' -> ['Digitize:TriggerableLHPath', ...]."""
    entries = [e.strip() for e in text.split("|") if e.strip()]
    for entry in entries:
        if not _SELECTION_ENTRY.match(entry):
            raise TriggerError(
                f"denominator_paths entry '{entry}' must be 'Process:Path' "
                "(e.g. 'Digitize:TriggerableLHPath'), entries separated by '|'")
    names = [e.split(":")[1] for e in entries]
    if len(set(names)) != len(names):
        raise TriggerError("denominator_paths lists the same path name twice; "
                           "the tree keeps one flag per path name")
    return entries


def _flag(params: dict, name: str) -> bool:
    value = params[name]
    if value not in (0, 1):
        raise TriggerError(f"{name} must be 0 or 1, got {value:g}")
    return bool(value)


# --- the decision -------------------------------------------------------------

def read_match_tree(path: Path, paths: list[str], selections: list[str]
                    ) -> dict[str, np.ndarray]:
    """The tree's branches for the requested paths, as numpy arrays by name."""
    import uproot
    wanted = list(EVENT_BRANCHES)
    wanted += [f"{b}_{p}" for p in paths for b in PATH_BRANCHES]
    wanted += [f"sel_{s.split(':')[1]}" for s in selections]
    try:
        with uproot.open(path) as f:
            if MC_MATCH_TREE not in f:
                raise MatchError(f"{path.name} has no {MC_MATCH_TREE}")
            tree = f[MC_MATCH_TREE]
            have = set(tree.keys())
            missing = [b for b in wanted if b not in have]
            if missing:
                raise MatchError(
                    f"{MC_MATCH_TREE} lacks branch(es) {', '.join(missing)}: a "
                    "TriggerMCMatch older or newer than this server expects, or "
                    "a denominator path it did not record")
            wanted += [f"{b}_{p}" for p in paths for b in OPTIONAL_PATH_BRANCHES
                       if f"{b}_{p}" in have]
            return {b: np.asarray(a) for b, a in tree.arrays(wanted, library="np").items()}
    except MatchError:
        raise
    except Exception as exc:        # unreadable or truncated file
        raise MatchError(f"cannot read {path}: {exc}") from exc


def signal_fired(data: dict[str, np.ndarray], path: str, *, min_hit_fraction: float,
                 min_calo_energy_fraction: float, include_descendants: bool
                 ) -> np.ndarray:
    """Per event: the path accepted it and what it accepted is signal.

    Tracks (KalSeed, HelixSeed, CosmicTrackSeed): at least `min_hit_fraction`
    of the best object's straw hits are the primary's (plus its descendants'
    with `include_descendants`). A calo cluster: at least
    `min_calo_energy_fraction` of its reco energy is the primary's (or
    family's) CaloShowerSim energy. TimeClusters, CaloTrigSeeds and paths
    with no TriggerInfo cannot be matched and never count.
    """
    trig = data[f"trig_{path}"].astype(bool)
    obj = data[f"obj_{path}"]
    nhit = data[f"nhit_{path}"].astype(np.float64)
    n_sig = data[f"nfam_{path}" if include_descendants else f"nprim_{path}"
                 ].astype(np.float64)
    ecl = data[f"ecl_{path}"].astype(np.float64)
    e_sig = data[f"efam_{path}" if include_descendants else f"eprim_{path}"
                 ].astype(np.float64)
    safe_nhit = np.where(nhit > 0, nhit, 1.0)
    safe_ecl = np.where(ecl > 0, ecl, 1.0)
    track = (np.isin(obj, TRACK_TYPES) & (nhit > 0)
             & (n_sig / safe_nhit >= min_hit_fraction))
    calo = ((obj == CALO_TYPE) & (ecl > 0)
            & (e_sig / safe_ecl >= min_calo_energy_fraction))
    return trig & (track | calo)


def _histogram(values: np.ndarray) -> dict[str, int]:
    """{pdg code: count}, most frequent first (0 = no straw-hit object)."""
    codes, counts = np.unique(values, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    return {str(int(codes[i])): int(counts[i]) for i in order}


def match_efficiency(data: dict[str, np.ndarray], paths: list[tuple[str, int]],
                     selections: list[str], *, min_primary_straw_hits: int,
                     min_hit_fraction: float, min_calo_energy_fraction: float,
                     include_descendants: bool
                     ) -> tuple[dict[str, float], dict[str, dict]]:
    """The metrics and per-path table over the denominator events."""
    n_input = len(data["prim_nsh"])
    in_denominator = data["prim_nsh"] >= min_primary_straw_hits
    if selections:
        chosen = np.zeros(n_input, dtype=bool)
        for entry in selections:
            chosen |= data[f"sel_{entry.split(':')[1]}"].astype(bool)
        in_denominator &= chosen
    n_den = int(in_denominator.sum())
    any_fired = np.zeros(n_input, dtype=bool)
    sig_fired = np.zeros(n_input, dtype=bool)
    table: dict[str, dict] = {}
    for name, prescale in paths:
        trig = data[f"trig_{name}"].astype(bool) & in_denominator
        sig = signal_fired(
            data, name, min_hit_fraction=min_hit_fraction,
            min_calo_energy_fraction=min_calo_energy_fraction,
            include_descendants=include_descendants) & in_denominator
        any_fired |= trig
        sig_fired |= sig
        obj = data[f"obj_{name}"][trig]
        eff, eff_err = binomial(int(sig.sum()), n_den)
        eff_any, eff_any_err = binomial(int(trig.sum()), n_den)
        pdg_counts = {}
        if f"best_pdg_{name}" in data:
            pdg = data[f"best_pdg_{name}"]
            pdg_counts = {
                "best_pdg_counts": {
                    "signal": _histogram(pdg[sig]), "passing": _histogram(pdg[trig])}}
        table[name] = {
            "prescale": prescale,
            "passed": int(trig.sum()), "passed_signal": int(sig.sum()),
            "efficiency": eff, "efficiency_err": eff_err,
            "efficiency_any": eff_any, "efficiency_any_err": eff_any_err,
            "object_types": {label: int((obj == code).sum())
                             for code, label in OBJECT_TYPES.items()
                             if (obj == code).any()},
            "unmatchable": int(np.isin(obj, UNMATCHABLE_TYPES).sum()),
            **pdg_counts,
        }
    eff, eff_err = binomial(int(sig_fired.sum()), n_den)
    eff_any, eff_any_err = binomial(int(any_fired.sum()), n_den)
    metrics = {"n_events": float(n_den), "n_triggered": float(sig_fired.sum()),
               "efficiency": eff, "efficiency_err": eff_err,
               "n_triggered_any": float(any_fired.sum()),
               "efficiency_any": eff_any, "efficiency_any_err": eff_any_err,
               "n_input_events": float(n_input)}
    return metrics, table


def cross_check(data: dict[str, np.ndarray], report: TrigReport,
                paths: list[tuple[str, int]]) -> str | None:
    """A message if the tree and art's TrigReport disagree, else None.

    Summed over every tree entry (not the denominator), each path's flags
    must equal its TrigReport pass count, and there must be one entry per
    event; otherwise the tree is not from this job (or events were lost).
    """
    n_tree = len(data["prim_nsh"])
    if n_tree != report.n_events:
        return (f"the match tree has {n_tree} entries but the job processed "
                f"{report.n_events} events")
    for name, _ in paths:
        n_flag = int(data[f"trig_{name}"].astype(bool).sum())
        if n_flag != report.paths[name].passed:
            return (f"the match tree flags {n_flag} events for {name} but "
                    f"TrigReport counts {report.paths[name].passed} passes")
    return None


def parse_match_summary(stdout: str) -> dict[str, float] | None:
    """The analyzer's endJob line, or None if it did not print one."""
    found = _SUMMARY_LINE.search(stdout)
    if found is None:
        return None
    events, hits, mismatches = map(int, found.groups())
    return {"events": events, "hits": hits, "index_mismatches": mismatches,
            "index_mismatch_fraction": mismatches / hits if hits else 0.0}


# --- running it ---------------------------------------------------------------

def run(context: RunContext) -> RunOutcome:
    """Run the trigger over the signal file(s) and count what it kept."""
    params = context.params
    try:
        match = _flag(params, "require_signal_match")
        selections = parse_denominator_paths(str(params["denominator_paths"]))
        min_prim = int(params["min_primary_straw_hits"])
        descendants = _flag(params, "include_descendants")
        config = None
        if match:
            config = MCMatchConfig(
                primary_particle_tag=str(params["primary_particle_tag"]),
                straw_digi_mc_tag=str(params["straw_digi_mc_tag"]),
                calo_shower_sim_tag=str(params["calo_shower_sim_tag"]),
                selection_paths=tuple(selections))
        elif selections or min_prim > 0:
            raise TriggerError(
                "denominator_paths and min_primary_straw_hits need the truth "
                "tree: leave require_signal_match at 1, or drop them for the "
                "event-level count")
    except TriggerError as exc:
        return RunOutcome(error=str(exc))

    result = run_trigger_job(context, mc_match=config)
    if not isinstance(result, TriggerRun):
        return result
    paths = per_path_fractions(result)
    for counts in paths.values():
        counts["efficiency"] = counts.pop("fraction")
        counts["efficiency_err"] = counts.pop("fraction_err")
        counts["efficiency_any"] = counts["efficiency"]
        counts["efficiency_any_err"] = counts["efficiency_err"]
    extra = {**result.extra, "paths": paths, "signal_match": match}
    if not match:
        return RunOutcome(metrics=efficiency_metrics(result.report),
                          log_path=result.job.log_path, extra=extra)

    summary = parse_match_summary(result.job.stdout)
    if summary is not None:
        extra["match_summary"] = summary
        if summary["index_mismatch_fraction"] > MISMATCH_WARN_FRACTION:
            extra["warning"] = (
                f"{summary['index_mismatches']} of {summary['hits']} straw hits "
                "pointed at a StrawDigiMC of a different straw: the matching is "
                "unreliable. straw_digi_mc_tag probably names the wrong "
                "collection (a re-digitizing base_fcl makes its own, 'makeSD')")
    tree_file = context.outdir / MC_MATCH_FILE
    if not tree_file.exists():
        extra["stdout_tail"] = result.job.stdout_tail()
        return RunOutcome(log_path=result.job.log_path, extra=extra,
                          error=f"the job wrote no {MC_MATCH_FILE}")
    try:
        data = read_match_tree(tree_file, [n for n, _ in result.paths], selections)
    except MatchError as exc:
        return RunOutcome(log_path=result.job.log_path, extra=extra, error=str(exc))
    problem = cross_check(data, result.report, result.paths)
    if problem:
        return RunOutcome(
            log_path=result.job.log_path, extra=extra,
            error=f"{problem}: the tree and the job disagree, so the signal "
                  "matching cannot be trusted")
    metrics, table = match_efficiency(
        data, result.paths, selections, min_primary_straw_hits=min_prim,
        min_hit_fraction=float(params["min_hit_fraction"]),
        min_calo_energy_fraction=float(params["min_calo_energy_fraction"]),
        include_descendants=descendants)
    for name, row in table.items():
        row["errors"] = paths[name]["errors"]
        row["passed_all_events"] = paths[name]["passed"]
    extra["paths"] = table
    extra["match_tree"] = str(tree_file)
    if metrics["n_events"] == 0:
        extra["warning"] = ("no event is in the denominator: check "
                            "denominator_paths and min_primary_straw_hits")
    return RunOutcome(metrics=metrics, log_path=result.job.log_path, extra=extra)


def summarize(metrics: dict[str, float]) -> str:
    text = (f"trigger efficiency {metrics['efficiency']:.4g} "
            f"+- {metrics['efficiency_err']:.2g} "
            f"({metrics['n_triggered']:g} of {metrics['n_events']:g} events")
    if metrics["n_triggered_any"] != metrics["n_triggered"]:
        text += (f"; {metrics['n_triggered_any']:g} fired on anything, "
                 f"efficiency_any {metrics['efficiency_any']:.4g}")
    return text + "); per-path efficiencies in metadata.paths."


def match_params() -> tuple[ParamSpec, ...]:
    """The knobs of the signal matching."""
    return (
        ParamSpec(
            name="require_signal_match",
            description=(
                "1 (default): an event is triggered only if a requested path "
                "accepted it on the simulated primary particle (needs "
                "ArtAnalysis's TriggerMCMatch in the environment). 0: the "
                "older event-level count, any path firing on anything in the "
                "event, from art's TrigReport; then efficiency equals "
                "efficiency_any."),
            default=1, minimum=0, maximum=1),
        ParamSpec(
            name="min_hit_fraction",
            description=(
                "Track-seeded paths (KalSeed, HelixSeed, CosmicTrackSeed): the "
                "fraction of the accepted track's straw hits that must come "
                "from the primary particle for the event to count as signal-"
                "triggered. Default 0.5."),
            default=0.5, minimum=0, maximum=1),
        ParamSpec(
            name="min_calo_energy_fraction",
            description=(
                "Calo-cluster paths: the fraction of the accepted cluster's "
                "energy that must be the primary's simulated deposit. "
                "Default 0.5."),
            default=0.5, minimum=0, maximum=1),
        ParamSpec(
            name="include_descendants",
            description=(
                "1 (default): hits and energy from the primary's descendants "
                "(delta rays, showers, decays) count as the primary's. The "
                "default is 1 because in MDC2025 cosmic samples the primary "
                "particle never has straw hits (every hit is on a "
                "descendant), so counting the primary alone would match "
                "nothing. 0: only the primary itself."),
            default=1, minimum=0, maximum=1),
        ParamSpec(
            name="denominator_paths",
            description=(
                "Which events the efficiency is relative to. Empty (default): "
                "every event. Otherwise earlier-process paths, 'Process:Path' "
                "entries separated by '|', OR'ed, e.g. "
                "'Digitize:TriggerableLHPath': only events they accepted."),
            default="", kind="text", allow_empty=True),
        ParamSpec(
            name="min_primary_straw_hits",
            description=(
                "The denominator also requires at least this many straw hits "
                "from the primary particle (prim_nsh). Default 0 (no "
                "requirement)."),
            default=0, minimum=0),
        ParamSpec(
            name="primary_particle_tag",
            description=(
                "InputTag of the primary SimParticles in the input. Default "
                f"'{DEFAULT_PRIMARY_TAG}' (MDC2025 dig files)."),
            default=DEFAULT_PRIMARY_TAG, kind="text"),
        ParamSpec(
            name="straw_digi_mc_tag",
            description=(
                "InputTag of the StrawDigiMCs the trigger's straw hits point "
                f"into. Default '{DEFAULT_STRAW_DIGI_MC_TAG}'. A base_fcl that "
                "re-digitizes makes its own, 'makeSD': set it then, or the hit "
                "indices point at the wrong digis (the job reports index "
                "mismatches)."),
            default=DEFAULT_STRAW_DIGI_MC_TAG, kind="text"),
        ParamSpec(
            name="calo_shower_sim_tag",
            description=(
                "InputTag of the CaloShowerSims for the calo energy truth. "
                f"Default '{DEFAULT_CALO_SHOWER_SIM_TAG}'. '' leaves it out; "
                "calo-cluster paths then never count as signal-triggered."),
            default=DEFAULT_CALO_SHOWER_SIM_TAG, kind="text", allow_empty=True),
    )


SPEC = AnalysisSpec(
    name="trigger_efficiency",
    fcl=FCL,
    input_kind="art_files",
    run=run,
    description=(
        "Trigger efficiency on a signal sample: the fraction of its events "
        "in which a requested trigger path (with its prescale) fired on the "
        "simulated primary particle, and each path's own efficiency "
        "(metadata.paths). require_signal_match=0 counts any firing instead."
    ),
    metrics=METRICS,
    parameters=(*trigger_job_params(), *match_params()),
    summarize=summarize,
    input_hint=(
        "Signal digi art file(s) the online trigger can run on, with the "
        "digitization's MC truth, e.g. dig.mu2e.CeEndpointOnSpill.<version>.art. "
        "The efficiency is relative to the denominator events (all events in "
        "the input unless denominator_paths / min_primary_straw_hits select)."
    ),
)
