"""Trigger rate from EventNtuple files: trigger_rate without running a job.

A pileup EventNtuple (e.g. nts.mu2e.NoPrimaryMix1BB.<version>.root) records
every trigger path's decision per event as a `trig_<path>` branch. Each
event is one beam microbunch, so the fraction of events a path accepted
becomes a rate exactly as in trigger_rate: times the on-spill microbunch
rate and the batch mode's spill duty factor.

Each entry of `trigger_paths` is one path or an OR of several
(`apr_TrkDe_80m70p | cpr_TrkDe_80m70p`), reported on its own in
metadata.paths; the overall rate counts an event once if any entry fired.
That is what a trigger "option" needs: its APR and CPR paths together,
next to the other options, from one read of the files.

Two things this cannot know, and the caller must:

* The decisions are the ones the ntuple's production made, with whatever
  prescales that job applied. None are applied here, so 'path:N' is refused
  rather than silently ignored.
* The fraction is over ntuple entries. The ntuple must hold every microbunch
  (a pileup sample with no upstream filter); the subrun bookkeeping counts
  only the events the ntuple job itself saw, so it cannot reveal a filter.

Only the trig_ branches are read, so this is fast even over many files.
"""

from __future__ import annotations

import re

import numpy as np

from ..spec import AnalysisSpec, ParamSpec, RunContext, RunOutcome
from .trigger import TriggerError, TrigReport, binomial
from .trigger_efficiency_ntuple import TRIGGER_PREFIX, NtupleError, open_tree
from .trigger_rate import (BATCH_MODE, DUTY_FACTORS, METRICS,
                           MICROBUNCH_RATE_HZ, duty_factor, rate_metrics)

_PATH_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def parse_path_groups(text: str) -> list[tuple[str, ...]]:
    """'apr_A | cpr_A, apr_B' -> [('apr_A', 'cpr_A'), ('apr_B',)].

    Entries are separated by commas; '|' ORs paths within one entry. The
    trig_ prefix is optional. Raises NtupleError naming the bad entry.
    """
    groups: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for entry in (e.strip() for e in text.split(",")):
        if not entry:
            continue
        names = [n.strip() for n in entry.split("|")]
        group: list[str] = []
        for name in names:
            if ":" in name:
                raise NtupleError(
                    f"'{name}': the ntuple holds the decisions its production "
                    "made, prescales included; a prescale cannot be applied "
                    "here. Drop the ':N'.")
            name = name[len(TRIGGER_PREFIX):] if name.startswith(TRIGGER_PREFIX) else name
            if not _PATH_NAME.match(name):
                raise NtupleError(f"'{name or entry}' in '{entry}' does not "
                                  "name a trigger path")
            if name in group:
                raise NtupleError(f"'{name}' is listed twice in '{entry}'")
            group.append(name)
        key = tuple(group)
        if key in seen:
            raise NtupleError(f"'{entry}' is listed twice")
        seen.add(key)
        groups.append(key)
    if not groups:
        raise NtupleError("no trigger paths given")
    return groups


def group_label(group: tuple[str, ...]) -> str:
    return " | ".join(group)


def read_decisions(path, names: list[str]) -> tuple[dict[str, np.ndarray], int]:
    """({path: per-event decision}, number of events) from one ntuple."""
    tree = open_tree(path)
    available = [k[len(TRIGGER_PREFIX):] for k in tree.keys(recursive=False)
                 if k.startswith(TRIGGER_PREFIX)]
    missing = [n for n in names if n not in available]
    if missing:
        raise NtupleError(
            f"{path.name}: no trigger branch for {', '.join(missing)}. "
            f"It has: {', '.join(available) or '(none)'}")
    arrays = tree.arrays(filter_name=[TRIGGER_PREFIX + n for n in names],
                         library="np")
    return ({n: np.asarray(arrays[TRIGGER_PREFIX + n], dtype=bool) for n in names},
            tree.num_entries)


def group_counts(decisions: dict[str, np.ndarray], n_events: int,
                 groups: list[tuple[str, ...]]) -> dict:
    """Events each group (OR of its paths) and any group accepted."""
    any_group = np.zeros(n_events, dtype=bool)
    per_group = {}
    for group in groups:
        fired = np.zeros(n_events, dtype=bool)
        for name in group:
            fired |= decisions[name]
        any_group |= fired
        per_group[group] = int(fired.sum())
    return {"n_events": n_events, "n_triggered": int(any_group.sum()),
            "per_group": per_group}


def run(context: RunContext) -> RunOutcome:
    """Count each group's decisions over the ntuple(s) and turn them into rates."""
    try:
        duty = duty_factor(context.params["batch_mode"],
                           context.params["duty_factor"])
        groups = parse_path_groups(context.params["trigger_paths"])
        names = list(dict.fromkeys(n for g in groups for n in g))
        totals = {"n_events": 0, "n_triggered": 0,
                  "per_group": dict.fromkeys(groups, 0)}
        per_file = []
        for path in context.input_paths:
            decisions, n_events = read_decisions(path, names)
            counts = group_counts(decisions, n_events, groups)
            per_file.append({"file": str(path), "n_events": n_events,
                             "n_triggered": counts["n_triggered"]})
            totals["n_events"] += n_events
            totals["n_triggered"] += counts["n_triggered"]
            for group in groups:
                totals["per_group"][group] += counts["per_group"][group]
    except (NtupleError, TriggerError) as exc:
        return RunOutcome(error=str(exc))
    if totals["n_events"] == 0:
        return RunOutcome(error="the ntuple(s) have no events")
    microbunch_rate = context.params["microbunch_rate_hz"]
    event_rate = microbunch_rate * duty
    paths_out = {}
    for group in groups:
        passed = totals["per_group"][group]
        fraction, err = binomial(passed, totals["n_events"])
        paths_out[group_label(group)] = {
            "paths": list(group), "passed": passed,
            "fraction": fraction, "fraction_err": err,
            "rate_hz": fraction * event_rate, "rate_hz_err": err * event_rate,
            "onspill_rate_hz": fraction * microbunch_rate}
    report = TrigReport(n_events=totals["n_events"],
                        n_passed=totals["n_triggered"])
    extra = {"paths": paths_out, "batch_mode": context.params["batch_mode"],
             **({"per_file": per_file} if len(per_file) > 1 else {})}
    return RunOutcome(metrics=rate_metrics(report, microbunch_rate, duty),
                      extra=extra)


def summarize(metrics: dict[str, float]) -> str:
    return (f"trigger rate {metrics['rate_hz']:.4g} +- {metrics['rate_hz_err']:.2g} Hz "
            f"averaged over the cycle ({metrics['onspill_rate_hz']:.4g} Hz on "
            f"spill): {metrics['n_triggered']:g} of {metrics['n_events']:g} "
            f"ntuple events passed any entry, at {metrics['event_rate_hz']:.4g} "
            f"events/s (duty factor {metrics['duty_factor']:.3g}); each entry's "
            "rate in metadata.paths.")


SPEC = AnalysisSpec(
    name="trigger_rate_ntuple",
    input_kind="root_file",
    combines_files=True,
    run=run,
    description=(
        "Trigger rate from pileup EventNtuple file(s), no job run: the "
        "fraction of events whose recorded trig_<path> decisions pass, as a "
        "rate in Hz averaged over the accelerator cycle (as trigger_rate), "
        "for each entry of trigger_paths (one path, or an OR of paths "
        "'a | b') in metadata.paths, and for any entry overall. Decisions "
        "are as the ntuple's production made them, prescales included."
    ),
    metrics=METRICS,
    units={"rate_hz": "Hz", "rate_hz_err": "Hz", "onspill_rate_hz": "Hz",
           "event_rate_hz": "Hz", "microbunch_rate_hz": "Hz"},
    parameters=(
        ParamSpec(
            name="trigger_paths",
            description="Entries separated by commas, each one trigger path "
                        "or an OR of paths joined by '|', e.g. "
                        "'apr_TrkDe_80m70p | cpr_TrkDe_80m70p, "
                        "apr_TrkDe_75m70p | cpr_TrkDe_75m70p, calo_NNCE'. "
                        "Each entry's rate is reported on its own; the "
                        "overall rate counts an event once if any entry "
                        "fired. The trig_ prefix is optional; a name the "
                        "ntuple has no branch for is reported with the list "
                        "it has. No prescales: the decisions already carry "
                        "the production's.",
            kind="text",
        ),
        ParamSpec(
            name="batch_mode",
            description="Proton batches per accelerator cycle, which sets "
                        "the spill duty factor: "
                        + ", ".join(f"'{mode}' -> {duty}"
                                    for mode, duty in DUTY_FACTORS.items())
                        + ". Match it to the sample (e.g. NoPrimaryMix1BB). "
                        "Ignored when duty_factor is given.",
            default=BATCH_MODE, kind="text",
        ),
        ParamSpec(
            name="duty_factor",
            description="Spill duty factor, the fraction of the accelerator "
                        "cycle with beam, overriding batch_mode's. 0 (the "
                        "default) means take it from batch_mode.",
            default=0.0, minimum=0.0, maximum=1.0,
        ),
        ParamSpec(
            name="microbunch_rate_hz",
            description="On-spill events (microbunches) per second. The "
                        "default is one per 1695 ns.",
            default=MICROBUNCH_RATE_HZ, minimum=0.0,
        ),
    ),
    summarize=summarize,
    input_hint=(
        "Pileup (no-primary) EventNtuple file(s) holding every microbunch, "
        "with trig_<path> branches, e.g. nts.mu2e.NoPrimaryMix1BB.<version>.root "
        "(pass it as dataset, with max_files for a subset); several are "
        "combined into one result."
    ),
)
