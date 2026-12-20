"""Paired comparison of two EventNtuple sets that hold the SAME events.

The input (data_file(s), the "new" sample) is compared with a baseline
(reference_file(s), "ref"), e.g. one set of events reconstructed and
triggered before and after a retuning. Events are matched by (run, subrun,
event); only the events in both are used (`n_common`; the others are counted
in `n_only_new` and `n_only_ref`). A repeated (run, subrun, event) in either
sample is an error: it would make the pairing ambiguous.

For `trigger_paths` (one path, or an OR of paths joined by '|' or ',') an
event passes if the recorded trig_<path> decision of any path is true. With
`a` the events passing only in the reference and `b` only in the new sample:

  gains         b, passing in new only        losses        a, passing in ref only
  mcnemar_z     (gains - losses) / sqrt(gains + losses), 0 if there are none
  delta_eff     (pass_new - pass_ref) / n_common = (gains - losses) / n_common
  delta_eff_err sqrt(gains + losses) / n_common: the paired error, in which
                the events that did not change cancel

For a `background` sample (a pileup one holding every microbunch) the change
is also given as a rate, with the normalization of trigger_rate_ntuple: the
event rate is `microbunch_rate_hz` times the spill duty factor (`batch_mode`
or `duty_factor`), and delta_rate_hz = delta_eff * event rate, with the same
paired error. For a `signal` sample those read NaN.

With `offline_level` (found, reco, loose or quality; see
offline_efficiency_ntuple, whose parameters select it) the same paired
statistics are also given for the event having that Offline level
(`offline_*` metrics), and for the level AND the trigger (`joint_*`). The
samples must then be simulated with MC truth.

This is TrkCondTuning's paired (McNemar) comparison, reimplemented on the same
definitions. It takes no cost model: combine delta_eff and delta_rate_hz
(from a signal and a background run) in the caller.
"""

from __future__ import annotations

import math

import numpy as np

from ..spec import AnalysisSpec, ParamSpec, RunContext, RunOutcome
from . import offline_efficiency_ntuple as off
from .trigger import TriggerError
from .trigger_efficiency_ntuple import NtupleError
from .trigger_rate import BATCH_MODE, DUTY_FACTORS, MICROBUNCH_RATE_HZ, duty_factor

ROLES = ("signal", "background")
STAT_KEYS = ("pass_ref", "pass_new", "gains", "losses", "mcnemar_z",
             "delta_eff", "delta_eff_err")
METRICS = ("n_new", "n_ref", "n_common", "n_only_new", "n_only_ref",
           *STAT_KEYS,
           "rate_ref_hz", "rate_new_hz", "delta_rate_hz", "delta_rate_hz_err",
           *(f"offline_{k}" for k in STAT_KEYS),
           *(f"joint_{k}" for k in STAT_KEYS))
UNITS = {"rate_ref_hz": "Hz", "rate_new_hz": "Hz", "delta_rate_hz": "Hz",
         "delta_rate_hz_err": "Hz"}


class PairingError(ValueError):
    """An input or request that cannot be used, worded for the caller."""


def event_keys(d: dict) -> np.ndarray:
    keys = np.empty(len(d["run"]), dtype=[("run", "i8"), ("subrun", "i8"), ("event", "i8")])
    keys["run"], keys["subrun"], keys["event"] = d["run"], d["subrun"], d["event"]
    return keys


def match_events(keys_new: np.ndarray, keys_ref: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Indices (into new, into ref) of the events in both, in the same order."""
    for side, keys in (("new", keys_new), ("reference", keys_ref)):
        if np.unique(keys).size != keys.size:
            raise PairingError(f"the {side} sample has events with the same "
                               "(run, subrun, event): the pairing would be ambiguous")
    _, i_new, i_ref = np.intersect1d(keys_new, keys_ref, return_indices=True)
    return i_new, i_ref


def paired_stats(ref: np.ndarray, new: np.ndarray) -> dict[str, float]:
    """The paired counts and McNemar statistic of per-event pass flags (same events, same order)."""
    n = int(ref.size)
    gains = int((new & ~ref).sum())
    losses = int((ref & ~new).sum())
    changed = gains + losses
    return {"pass_ref": float(ref.sum()), "pass_new": float(new.sum()),
            "gains": float(gains), "losses": float(losses),
            "mcnemar_z": (gains - losses) / math.sqrt(changed) if changed else 0.0,
            "delta_eff": (gains - losses) / n if n else 0.0,
            "delta_eff_err": math.sqrt(changed) / n if n else 0.0}


def rate_stats(stats: dict[str, float], n_common: int, event_rate_hz: float
               ) -> dict[str, float]:
    return {"rate_ref_hz": stats["pass_ref"] / n_common * event_rate_hz,
            "rate_new_hz": stats["pass_new"] / n_common * event_rate_hz,
            "delta_rate_hz": stats["delta_eff"] * event_rate_hz,
            "delta_rate_hz_err": stats["delta_eff_err"] * event_rate_hz}


def compare(new: dict, ref: dict, names: list[str], level_kwargs: dict | None,
            level: str, role: str, event_rate_hz: float) -> dict[str, float]:
    """METRICS from two loaded samples (offline_efficiency_ntuple.load_events,
    concatenated). `level_kwargs` and `level` pick the Offline level, if any."""
    i_new, i_ref = match_events(event_keys(new), event_keys(ref))
    n_common = int(i_new.size)
    if n_common == 0:
        raise PairingError(
            f"no event is in both samples (new: {len(new['run'])} events, "
            f"reference: {len(ref['run'])}); a paired comparison needs the same events")
    nan = float("nan")
    m = {key: nan for key in METRICS}
    m.update(n_new=float(len(new["run"])), n_ref=float(len(ref["run"])),
             n_common=float(n_common),
             n_only_new=float(len(new["run"]) - n_common),
             n_only_ref=float(len(ref["run"]) - n_common))
    trig_new = off.or_decision(new["trig"], names)[i_new]
    trig_ref = off.or_decision(ref["trig"], names)[i_ref]
    stats = paired_stats(trig_ref, trig_new)
    m.update(stats)
    if role == "background":
        m.update(rate_stats(stats, n_common, event_rate_hz))
    if level:
        lv_new = off.levels(new, **level_kwargs)[level][i_new]
        lv_ref = off.levels(ref, **level_kwargs)[level][i_ref]
        for prefix, (a, b) in (("offline", (lv_ref, lv_new)),
                               ("joint", (lv_ref & trig_ref, lv_new & trig_new))):
            m.update({f"{prefix}_{k}": v for k, v in paired_stats(a, b).items()})
    return m


def run(context: RunContext) -> RunOutcome:
    params = context.params
    level = params["offline_level"].strip()
    role = params["role"].strip().lower()
    try:
        if role not in ROLES:
            raise PairingError(f"role {params['role']!r} must be one of {', '.join(ROLES)}")
        if level and level not in off.LEVELS:
            raise PairingError(f"offline_level {level!r} must be one of "
                               f"{', '.join(off.LEVELS)} (or empty)")
        names = off.parse_or_expression(params["trigger_paths"])
        if not names:
            raise NtupleError("no trigger paths given")
        branch = params["track_branch"].strip()
        duty = duty_factor(params["batch_mode"], params["duty_factor"])
        event_rate = params["microbunch_rate_hz"] * duty
        samples = {}
        for side, paths in (("new", context.input_paths),
                            ("reference", context.reference_paths)):
            try:
                samples[side] = off.concat_events(
                    [off.load_events(p, int(params["pdg"]), branch, names,
                                     with_track=bool(level)) for p in paths])
            except NtupleError as exc:
                raise NtupleError(f"{side} sample: {exc}") from None
        kwargs = off.level_kwargs(params) if level else None
        metrics = compare(samples["new"], samples["reference"], names, kwargs,
                          level, role, event_rate)
    except (NtupleError, PairingError, TriggerError) as exc:
        return RunOutcome(error=str(exc))
    extra = {"trigger_paths": names, "role": role, "offline_level": level or None}
    if role == "background":
        extra.update(batch_mode=params["batch_mode"], duty_factor=duty,
                     event_rate_hz=event_rate)
    return RunOutcome(metrics=metrics, extra=extra)


def summarize(m: dict[str, float]) -> str:
    text = (f"{m['n_common']:g} common events: trigger efficiency changed by "
            f"{m['delta_eff']:+.4g} +- {m['delta_eff_err']:.2g} "
            f"({m['gains']:g} gained, {m['losses']:g} lost, McNemar z "
            f"{m['mcnemar_z']:+.2f})")
    if not math.isnan(m["delta_rate_hz"]):
        text += f"; rate changed by {m['delta_rate_hz']:+.4g} +- {m['delta_rate_hz_err']:.2g} Hz"
    if not math.isnan(m["offline_delta_eff"]):
        text += (f"; the Offline level changed by {m['offline_delta_eff']:+.4g} "
                 f"+- {m['offline_delta_eff_err']:.2g}")
    unmatched = m["n_only_new"] + m["n_only_ref"]
    if unmatched:
        text += f" ({unmatched:g} events were in only one sample)"
    return text + "."


_LEVEL_PARAMS = tuple(p for p in off.SPEC.parameters if p.name != "trigger_paths")

SPEC = AnalysisSpec(
    name="paired_comparison_ntuple",
    input_kind="root_file",
    combines_files=True,
    takes_reference=True,
    run=run,
    description=(
        "Paired comparison of two EventNtuple sets of the same events "
        "(matched by run, subrun, event): for a trigger path or OR of paths, "
        "the events gained and lost, the McNemar z, the efficiency change "
        "with its paired error, and for a background sample the rate change "
        "in Hz with its paired error; optionally the same for an Offline "
        "level (see offline_efficiency_ntuple). Data files are the new "
        "sample, reference_file(s) the baseline. No job is run."
    ),
    metrics=METRICS,
    units=UNITS,
    parameters=(
        ParamSpec(
            name="trigger_paths", kind="text",
            description="One trigger path or an OR of paths joined by '|' (or "
                        "','), e.g. 'apr_TrkDe_80m70p | cpr_TrkDe_80m70p' (trig_ "
                        "prefix optional, no prescales). An event passes if "
                        "any path accepted it."),
        ParamSpec(
            name="role", kind="text", default="signal",
            description="'signal' (efficiency change only) or 'background' "
                        "(a pileup sample of every microbunch: also the rate "
                        "change, delta_rate_hz, from batch_mode/duty_factor/"
                        "microbunch_rate_hz as in trigger_rate_ntuple)."),
        ParamSpec(
            name="offline_level", kind="text", default="", allow_empty=True,
            description="found, reco, loose or quality: also compare the "
                        "events having that Offline CE-track level "
                        "(offline_* metrics) and having it and the trigger "
                        "(joint_*), selected by the parameters below as in "
                        "offline_efficiency_ntuple. Needs MC truth. Empty: "
                        "trigger only."),
        ParamSpec(
            name="batch_mode", kind="text", default=BATCH_MODE,
            description="Proton batches per cycle, setting the spill duty "
                        "factor for a background rate: "
                        + ", ".join(f"'{mode}' -> {duty}"
                                    for mode, duty in DUTY_FACTORS.items())
                        + ". Ignored when duty_factor is given."),
        ParamSpec(
            name="duty_factor", default=0.0, minimum=0.0, maximum=1.0,
            description="Spill duty factor overriding batch_mode's; 0 means "
                        "take it from batch_mode."),
        ParamSpec(
            name="microbunch_rate_hz", default=MICROBUNCH_RATE_HZ, minimum=0.0,
            description="On-spill events (microbunches) per second; the "
                        "default is one per 1695 ns."),
        *_LEVEL_PARAMS,
    ),
    summarize=summarize,
    input_hint=(
        "EventNtuple file(s) with trig_<path> branches (the new sample; "
        "reference_file(s) hold the baseline), made from the same events: "
        "event ids are (run, subrun, event). With offline_level, simulated "
        "signal files with trkmcsim."
    ),
)
