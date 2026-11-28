"""The cosmic-ray background rate after the score's own cuts.

fullsim_sensitivity takes the cosmic background either measured on a cosmic
sample of its own or as a flat rate per second per MeV/c
(cosmic_rate_per_s_per_mev, with cosmic_source 'rate'). This analysis
measures that rate from cosmic EventNtuple files given as its inputs, the
way the score measures its own (fullsim.cosmics): the same selection
(fullsim.sensitivity.reduce_data, never a copy), the events whose first track
a cosmic made, in a momentum and a time window, each counting its event
weight over the livetime its dataset's ntuples store. Datasets (file names
without their sequencer) are parts of the cosmic flux and their rates add:
a split sample's main and decay streams go in together.
"""

import math

import numpy as np

from ..spec import AnalysisSpec, ParamSpec, RunContext, RunOutcome
from .fullsim import cosmics
from .fullsim.cuts import CutError, active_cuts, get_cut_set
from .fullsim.eventntuple import (EventNtupleError, parse_trigger_paths,
                                  read_eventntuple)
from .fullsim.sensitivity import SPEC as SCORE_SPEC
from .fullsim.sensitivity import FullsimError, parse_time_window, reduce_data

# The score's settings this analysis takes as they are.
CUT_PARAMS = ("cut_set", "trkqual_min", "trkpid_min", "enable_cuts",
              "disable_cuts", "trigger_paths", "time_window")

METRICS = (
    "cosmic_rate_per_s_per_mev", "rate_rel_err", "n_tracks", "sum_w", "n_eff",
    "max_weight_share", "livetime_s", "n_subruns", "n_datasets", "n_files",
    "n_events",
)


def parse_p_window(text: str) -> tuple[float, float]:
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        values = []
    if (len(values) != 2 or not all(math.isfinite(v) for v in values)
            or not values[0] < values[1]):
        raise cosmics.CosmicError(
            f"p_window {text!r} must be two comma-separated finite numbers "
            "'p_low,p_high' (MeV/c) with the low below the high: the rate is "
            "per MeV/c of it")
    return values[0], values[1]


def run(context: RunContext) -> RunOutcome:
    params = context.params
    extra: dict = {}
    try:
        cut_set = params["cut_set"].strip()
        cs = get_cut_set(cut_set)
        # A negative threshold means the cut set's own, as in the score.
        trkqual_min = (cs.trkqual_min if params["trkqual_min"] < 0
                       else params["trkqual_min"])
        trkpid_min = (cs.trkpid_min if params["trkpid_min"] < 0
                      else params["trkpid_min"])
        active = active_cuts(params["enable_cuts"], params["disable_cuts"], cut_set)
        triggers = parse_trigger_paths(params["trigger_paths"])
        time_window = (parse_time_window(params["time_window"])
                       if params["time_window"].strip() else cs.time_window_ns)
        p_lo, p_hi = parse_p_window(params["p_window"])
        weight = params["weight"].strip()
        extra.update(cuts=active, cut_set=cut_set, time_window=list(time_window),
                     p_window=[p_lo, p_hi], weight=weight)

        def reduce(path):
            return reduce_data(read_eventntuple(path, triggers), active,
                               trkqual_min, trkpid_min, triggers, cut_set)
        groups = cosmics.dataset_groups(list(context.input_paths))
        sample = cosmics.load_sample(groups, weight, reduce)
        ev = sample["ev"]
        inside = (cosmics.cosmic_counts(ev, time_window)
                  & (ev["p"] >= p_lo) & (ev["p"] < p_hi))
        summary = cosmics.count_summary(sample["rate_w"], sample["group"], inside)
        if summary["n_tracks"] == 0:
            raise cosmics.CosmicError(
                f"no track passed the cuts in {p_lo:g}-{p_hi:g} MeV/c and "
                f"{time_window[0]:g}-{time_window[1]:g} ns: the rate is "
                "unmeasured, not zero. Read more files, or widen p_window to "
                "see whether any track is near.")
    except (cosmics.CosmicError, EventNtupleError, FullsimError, CutError) as exc:
        return RunOutcome(error=str(exc), extra=extra)
    width = p_hi - p_lo
    datasets = sample["datasets"]
    extra["datasets"] = {}
    for index, (name, ds) in enumerate(datasets.items()):
        mine = inside & (sample["dataset_index"] == index)
        extra["datasets"][name] = {
            "livetime_s": ds["livetime_s"], "n_subruns": ds["n_subruns"],
            "n_files": ds["n_files"], "n_tracks": int(mine.sum()),
            "rate_per_s_per_mev": float(sample["rate_w"][mine].sum()) / width}
    metrics = {
        "cosmic_rate_per_s_per_mev": summary["sum_w"] / width,
        "rate_rel_err": summary["rate_rel_err"],
        "n_tracks": float(summary["n_tracks"]),
        "sum_w": float(sample["w"][inside].sum()),
        "n_eff": summary["n_eff"],
        "max_weight_share": summary["max_weight_share"],
        "livetime_s": sum(ds["livetime_s"] for ds in datasets.values()),
        "n_subruns": float(sum(ds["n_subruns"] for ds in datasets.values())),
        "n_datasets": float(len(datasets)),
        "n_files": float(len(context.input_paths)),
        "n_events": float(ev["n_events"]),
    }
    return RunOutcome(metrics=metrics, extra=extra)


def summarize(metrics: dict[str, float]) -> str:
    return (
        f"cosmic rate {metrics['cosmic_rate_per_s_per_mev']:.4g} per s per MeV/c "
        f"(relative error {metrics['rate_rel_err']:.2g}) from "
        f"{metrics['n_tracks']:.0f} cosmic tracks (sum of weights "
        f"{metrics['sum_w']:.4g}, effective {metrics['n_eff']:.1f}) in "
        f"{metrics['livetime_s']:.6g} s of cosmics over "
        f"{metrics['n_subruns']:.0f} subruns, {metrics['n_datasets']:.0f} "
        f"dataset(s), {metrics['n_files']:.0f} files."
    )


_SCORE_PARAMS = {param.name: param for param in SCORE_SPEC.parameters}

SPEC = AnalysisSpec(
    name="cosmic_rate",
    description=(
        "The cosmic-ray background rate per second per MeV/c after "
        "fullsim_sensitivity's own CE-like cuts (its selection, not a copy), "
        "measured from cosmic EventNtuple files: the events whose first track "
        "a cosmic made, in p_window and the time window, each counting its "
        "event weight (optional) over the livetime its dataset's ntuples "
        "store; datasets (e.g. a split sample's main and decay streams) add "
        "their rates. Feeds fullsim_sensitivity's cosmic_rate_per_s_per_mev "
        "with cosmic_source 'rate'."
    ),
    input_kind="root_file",
    combines_files=True,
    metrics=METRICS,
    units={
        "cosmic_rate_per_s_per_mev": "per second per MeV/c",
        "n_tracks": "tracks", "n_eff": "tracks", "livetime_s": "s",
        "n_subruns": "subruns", "n_datasets": "datasets", "n_files": "files",
        "n_events": "events",
    },
    parameters=tuple(_SCORE_PARAMS[name] for name in CUT_PARAMS) + (
        ParamSpec(
            name="p_window",
            description="The momentum window the rate is counted in, "
                        "'p_low,p_high' MeV/c, as [low, high): the rate is "
                        "per MeV/c of it. Default 100,110, the range "
                        "fullsim_sensitivity's flat cosmic rate is counted in.",
            default="{:g},{:g}".format(*cosmics.COSMIC_FLAT_RANGE), kind="text",
        ),
        ParamSpec(
            name="weight",
            description="The member of the ntuples' evtwt struct to weight "
                        "each event by, e.g. 'FamilySplit' for a split "
                        "(FamilySplitSource) sample; copies of one input event "
                        "then count once in the error. Empty (the default): "
                        "unweighted, each event counts 1.",
            default="", kind="text", allow_empty=True,
        ),
    ),
    input_hint=(
        f"Cosmic EventNtuple file(s) (nts.*.root with {cosmics.EVENT_TREE} "
        f"and {cosmics.SUBRUN_TREE}, made after the Offline fix of "
        "2026-08-24), e.g. a design point's split cosmic ntuples, main and "
        "decay streams together, with weight='FamilySplit'. File names must "
        "be Mu2e file names: each dataset is one part of the cosmic flux."
    ),
    run=run,
    summarize=summarize,
)
