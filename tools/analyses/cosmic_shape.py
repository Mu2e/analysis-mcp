"""The cosmic shape factor S: the share of the cosmic rate in a wide count
window (default 90-130 MeV/c) that falls in p_window (default 100-110), per
MeV/c, so that

    rate in p_window (per s per MeV/c) = rate in the count window (per s) x S.

Counting in the wide window gives about 3 times the tracks. S is measured
with the score's own selection (fullsim.sensitivity's reduce_file, never a
copy). It is a ratio within one sample, so a wrong stored livetime cancels;
datasets combine as rates. It feeds cosmic_rate's shape_factor, or, for a
cut set's default selection, the table cosmic_rate reads
(fullsim.cosmics.SHAPE_FACTORS).
"""

from ..spec import AnalysisSpec, ParamSpec, RunContext, RunOutcome
from .cosmic_rate import CUT_PARAMS
from .cosmic_rate import SPEC as RATE_SPEC
from .fullsim import cosmics
from .fullsim.cuts import CutError
from .fullsim.eventntuple import EventNtupleError
from .fullsim.sensitivity import (FullsimError, parse_window, reduce_file,
                                  selection_cut_set, selection_differences,
                                  selection_settings)

METRICS = ("shape_factor", "shape_factor_rel_err", "n_tracks_count",
           "n_tracks_p", "n_files", "n_events")


def run(context: RunContext) -> RunOutcome:
    params = context.params
    extra: dict = {}
    try:
        sel = selection_settings(params)
        p_window = parse_window(params["p_window"], "p_window", "MeV/c")
        count_window = parse_window(params["count_window"], "count_window", "MeV/c")
        cosmics.check_windows(count_window, p_window)
        extra.update(sel, p_window=list(p_window), count_window=list(count_window),
                     default_selection=not selection_differences(sel))
        sample = cosmics.load_sample(
            cosmics.dataset_groups(list(context.input_paths)),
            lambda path: reduce_file(path, sel["cuts"], sel["trkqual_min"],
                                     sel["trkpid_min"], sel["trigger_paths"],
                                     selection_cut_set(sel)))
        ev = sample["ev"]
        in_count = (cosmics.cosmic_counts(ev, sel["time_window"])
                    & cosmics.in_window(ev["p"], count_window))
        in_p = in_count & cosmics.in_window(ev["p"], p_window)
        found = cosmics.shape_factor(sample["rate_w"], sample["group"], in_count,
                                     in_p, p_window[1] - p_window[0])
    except (cosmics.CosmicError, EventNtupleError, FullsimError, CutError) as exc:
        return RunOutcome(error=str(exc), extra=extra)
    extra["datasets"] = list(sample["datasets"])
    return RunOutcome(metrics={
        "shape_factor": found["value"],
        "shape_factor_rel_err": found["rel_err"],
        "n_tracks_count": float(found["n_tracks_count"]),
        "n_tracks_p": float(found["n_tracks_p"]),
        "n_files": float(len(context.input_paths)),
        "n_events": float(ev["n_events"]),
    }, extra=extra)


def summarize(metrics: dict[str, float]) -> str:
    return (f"cosmic shape factor {metrics['shape_factor']:.4g} per MeV/c "
            f"(relative error {metrics['shape_factor_rel_err']:.2g}): "
            f"{metrics['n_tracks_p']:.0f} of {metrics['n_tracks_count']:.0f} "
            f"cosmic tracks in the count window fall in p_window, "
            f"{metrics['n_files']:.0f} files.")


def _window(name: str, window: tuple, what: str) -> ParamSpec:
    return ParamSpec(name=name, default="{:g},{:g}".format(*window), kind="text",
                     description=f"'p_low,p_high' MeV/c, as [low, high): {what}")


SPEC = AnalysisSpec(
    name="cosmic_shape",
    description=(
        "The cosmic shape factor: the share of the cosmic rate in count_window "
        "(default 90-130 MeV/c) that falls in p_window (default 100-110), per "
        "MeV/c, after fullsim_sensitivity's cuts. Rate in p_window = rate in "
        "count_window x shape factor; feeds cosmic_rate's shape_factor. "
        "extra.default_selection says whether the selection is its cut set's "
        "default, the only case the table takes a row from."
    ),
    input_kind="root_file",
    combines_files=True,
    metrics=METRICS,
    units={"shape_factor": "per MeV/c", "n_tracks_count": "tracks",
           "n_tracks_p": "tracks", "n_files": "files", "n_events": "events"},
    parameters=tuple(p for p in RATE_SPEC.parameters if p.name in CUT_PARAMS) + (
        _window("p_window", cosmics.COSMIC_FLAT_RANGE,
                "the range the shape factor is per MeV/c of."),
        _window("count_window", cosmics.COUNT_WINDOW,
                "where tracks are counted; it contains p_window."),
    ),
    input_hint=(
        "Cosmic EventNtuple file(s) or a dataset, as cosmic_rate takes; the "
        "table's row was measured on the official "
        "nts.mu2e.CosmicSignalOnSpill.MDC2025be_best_v1_5.root (500 files, on "
        "tape: prestage it first)."
    ),
    run=run,
    summarize=summarize,
)
