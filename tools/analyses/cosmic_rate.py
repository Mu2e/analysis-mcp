"""The cosmic-ray background rate after the score's own cuts.

fullsim_sensitivity takes the cosmic background either measured on a cosmic
sample of its own or as a flat rate per second per MeV/c
(cosmic_rate_per_s_per_mev, with cosmic_source 'rate'). This analysis
measures that rate from cosmic EventNtuple files given as its inputs, the
way the score measures its own (fullsim.cosmics): the same selection
(fullsim.sensitivity's reduce_file and selection_settings, never a copy),
the events whose first track a cosmic made, in a momentum and a time
window, each counting its event weight (the FamilySplit weight where its
file stores one, else 1) over the livetime its dataset's ntuples store.
Datasets (file names without their sequencer) are parts of the cosmic flux
and their rates add: a split sample's main and decay streams go in
together.

With count_window, tracks are counted in that wider window and their rate
is carried to p_window by the shape: by default each sample's own, a
quadratic fitted to its tracks in count_window (fullsim.cosmics.shape_fit),
or with shape_method factor the shape factor S of the table or of
cosmic_shape, measured once on a larger sample. The window's top can be
the sample's own ('90,95%': fullsim.cosmics.window_top), which ends it
before the spectrum's thin tail at any DS field.
"""

import math

from ..spec import AnalysisSpec, ParamSpec, RunContext, RunOutcome
from .fullsim import cosmics
from .fullsim.cuts import CutError
from .fullsim.eventntuple import TREE_PATH, EventNtupleError
from .fullsim.sensitivity import SPEC as SCORE_SPEC
from .fullsim.sensitivity import (FullsimError, parse_window, reduce_file,
                                  selection_cut_set, selection_differences,
                                  selection_settings)

# The score's settings this analysis takes as they are.
CUT_PARAMS = ("cut_set", "trkqual_min", "trkpid_min", "cut_windows",
              "enable_cuts", "disable_cuts", "trigger_paths", "time_window")

METRICS = (
    "cosmic_rate_per_s_per_mev", "rate_rel_err", "n_tracks", "sum_w", "n_eff",
    "max_weight_share", "livetime_s", "n_subruns", "n_datasets", "n_files",
    "n_events", "shape_factor", "shape_factor_rel_err", "rate_total_rel_err",
    "shape_factor_sample", "shape_factor_sample_rel_err", "shape_closure_pull",
    "shape_fit_chi2", "shape_fit_ndf", "shape_fit_cubic_pull", "added_share",
)

# How a count in count_window is carried to p_window: the sample's own
# fitted shape, or a shape factor S measured elsewhere.
SHAPE_FIT, SHAPE_FACTOR = "fit", "factor"


def run(context: RunContext) -> RunOutcome:
    params = context.params
    extra: dict = {}
    try:
        sel = selection_settings(params)
        time_window = sel["time_window"]
        p_lo, p_hi = parse_window(params["p_window"], "p_window", "MeV/c")
        if not math.isfinite(p_hi - p_lo):
            raise cosmics.CosmicError(
                f"p_window {params['p_window']!r} must be finite: the rate is "
                "per MeV/c of it")
        extra.update(sel, p_window=[p_lo, p_hi])
        added, added_rel_err = check_added_rate(params["added_rate_per_s_per_mev"],
                                                params["added_rate_rel_err"])
        # tracks are counted in p_window, or in count_window and carried to
        # p_window by the sample's fitted shape or by S
        method = params["shape_method"].strip()
        if method not in (SHAPE_FIT, SHAPE_FACTOR):
            raise cosmics.CosmicError(
                f"shape_method {method!r} must be {SHAPE_FIT!r} (the sample's own "
                f"shape) or {SHAPE_FACTOR!r} (a shape factor measured elsewhere)")
        given = params["shape_factor"] >= 0 or params["shape_factor_rel_err"] != -1
        window, shape = (p_lo, p_hi), {"value": -1.0, "rel_err": -1.0, "source": "none"}
        count_text = params["count_window"].strip()
        own_top = None    # (low, share): the count window's top is the sample's own
        if count_text:
            if count_text.endswith("%"):
                own_top = parse_share_window(count_text, p_lo)
                if method != SHAPE_FIT:
                    raise cosmics.CosmicError(
                        f"count_window {count_text!r} takes its top from the sample's "
                        "own tracks, which no shape factor was measured for: it "
                        "needs shape_method fit")
            else:
                window = parse_window(count_text, "count_window", "MeV/c")
                cosmics.check_windows(window, (p_lo, p_hi))
            if method == SHAPE_FACTOR:
                shape = resolve_shape_factor(sel, window, (p_lo, p_hi), params["shape_factor"],
                                             params["shape_factor_rel_err"])
            elif given:
                raise cosmics.CosmicError(
                    "shape_factor and shape_factor_rel_err are for shape_method factor; "
                    "shape_method fit (the default) measures each sample's own shape")
        elif given:
            raise cosmics.CosmicError("shape_factor and its error scale a count in "
                                      "count_window: set count_window too")
        else:
            method = "none"
        extra.update(count_window=list(window), shape_method=method)
        groups = cosmics.dataset_groups(list(context.input_paths))
        sample = cosmics.load_sample(groups, lambda path: reduce_file(
            path, sel["cuts"], sel["trkqual_min"], sel["trkpid_min"],
            sel["trigger_paths"], selection_cut_set(sel)))
        ev = sample["ev"]
        counts = cosmics.cosmic_counts(ev, time_window)
        if own_top:
            low, share = own_top
            top = cosmics.window_top(sample["rate_w"], ev["p"], counts, low, share)
            if top >= p_hi:
                window = (low, top)
            else:   # the tracks end inside p_window: nothing above it to fit
                method = "none"
                shape["source"] = (
                    f"none: {share:.4g} of the rate above {low:g} MeV/c lies below "
                    f"{top:.4g}, inside p_window {p_lo:g},{p_hi:g}; counted in p_window")
            extra.update(count_window=list(window), shape_method=method,
                         count_window_share=share)
        inside = counts & cosmics.in_window(ev["p"], window)
        summary = cosmics.count_summary(sample["rate_w"], sample["group"], inside)
        if summary["n_tracks"] == 0:
            raise cosmics.CosmicError(
                f"no track passed the cuts in {window[0]:g}-{window[1]:g} MeV/c "
                f"and {time_window[0]:g}-{time_window[1]:g} ns: the rate is "
                "unmeasured, not zero. Read more files, or count in a wider "
                "count_window to see whether any track is near.")
        if summary["sum_w"] <= 0:
            raise cosmics.CosmicError(
                f"the {summary['n_tracks']} track(s) that passed the cuts in "
                f"{window[0]:g}-{window[1]:g} MeV/c add up to a rate that is not "
                f"positive ({summary['sum_w']:g} per s): a split sample's stripped "
                "copies can weigh negative, and too few other tracks are beside "
                "them. The rate is unmeasured, not zero or negative. Read more files.")
        fit = None
        if method == SHAPE_FIT:
            fit = cosmics.shape_fit(sample["rate_w"], sample["group"], ev["p"], inside,
                                    window, (p_lo, p_hi))
            shape = {"value": fit["value"], "rel_err": fit["rel_err"],
                     "source": f"fit: quadratic in {window[0]:g}-{window[1]:g} MeV/c"}
        extra["shape_factor_source"] = shape["source"]
    except (cosmics.CosmicError, EventNtupleError, FullsimError, CutError) as exc:
        return RunOutcome(error=str(exc), extra=extra)

    def per_mev(rate: float) -> float:
        """A counted rate per s as per s per MeV/c of p_window."""
        return rate * shape["value"] if shape["value"] > 0 else rate / (p_hi - p_lo)
    # the count's error and S's, for an absolute rate; -1 for a given S
    # passed without its error. A fitted S is the sample's own: its error is
    # the rate's, nothing is common to the samples compared.
    rate_rel_err = fit["rate_rel_err"] if fit else summary["rate_rel_err"]
    total_rel_err = rate_rel_err
    if shape["value"] > 0 and not fit:
        total_rel_err = (math.hypot(total_rel_err, shape["rel_err"])
                         if shape["rel_err"] >= 0 else -1.0)
    # the sample's own share of p_window against S, or against its fit
    closure = {"value": -1.0, "rel_err": -1.0, "pull": -1.0}
    if shape["value"] > 0:
        closure = cosmics.shape_closure(
            sample["rate_w"], sample["group"], inside,
            inside & cosmics.in_window(ev["p"], (p_lo, p_hi)), p_hi - p_lo,
            shape["value"], -1.0 if fit else shape["rel_err"])
        if fit:   # one ratio: the fit and the direct share share their tracks
            closure["pull"] = fit["closure_pull"]
    rate = per_mev(summary["sum_w"])
    added_share = 0.0
    if added > 0:   # a part of the flux measured elsewhere, the same for every point
        total = rate + added
        added_share = added / total
        rate_rel_err = rate_rel_err * rate / total if rate_rel_err >= 0 else -1.0
        total_rel_err = (math.hypot(total_rel_err * rate, added_rel_err * added) / total
                         if total_rel_err >= 0 else -1.0)
        rate = total
    datasets = sample["datasets"]
    extra["datasets"] = {}
    for index, (name, ds) in enumerate(datasets.items()):
        mine = inside & (sample["dataset_index"] == index)
        extra["datasets"][name] = {
            "livetime_s": ds["livetime_s"], "n_subruns": ds["n_subruns"],
            "n_files": ds["n_files"], "n_split_files": ds["n_split_files"],
            "n_tracks": int(mine.sum()),
            "rate_per_s_per_mev": per_mev(float(sample["rate_w"][mine].sum()))}
    metrics = {
        "cosmic_rate_per_s_per_mev": rate,
        "rate_rel_err": rate_rel_err,
        "n_tracks": float(summary["n_tracks"]),
        "sum_w": float(sample["w"][inside].sum()),
        "n_eff": summary["n_eff"],
        "max_weight_share": summary["max_weight_share"],
        "livetime_s": sum(ds["livetime_s"] for ds in datasets.values()),
        "n_subruns": float(sum(ds["n_subruns"] for ds in datasets.values())),
        "n_datasets": float(len(datasets)),
        "n_files": float(len(context.input_paths)),
        "n_events": float(ev["n_events"]),
        "shape_factor": shape["value"],
        "shape_factor_rel_err": shape["rel_err"],
        "rate_total_rel_err": total_rel_err,
        "shape_factor_sample": closure["value"],
        "shape_factor_sample_rel_err": closure["rel_err"],
        "shape_closure_pull": closure["pull"],
        "shape_fit_chi2": fit["chi2"] if fit else -1.0,
        "shape_fit_ndf": float(fit["ndf"]) if fit else -1.0,
        "shape_fit_cubic_pull": fit["cubic_pull"] if fit else -1.0,
        "added_share": added_share,
    }
    return RunOutcome(metrics=metrics, extra=extra)


def check_added_rate(added: float, rel_err: float) -> tuple[float, float]:
    """added_rate_per_s_per_mev and its relative error: a rate of 0 (none)
    with the error -1, or a positive finite rate with an error of 0 or
    more. Returns them."""
    if not (math.isfinite(added) and added >= 0):
        raise cosmics.CosmicError(
            f"added_rate_per_s_per_mev {added:g} must be 0 (none) or a positive "
            "finite rate per s per MeV/c")
    if added == 0 and rel_err != -1:
        raise cosmics.CosmicError(
            f"added_rate_rel_err {rel_err:g} is the error of an added rate: set "
            "added_rate_per_s_per_mev too")
    if added > 0 and not (math.isfinite(rel_err) and rel_err >= 0):
        raise cosmics.CosmicError(
            f"added_rate_rel_err {rel_err:g}: an added rate needs its relative "
            "error (0 or more), or the total's error would look complete "
            "without it")
    return float(added), float(rel_err)


def parse_share_window(text: str, p_low: float) -> tuple[float, float]:
    """A count window 'p_low,share%': from p_low MeV/c up to the momentum
    below which that share of the counted rate above p_low lies. Returns
    (p_low, share as a fraction)."""
    try:
        low, percent = (float(v) for v in text[:-1].split(","))
    except ValueError:
        low = percent = math.nan
    if not (math.isfinite(low) and 0 < percent <= 100):
        raise cosmics.CosmicError(
            f"count_window {text!r} must be 'p_low,p_high' (MeV/c) or "
            "'p_low,share%', the share above 0 and at most 100")
    if low > p_low:
        raise cosmics.CosmicError(
            f"count_window {text!r}: its low edge {low:g} must not be above "
            f"p_window's {p_low:g} MeV/c, the window must contain p_window")
    return low, percent / 100.0


def resolve_shape_factor(sel: dict, count_window: tuple, p_window: tuple,
                         given: float, given_rel_err: float = -1.0) -> dict:
    """The shape factor a count in count_window is scaled by: `given` when
    positive, with its relative error `given_rel_err` (-1: unknown), else
    the tabulated one (fullsim.cosmics.SHAPE_FACTORS), which holds only for
    the cut set's default selection."""
    if given_rel_err != -1 and given_rel_err < 0:
        raise FullsimError(f"shape_factor_rel_err {given_rel_err:g} must be -1 "
                           "(unknown) or at least 0")
    if given_rel_err >= 0 and given <= 0:
        raise FullsimError("shape_factor_rel_err is the error of a given shape_factor; "
                           "the table's shape factor brings its own")
    if given == 0:
        raise FullsimError("a shape factor of 0 scores no cosmics; pass the one "
                           "cosmic_shape measures, or -1 for the table's")
    if given > 0:
        return {"value": float(given), "rel_err": float(given_rel_err), "source": "given"}
    advice = ("measure it with cosmic_shape on the study's own nominal cosmic "
              "sample, with this selection, and pass it as shape_factor")
    differ = selection_differences(sel)
    if differ:
        raise FullsimError(
            f"the tabulated shape factor holds only for cut set {sel['cut_set']}'s "
            f"default selection, and this one differs in {', '.join(differ)}: {advice}")
    row = cosmics.find_shape_factor(sel["cut_set"], count_window, p_window)
    if row is None:
        raise FullsimError(
            f"no tabulated shape factor for cut set {sel['cut_set']}, count_window "
            f"{count_window[0]:g},{count_window[1]:g} and p_window "
            f"{p_window[0]:g},{p_window[1]:g}: {advice}")
    return {"value": row.value, "rel_err": row.rel_err,
            "source": f"table: {row.sample} ({row.measured})"}


def summarize(metrics: dict[str, float]) -> str:
    return (
        f"cosmic rate {metrics['cosmic_rate_per_s_per_mev']:.4g} per s per MeV/c "
        f"(relative error {metrics['rate_rel_err']:.2g}) from "
        f"{metrics['n_tracks']:.0f} cosmic tracks (sum of weights "
        f"{metrics['sum_w']:.4g}, effective {metrics['n_eff']:.1f}) in "
        f"{metrics['livetime_s']:.6g} s of cosmics over "
        f"{metrics['n_subruns']:.0f} subruns, {metrics['n_datasets']:.0f} "
        f"dataset(s), {metrics['n_files']:.0f} files"
        + (f", carried to p_window by its fitted shape ({metrics['shape_factor']:.4g} "
           f"per MeV/c, chi2 {metrics['shape_fit_chi2']:.3g} for "
           f"{metrics['shape_fit_ndf']:.0f}, cubic pull {metrics['shape_fit_cubic_pull']:.2g})."
           if metrics["shape_fit_ndf"] >= 0 else
           f", scaled by the shape factor {metrics['shape_factor']:.4g} per MeV/c."
           if metrics["shape_factor"] > 0 else ".")
        + (f" A rate measured elsewhere is added: {metrics['added_share']:.3g} of "
           f"the total; rate_rel_err is the sample's own error over the total, "
           f"rate_total_rel_err {metrics['rate_total_rel_err']:.2g} adds the added "
           "part's." if metrics["added_share"] > 0 else "")
    )


_SCORE_PARAMS = {param.name: param for param in SCORE_SPEC.parameters}

SPEC = AnalysisSpec(
    name="cosmic_rate",
    description=(
        "The cosmic-ray background rate per second per MeV/c after "
        "fullsim_sensitivity's own CE-like cuts (its selection, not a copy), "
        "measured from cosmic EventNtuple files: the events whose first track "
        "a cosmic made, in p_window and the time window, each counting its "
        "event weight (the FamilySplit weight where its file stores one, "
        "else 1) over the livetime its dataset's ntuples "
        "store; datasets (e.g. a split sample's main and decay streams) add "
        "their rates. With count_window, tracks are counted there and carried "
        "to p_window by the sample's own fitted shape (shape_method fit) or "
        "by a shape factor (shape_method factor, see cosmic_shape). Feeds "
        "fullsim_sensitivity's cosmic_rate_per_s_per_mev "
        "with cosmic_source 'rate'."
    ),
    input_kind="root_file",
    combines_files=True,
    metrics=METRICS,
    units={
        "cosmic_rate_per_s_per_mev": "per second per MeV/c",
        "n_tracks": "tracks", "n_eff": "tracks", "livetime_s": "s",
        "n_subruns": "subruns", "n_datasets": "datasets", "n_files": "files",
        "n_events": "events", "shape_factor": "per MeV/c",
        "shape_factor_sample": "per MeV/c",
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
            name="count_window",
            description="Count tracks in this wider window instead "
                        "('p_low,p_high' MeV/c, containing p_window; 90,130 "
                        "gives about 3 times the tracks) and carry their rate "
                        "to p_window as shape_method says. 'p_low,share%' "
                        "takes the top from the sample: '90,95%' counts from "
                        "90 MeV/c up to the momentum below which 95% of the "
                        "rate above 90 lies, which ends the window before "
                        "the spectrum's thin tail (90-130 at the nominal "
                        "field) and follows the tail when the DS field "
                        "moves it; when the tracks end inside p_window it "
                        "counts in p_window (shape_method 'none' in the "
                        "result). The window used is count_window in the "
                        "result. Empty (the default): count in p_window.",
            default="", kind="text", allow_empty=True,
        ),
        ParamSpec(
            name="shape_method",
            description="With count_window, how its rate is carried to "
                        "p_window. 'fit' (the default): the sample's own "
                        "shape, a quadratic fitted to its tracks in "
                        "count_window (unbinned, as a weighted count) and "
                        "averaged over p_window; rate_rel_err includes the "
                        "fit's error, and shape_fit_chi2 (5 MeV/c bins), "
                        "shape_fit_cubic_pull and shape_closure_pull (the "
                        "direct share against the fit's) check it. 'factor': "
                        "the shape factor S (shape_factor, or the table's), "
                        "measured once on a larger sample; rate_rel_err leaves "
                        "out S's error (the same for every sample compared), "
                        "rate_total_rel_err includes it, and "
                        "shape_closure_pull checks the sample against S.",
            default=SHAPE_FIT, kind="text",
        ),
        ParamSpec(
            name="shape_factor",
            description="With shape_method factor: the shape factor (per MeV/c), "
                        "as cosmic_shape measures it. -1 (the default): the "
                        "tabulated one, for the cut set's default selection "
                        "on the official cosmic sample; a study that changes "
                        "the field or the geometry measures its own.",
            default=-1.0,
        ),
        ParamSpec(
            name="shape_factor_rel_err",
            description="With a given shape_factor: its relative error, as "
                        "cosmic_shape reports it. It goes into "
                        "rate_total_rel_err and shape_closure_pull, as the "
                        "table's does. -1 (the default): unknown, and "
                        "rate_total_rel_err is -1.",
            default=-1.0, minimum=-1.0,
        ),
        ParamSpec(
            name="added_rate_per_s_per_mev",
            description="A rate per s per MeV/c in p_window, measured "
                        "elsewhere on another part of the same cosmic flux, "
                        "added to the sample's: for points that simulate only "
                        "the events reaching a target region (a stage-1 skim "
                        "with CosmicTargetRegionFilter), the main stream's "
                        "outside part, measured once at the nominal with "
                        "this analysis and the same settings. "
                        "cosmic_rate_per_s_per_mev is then the sum, "
                        "rate_rel_err the sample's own error over the total "
                        "(the part that differs between points sharing the "
                        "added rate, which a comparison of points needs), "
                        "rate_total_rel_err both errors, and added_share the "
                        "added part's share. 0 (the default): none.",
            default=0.0,
        ),
        ParamSpec(
            name="added_rate_rel_err",
            description="The relative error of added_rate_per_s_per_mev "
                        "(its rate_rel_err where it was measured), required "
                        "with an added rate. -1 (the default): no added rate.",
            default=-1.0,
        ),
    ),
    input_hint=(
        f"Cosmic EventNtuple file(s) (nts.*.root with {TREE_PATH} and "
        f"{cosmics.SUBRUN_TREE}, made after {cosmics.LIVETIME_FIX}), e.g. a "
        "design point's split cosmic ntuples, main and "
        "decay streams together. File names must "
        "be Mu2e file names: each dataset is one part of the cosmic flux."
    ),
    run=run,
    summarize=summarize,
)
