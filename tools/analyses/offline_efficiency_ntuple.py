"""Offline reconstruction efficiency, and the trigger given it, from signal EventNtuples.

Per event one "CE track" is chosen: among the tracks of the track branch
(`trk` by default) with `pdg == pdg`, a downstream-going TT_Front crossing
(pz > 0) and a main MC particle that is the primary (`trkmcsim[0].prirel` is
SAME), the one with the most active hits. Levels, as fractions of all the
events in the file(s):

  found    such a track exists
  reco     found, p(TT_Front) > pmin and nactive >= nactive_reco
  loose    found, p(TT_Front) > pmin and nactive >= nactive_loose
  quality  reco and the TrkQual-input box cuts: nactive/nhits > min_active_frac,
           fitcon > min_fitcon, t0err < max_t0err, momerr < max_momerr
           (t0err at the track's first TT_Front segment, momerr at TT_Front)

With `trigger_paths` (one path, or an OR of paths, joined by '|' or ','), the
recorded trig_<path> decisions give trig_all (events the trigger accepted, with
or without a track), trig_given_reco (of the `reco` events, the share
accepted) and joint (reco AND trigger, over all events); the joint count at
every level is in metadata.joint. Nothing is rerun.

This is TrkCondTuning's offline metric (metrics/offline.py), reimplemented
here on the same definitions.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..spec import AnalysisSpec, ParamSpec, RunContext, RunOutcome
from .trigger import binomial
from .trigger_efficiency_ntuple import (SID_TT_FRONT, TRIGGER_PREFIX, NtupleError,
                                        check_trigger_branches, open_tree)

SAME = 0                      # MCRelationship::same
LEVELS = ("found", "reco", "loose", "quality")
# Leaves read from the track branch <b>: <b>.pdg etc. and the whole branches
# <b>segs, <b>segpars_lh, <b>mcsim.
BRANCH_LEAVES = (".pdg", ".nhits", ".nactive", ".fitcon", "segs", "segpars_lh", "mcsim")
ID_LEAVES = ("run", "subrun", "event")
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


# --- the trigger expression --------------------------------------------------------

def parse_or_expression(text: str) -> list[str]:
    """'apr_A | trig_cpr_A' (or comma separated) -> ['apr_A', 'cpr_A'].
    Empty text gives []. Raises NtupleError for a bad name."""
    out: list[str] = []
    for name in (n.strip() for n in re.split(r"[|,]", text)):
        if not name:
            continue
        if ":" in name:
            raise NtupleError(f"'{name}': the ntuple holds the decisions its "
                              "production made, prescales included; drop the ':N'.")
        name = name[len(TRIGGER_PREFIX):] if name.startswith(TRIGGER_PREFIX) else name
        if not _NAME.match(name):
            raise NtupleError(f"'{name}' does not name a trigger path")
        if name not in out:
            out.append(name)
    return out


def or_decision(trig: dict[str, np.ndarray], names: list[str]) -> np.ndarray:
    fired = np.zeros(len(next(iter(trig.values()))), dtype=bool)
    for name in names:
        fired |= trig[name]
    return fired


# --- the CE track ------------------------------------------------------------------

def _mag(vector):
    c = vector.fCoordinates
    return np.sqrt(c.fX ** 2 + c.fY ** 2 + c.fZ ** 2)


def ce_track_arrays(a: dict, pdg: int) -> dict[str, np.ndarray]:
    """One entry per event of the CE track's quantities, from the arrays `a`
    (events * tracks ...) keyed "trk.pdg", "trk.nhits", "trk.nactive",
    "trk.fitcon", "trksegs", "trksegpars_lh", "trkmcsim" (whichever branch they
    were read from). Returns has (a CE track exists), p, nactive, nhits,
    fitcon, t0err, momerr; NaN (nactive and nhits 0) where there is none."""
    import awkward as ak

    segs = a["trksegs"]
    front = (segs.sid == SID_TT_FRONT) & (segs.mom.fCoordinates.fZ > 0)
    has_front = ak.any(front, axis=-1)
    ifront = ak.argmax(ak.values_astype(front, np.int8), axis=-1, keepdims=True)
    seg = ak.firsts(segs[ifront], axis=-1)
    par = ak.firsts(a["trksegpars_lh"][ifront], axis=-1)
    sim0 = ak.firsts(a["trkmcsim"], axis=-1)
    primary = ak.fill_none(sim0.prirel["_rel"] == SAME, False)
    good = (a["trk.pdg"] == pdg) & has_front & primary
    nact = ak.where(good, a["trk.nactive"], -1)
    ibest = ak.argmax(nact, axis=-1, keepdims=True)
    has = ak.to_numpy(ak.fill_none(ak.firsts(good[ibest], axis=-1), False)).astype(bool)

    def best(x, fill=np.nan):
        v = ak.fill_none(ak.firsts(x[ibest], axis=-1), fill)
        return np.where(has, ak.to_numpy(v).astype(float), fill)

    return {"has": has, "p": best(_mag(seg.mom)),
            "nactive": best(a["trk.nactive"], 0.0), "nhits": best(a["trk.nhits"], 0.0),
            "fitcon": best(a["trk.fitcon"]), "t0err": best(par.t0err),
            "momerr": best(seg.momerr)}


def levels(d: dict, pmin: float, nactive_reco: float, nactive_loose: float,
           min_active_frac: float, min_fitcon: float, max_t0err: float,
           max_momerr: float) -> dict[str, np.ndarray]:
    """Boolean per-event arrays of the Offline levels for `d` (ce_track_arrays),
    plus "box": a CE track passing the box cuts at any nactive."""
    found = d["has"]
    with np.errstate(invalid="ignore"):
        ptrk = found & (d["p"] > pmin)
        reco = ptrk & (d["nactive"] >= nactive_reco)
        loose = ptrk & (d["nactive"] >= nactive_loose)
        factive = d["nactive"] / np.maximum(d["nhits"], 1)
        box = ((factive > min_active_frac) & (d["fitcon"] > min_fitcon)
               & (d["t0err"] < max_t0err) & (d["momerr"] < max_momerr))
    return {"found": found, "reco": reco, "loose": loose,
            "quality": reco & box, "box": found & box}


# --- reading -----------------------------------------------------------------------

def load_events(path: Path, pdg: int, branch: str, trigger_names: list[str],
                with_track: bool = True) -> dict:
    """Per event of one file: run, subrun, event and trig ({path: bool array}),
    and with `with_track` the ce_track_arrays of `branch`."""
    tree = open_tree(path)
    check_trigger_branches(tree, path, trigger_names)
    names = {key.rsplit("/", 1)[-1] for key in tree.keys()}
    absent = [leaf for leaf in ID_LEAVES if leaf not in names]
    if absent:
        raise NtupleError(f"{path.name}: missing branch(es) {', '.join(absent)}")
    wanted = list(ID_LEAVES)
    if with_track:
        leaves = [branch + leaf for leaf in BRANCH_LEAVES]
        # the MC truth of the track branch: <b>mcsim, <b>segsmc not needed here
        missing = [n for n in leaves if n not in names]
        if missing:
            raise NtupleError(f"{path.name}: track branch '{branch}' lacks "
                              f"{', '.join(missing)} (needs a simulated EventNtuple)")
        wanted += leaves
    batch = tree.arrays(filter_name=wanted, library="ak")
    out: dict = {name: np.asarray(batch[name]).astype(np.int64) for name in ID_LEAVES}
    if with_track:
        renamed = {"trk" + leaf: batch[branch + leaf] for leaf in BRANCH_LEAVES}
        out.update(ce_track_arrays(renamed, pdg))
    decisions = tree.arrays(filter_name=[TRIGGER_PREFIX + p for p in trigger_names],
                            library="np") if trigger_names else {}
    out["trig"] = {p: np.asarray(decisions[TRIGGER_PREFIX + p], dtype=bool)
                   for p in trigger_names}
    return out


def concat_events(parts: list[dict]) -> dict:
    keys = [k for k in parts[0] if k != "trig"]
    d = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    d["trig"] = {n: np.concatenate([p["trig"][n] for p in parts])
                 for n in parts[0]["trig"]}
    return d


# --- the analysis ------------------------------------------------------------------

def count_all(d: dict, lv: dict[str, np.ndarray], names: list[str]) -> dict:
    """Counts of events at each level, and with the trigger."""
    out = {"n_events": int(len(d["run"]))}
    for level in LEVELS:
        out[level] = int(lv[level].sum())
    if names:
        fired = or_decision(d["trig"], names)
        out["trig_all"] = int(fired.sum())
        out["joint"] = {level: int((fired & lv[level]).sum()) for level in LEVELS}
    return out


METRICS = ("n_events", "n_found", "n_reco", "n_loose", "n_quality",
           "found_eff", "found_eff_err", "reco_eff", "reco_eff_err",
           "loose_eff", "loose_eff_err", "quality_eff", "quality_eff_err",
           "n_trig_all", "trig_all_eff", "trig_all_eff_err",
           "n_joint", "joint_eff", "joint_eff_err",
           "trig_given_reco_eff", "trig_given_reco_eff_err")


def efficiency_metrics(c: dict) -> dict[str, float]:
    """METRICS from the counts. The trigger ones are -1 when no trigger_paths
    were given."""
    n = c["n_events"]
    m = {"n_events": float(n), "n_found": float(c["found"]),
         "n_reco": float(c["reco"]), "n_loose": float(c["loose"]),
         "n_quality": float(c["quality"])}
    for level in LEVELS:
        m[f"{level}_eff"], m[f"{level}_eff_err"] = binomial(c[level], n)
    if "trig_all" in c:
        m["n_trig_all"] = float(c["trig_all"])
        m["trig_all_eff"], m["trig_all_eff_err"] = binomial(c["trig_all"], n)
        joint = c["joint"]["reco"]
        m["n_joint"] = float(joint)
        m["joint_eff"], m["joint_eff_err"] = binomial(joint, n)
        m["trig_given_reco_eff"], m["trig_given_reco_eff_err"] = \
            binomial(joint, c["reco"])
    else:
        for name in METRICS[13:]:
            m[name] = -1.0
    return m


def level_kwargs(params: dict) -> dict:
    return dict(pmin=params["pmin"], nactive_reco=params["nactive_reco"],
                nactive_loose=params["nactive_loose"],
                min_active_frac=params["min_active_frac"],
                min_fitcon=params["min_fitcon"], max_t0err=params["max_t0err"],
                max_momerr=params["max_momerr"])


def run(context: RunContext) -> RunOutcome:
    params = context.params
    try:
        names = parse_or_expression(params["trigger_paths"])
        branch = params["track_branch"].strip()
        if not _NAME.match(branch):
            raise NtupleError(f"track_branch '{branch}' is not a branch name")
        parts = [load_events(p, int(params["pdg"]), branch, names)
                 for p in context.input_paths]
    except NtupleError as exc:
        return RunOutcome(error=str(exc))
    d = concat_events(parts)
    if len(d["run"]) == 0:
        return RunOutcome(error="the ntuple(s) have no events")
    lv = levels(d, **level_kwargs(params))
    counts = count_all(d, lv, names)
    extra = {"track_branch": branch, "pdg": int(params["pdg"]),
             "trigger_paths": names,
             **({"joint": counts["joint"]} if names else {}),
             **({"per_file": [{"file": str(p), "n_events": len(x["run"])}
                              for p, x in zip(context.input_paths, parts)]}
                if len(parts) > 1 else {})}
    return RunOutcome(metrics=efficiency_metrics(counts), extra=extra)


def summarize(m: dict[str, float]) -> str:
    text = (f"of {m['n_events']:g} events: found {m['found_eff']:.4g}, reco "
            f"{m['reco_eff']:.4g} +- {m['reco_eff_err']:.2g}, loose "
            f"{m['loose_eff']:.4g}, quality {m['quality_eff']:.4g}")
    if m["trig_all_eff"] >= 0:
        text += (f"; trigger accepted {m['trig_all_eff']:.4g}, of reco events "
                 f"{m['trig_given_reco_eff']:.4g} +- {m['trig_given_reco_eff_err']:.2g}")
    return text + " (joint counts per level in metadata.joint)."


SPEC = AnalysisSpec(
    name="offline_efficiency_ntuple",
    input_kind="root_file",
    combines_files=True,
    run=run,
    description=(
        "Offline reconstruction efficiency from simulated signal EventNtuple "
        "file(s): the share of events with a truth-matched CE track (found), "
        "above pmin with enough active hits (reco, loose) and passing "
        "TrkQual-input box cuts (quality), and with trigger_paths the trigger "
        "efficiency overall and given a reco track (trig_<path> branches). "
        "Binomial errors. No job is run."
    ),
    metrics=METRICS,
    parameters=(
        ParamSpec(
            name="trigger_paths", default="", kind="text", allow_empty=True,
            description="One trigger path or an OR of paths joined by '|' (or "
                        "','), e.g. 'apr_TrkDe_80m70p | cpr_TrkDe_80m70p' (trig_ "
                        "prefix optional). Empty: no trigger metrics (they read "
                        "-1)."),
        ParamSpec(
            name="pdg", default=11, kind="number",
            description="PDG id of the signal track's fit (trk.pdg): 11 for "
                        "e- (CE), -11 for e+."),
        ParamSpec(
            name="pmin", default=75.0, minimum=0.0,
            description="Momentum at TT_Front above which a found track is "
                        "reco/loose (MeV/c)."),
        ParamSpec(
            name="nactive_reco", default=15, minimum=0.0,
            description="Active hits a found track needs for the reco level "
                        "(and so for quality and trig_given_reco)."),
        ParamSpec(
            name="nactive_loose", default=10, minimum=0.0,
            description="Active hits a found track needs for the loose level."),
        ParamSpec(
            name="min_active_frac", default=0.8, minimum=0.0, maximum=1.0,
            description="Quality: nactive/nhits must exceed this."),
        ParamSpec(
            name="min_fitcon", default=1e-3, minimum=0.0,
            description="Quality: the fit consistency (trk.fitcon) must exceed this."),
        ParamSpec(
            name="max_t0err", default=0.9, minimum=0.0,
            description="Quality: the t0 uncertainty (ns, at the track's "
                        "TT_Front segment) must be below this."),
        ParamSpec(
            name="max_momerr", default=0.5, minimum=0.0,
            description="Quality: the momentum uncertainty at TT_Front "
                        "(MeV/c) must be below this."),
        ParamSpec(
            name="track_branch", default="trk", kind="text",
            description="The track branch to read, whose leaves <b>.pdg, "
                        "<b>.nhits, <b>.nactive, <b>.fitcon, <b>segs, "
                        "<b>segpars_lh and <b>mcsim are used (e.g. 'trk', or a "
                        "branch of selected tracks)."),
    ),
    summarize=summarize,
    input_hint=(
        "Simulated signal EventNtuple file(s) with MC truth (trkmcsim) and, "
        "for the trigger metrics, trig_<path> branches, e.g. "
        "nts.mu2e.CeMLeadingLogMix1BB.<version>.root; pass data_files for "
        "several, combined into one result."
    ),
)
