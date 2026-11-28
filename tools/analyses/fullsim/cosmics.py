"""The cosmic background measured from cosmic EventNtuple files.

The CE mix (e.g. CeMLeadingLogMix1BB) has a cosmic counterpart made with the
same digitization, pileup and reconstruction (CosmicSignalMix1BB, same
configuration); a per-design study may bring its own cosmic ntuples instead,
split into weighted streams. Their events go through the same cuts and time
window as the CE; the tracks a cosmic made are the cosmic background.

Every file's livetime is the one its ntuple stores per subrun
(EventNtuple/subrunNtuple cosmicLivetime), summed over the subruns read.
Stage 2 recomputes it from the events it resampled, so it is right for any
events per job. Samples made before the Offline fix of 2026-08-24 (52ff4a0d)
store one that is too low (an integer division in
Mu2eProductMixer::endSubRun: the official MDC2025be cosmic mixes by 22%),
and ntuples older than EventNtuple 6.17 store none and are refused.

A sample is one or more datasets (the file name without its sequencer).
Each is one part of the cosmic flux with its own livetime, so each event
counts its weight over its own dataset's livetime and the datasets' rates
add. The weight is one the ntuple stores per event (FamilySplit for a split
sample), 1 when none is named.
"""

import glob
import re
from pathlib import Path

import numpy as np

from .provenance import dataset_of
from .tune import COSMIC_FLAT_MEV

# cosmic_source values.
COSMIC_AUTO = "auto"
COSMIC_RATE = "rate"

# The cosmic mix datasets tried, in order, for a CE mix with mix suffix
# <mix> (e.g. Mix1BB): CosmicSignal<mix> is MDC2025's, CosmicCRYAll<mix>
# Run-1B's.
COSMIC_DESCRIPTIONS = ("CosmicSignal", "CosmicCRYAll")
MIX_SUFFIX = re.compile(r"(Mix[\w-]+)$")

# shape values: flat at the count in COSMIC_FLAT_RANGE, or as measured.
SHAPE_FLAT = "flat"
SHAPE_MEASURED = "measured"
# Where the flat rate is counted (MeV/c), [lo, hi): pyfitter's fit range
# (in_mom_range), the region the signal window is scanned in; the same
# range cut_mode="optimize" keeps the cosmic mix's tracks in
# (tune.cosmic_rows).
COSMIC_FLAT_RANGE = COSMIC_FLAT_MEV
# The 90% CL Poisson upper limit on a mean when nothing is seen: the floor
# on the count the flat rate uses, so a window never looks background-free
# for want of cosmic statistics, and the rate never falls as tracks are
# added (one or two tracks count as 2.303 too).
ZERO_COUNT_UPPER_LIMIT = 2.303

class CosmicError(RuntimeError):
    """The cosmic sample cannot be used, worded for the caller."""


# --- datasets and their stored livetime ---------------------------------------

# Per-subrun records of an EventNtuple file: run and subrun numbers and the
# cosmic livetime the job stored for that subrun.
SUBRUN_TREE = "EventNtuple/subrunNtuple"
LIVETIME_LEAF = "cosmicLivetime"
# Samples made before this Offline fix (52ff4a0d) store a livetime that is
# too low: zero, or about 22% low for the official MDC2025be cosmic mixes.
LIVETIME_FIX = "the Offline fix of 2026-08-24"


def dataset_groups(paths: list[Path]) -> dict[str, list[Path]]:
    """The files grouped by dataset (the file name without its sequencer),
    each group sorted by name, the datasets sorted. A dataset is one part of
    the cosmic flux with its own livetime: different datasets add their
    rates, so two that differ only in configuration (the same sample twice)
    are refused, as is a file whose name says no dataset."""
    groups: dict[str, list[Path]] = {}
    for path in paths:
        dataset = dataset_of(Path(path).name)
        if dataset is None:
            raise CosmicError(
                f"{Path(path).name} is not a Mu2e file name (tier.owner."
                "description.configuration.sequencer.format), so the cosmic "
                "sample it belongs to is unknown: each dataset is counted "
                "against its own livetime")
        groups.setdefault(dataset, []).append(Path(path))
    seen: dict[tuple, str] = {}
    for dataset in sorted(groups):
        tier, owner, description, _configuration, fmt = dataset.split(".")
        other = seen.setdefault((tier, owner, description, fmt), dataset)
        if other != dataset:
            raise CosmicError(
                f"{other} and {dataset} differ only in configuration: the same "
                "sample twice, whose rates would be added as if they were "
                "different parts of the cosmic flux; pass one of them")
    return {d: sorted(groups[d], key=lambda p: p.name) for d in sorted(groups)}


def read_livetime(paths: list[Path]) -> dict:
    """The livetime of one dataset's files: the cosmicLivetime the ntuples
    store per subrun, summed over the subruns read. A subrun listed twice,
    a file storing none, or a stored value that is not a positive number is
    refused, naming the file."""
    import uproot

    first_file: dict[tuple[int, int], Path] = {}
    total = 0.0
    for path in paths:
        try:
            rootfile = uproot.open(path)
        except Exception as exc:
            raise CosmicError(f"{path}: cannot be opened as a ROOT file ({exc})")
        with rootfile:
            try:
                tree = rootfile[SUBRUN_TREE]
            except KeyError:
                tree = None
            leaves = ({k.rsplit("/", 1)[-1] for k in tree.keys()}
                      if tree is not None else set())
            if LIVETIME_LEAF not in leaves:
                raise CosmicError(
                    f"{path.name}: no stored cosmic livetime ({SUBRUN_TREE} "
                    f"{LIVETIME_LEAF}); ntuples older than EventNtuple 6.17 "
                    "have none")
            cols = tree.arrays(["run", "subrun", LIVETIME_LEAF], library="np")
        livetime = cols[LIVETIME_LEAF].astype(np.float64)
        bad = ~np.isfinite(livetime) | (livetime <= 0)
        if bad.any():
            raise CosmicError(
                f"{path.name}: subrun {int(cols['subrun'][bad][0])} stores a "
                f"cosmic livetime of {livetime[bad][0]:g} s; samples made "
                f"before {LIVETIME_FIX} store a wrong one")
        for key in zip(cols["run"].tolist(), cols["subrun"].tolist()):
            if key in first_file:
                raise CosmicError(
                    f"run {key[0]} subrun {key[1]} is listed twice (in "
                    f"{first_file[key].name} and {path.name}): its livetime "
                    "would be counted twice. Pass each file once (a recovery "
                    "output next to the original?)")
            first_file[key] = path
        total += float(livetime.sum())
    return {"livetime_s": total, "n_subruns": len(first_file)}


# --- event weights, the sample and its errors ---------------------------------

# The weight FamilySplitSource gives each copy of an input event, and how it
# numbers them: copies of one input event share event // stride. Both are
# FHiCL settings of that source (weightLabel, stride); these are the ones
# Production's cosmic jobs run with (JobConfig/cosmic/prolog.fcl). Counted
# unweighted, such a sample overstates the rate (by ~100 for the split
# cosmic streams).
SPLIT_WEIGHT = "FamilySplit"
FAMILY_STRIDE = 4000
# What load_sample keeps of each file's selected events.
SAMPLE_KEYS = ("p", "t", "origin", "run", "subrun", "event")


def load_sample(groups: dict[str, list[Path]], weight: str, reduce) -> dict:
    """A cosmic sample from its files grouped by dataset (dataset_groups):
    each file's selected events (reduce(path), reduce_data's output), their
    event weight w (the stored weight named `weight`, 1 when none is named)
    and rate weight (w over the livetime of their dataset, per second;
    datasets add), and the label their errors are grouped by: copies of one
    input event (FamilySplit) share one."""
    # Every dataset's livetime first: a file that stores none is refused
    # before the long read.
    livetimes = {dataset: read_livetime(paths) for dataset, paths in groups.items()}
    parts, datasets = [], {}
    for index, (dataset, paths) in enumerate(groups.items()):
        lt = livetimes[dataset]
        if lt["n_subruns"] == 0:
            raise CosmicError(f"{dataset}: its files list no subruns, so there "
                              "is no livetime to divide by")
        sum_all_w, n_all, n_events = 0.0, 0, 0
        for path in paths:
            sel = reduce(path)
            n_events += int(sel["n_events"])
            stored = sel["weights"]
            if weight:
                if weight not in stored:
                    raise CosmicError(
                        f"{path.name}: its events carry no '{weight}' weight; "
                        f"the file has: {', '.join(stored) or 'none'}. Name one "
                        "of those, or leave the weight empty for an unweighted "
                        "sample")
                all_w = stored[weight].astype(np.float64)
                w = all_w[sel["row"]]
                bad = ~np.isfinite(w) | (w <= 0)
                if bad.any():
                    raise CosmicError(
                        f"{path.name}: {int(bad.sum())} of {len(w)} selected "
                        f"events have a '{weight}' weight that is not a finite "
                        f"positive number (e.g. {w[bad][0]!r})")
                sum_all_w += float(all_w.sum())
                n_all += len(all_w)
            else:
                split = stored.get(SPLIT_WEIGHT, np.ones(0))
                if np.any(split != 1.0):
                    raise CosmicError(
                        f"{path.name} is a split sample: its events carry "
                        f"{SPLIT_WEIGHT} weights other than 1 (e.g. "
                        f"{split[split != 1.0][0]:g}), so counting each event "
                        "once would overstate the rate; set the weight to "
                        f"'{SPLIT_WEIGHT}'")
                w = np.ones(len(sel["p"]))
            part = {k: np.asarray(sel[k]) for k in SAMPLE_KEYS}
            part.update(w=w, rate_w=w / lt["livetime_s"],
                        dataset_index=np.full(len(w), index, np.int64))
            parts.append(part)
        datasets[dataset] = {
            "n_files": len(paths), "n_subruns": lt["n_subruns"],
            "livetime_s": lt["livetime_s"], "n_events": n_events,
            "mean_w": sum_all_w / n_all if n_all else 1.0}
    cat = {k: np.concatenate([part[k] for part in parts])
           for k in SAMPLE_KEYS + ("w", "rate_w", "dataset_index")}
    stride = FAMILY_STRIDE if weight == SPLIT_WEIGHT else 1
    _, group = np.unique(
        np.stack([cat["dataset_index"], cat["run"].astype(np.int64),
                  cat["subrun"].astype(np.int64),
                  cat["event"].astype(np.int64) // stride], axis=1),
        axis=0, return_inverse=True)
    ev = {k: cat[k] for k in SAMPLE_KEYS}
    ev["n_events"] = sum(ds["n_events"] for ds in datasets.values())
    return {"ev": ev, "w": cat["w"], "rate_w": cat["rate_w"],
            "dataset_index": cat["dataset_index"],
            "group": group.reshape(-1).astype(np.int64), "datasets": datasets}


def count_summary(rate_w: np.ndarray, group: np.ndarray, inside: np.ndarray) -> dict:
    """The weighted count of the events `inside` and its error: copies of one
    input event (one group) are correlated, so their weights add before
    squaring. n_eff, the effective number of tracks, is 1 / rate_rel_err**2."""
    w, g = np.asarray(rate_w)[inside], np.asarray(group)[inside]
    if w.size == 0:
        return {"sum_w": 0.0, "rate_rel_err": -1.0, "n_eff": 0.0,
                "n_tracks": 0, "max_weight_share": 0.0}
    per_group = np.bincount(g, weights=w)
    sum_w = float(w.sum())
    squares = float((per_group ** 2).sum())
    return {"sum_w": sum_w, "rate_rel_err": float(np.sqrt(squares) / sum_w),
            "n_eff": sum_w ** 2 / squares, "n_tracks": int(w.size),
            "max_weight_share": float(w.max() / sum_w)}


def is_path_source(source: str) -> bool:
    """Whether cosmic_source names files on disk rather than a dataset:
    a path has a '/', which no SAM dataset name does."""
    return "/" in source


def cosmic_paths(source: str) -> list[Path]:
    """The EventNtuple files cosmic_source names on disk: comma-separated
    entries, each a .root file, a directory (its *.root files) or a glob;
    sorted by name and without repeats, as a dataset's files are. Two
    different paths with the same file name are refused: a copy would be
    counted twice."""
    paths: set[Path] = set()
    for entry in (e.strip() for e in source.split(",")):
        if not entry:
            continue
        path = Path(entry).expanduser()
        if glob.has_magic(entry):
            found = [Path(p) for p in glob.glob(str(path))]
        elif path.is_dir():
            found = list(path.glob("*.root"))
        elif path.is_file():
            found = [path]
        else:
            raise CosmicError(f"cosmic_source names {entry}, which does not exist")
        found = [p for p in found if p.suffix == ".root" and p.is_file()]
        if not found:
            raise CosmicError(
                f"cosmic_source names {entry}, which holds no .root files; it "
                "takes EventNtuple (nts) files, directories or globs of them")
        paths.update(found)
    if not paths:
        raise CosmicError("cosmic_source names no files")
    by_name: dict[str, list[Path]] = {}
    for path in paths:
        by_name.setdefault(path.name, []).append(path)
    repeated = {name: sorted(map(str, ps)) for name, ps in by_name.items() if len(ps) > 1}
    if repeated:
        name, where = sorted(repeated.items())[0]
        raise CosmicError(
            f"cosmic_source names {len(repeated)} file name(s) more than once "
            f"(e.g. {name} at {' and '.join(where)}); name each file once")
    return sorted(paths, key=lambda p: p.name)


def cosmic_datasets_for(input_names: list[str]) -> list[str]:
    """The cosmic mix datasets that would match CE mix files `input_names`
    (SAM file names), most likely first: same tier, owner, configuration
    and mix, description COSMIC_DESCRIPTIONS + mix."""
    datasets = {dataset_of(name) for name in input_names}
    if None in datasets or len(datasets) != 1:
        raise CosmicError(
            "cosmic_source 'auto' finds the cosmic mix from the inputs' SAM "
            "dataset, but the inputs "
            + ("are not all SAM file names" if None in datasets
               else f"come from {len(datasets)} datasets ({', '.join(sorted(datasets))})")
            + "; name the cosmic dataset in cosmic_source, or 'rate' for "
            "the flat rate")
    tier, owner, description, configuration, fmt = datasets.pop().split(".")
    mix = MIX_SUFFIX.search(description)
    if mix is None:
        raise CosmicError(
            f"cosmic_source 'auto' needs a mixed input (description "
            f"ending Mix<...>), but the inputs are {description}; name the "
            "cosmic dataset in cosmic_source, or 'rate' for the flat rate")
    return [f"{tier}.{owner}.{d}{mix.group(1)}.{configuration}.{fmt}"
            for d in COSMIC_DESCRIPTIONS]


def cosmic_counts(ev: dict, time_window: tuple[float, float]) -> np.ndarray:
    """Which reduced events are cosmic background: a cosmic made the first
    selected track, inside the time window, with a finite momentum."""
    from .eventntuple import ORIGIN_COSMIC

    t_lo, t_hi = time_window
    return ((ev["origin"] == ORIGIN_COSMIC) & (ev["t"] > t_lo) & (ev["t"] < t_hi)
            & np.isfinite(ev["p"]))


def cosmic_spectrum(p: np.ndarray, w: np.ndarray, like, shape: str,
                    unit: float) -> dict:
    """The cosmic count per bin of spectrum `like`, from the counted cosmic
    tracks' momenta `p`, each standing for `w` run events.

    flat: the weighted count S in COSMIC_FLAT_RANGE, at least
    ZERO_COUNT_UPPER_LIMIT tracks of weight `unit` (the weight one track
    carries), spread evenly per MeV/c; measured: the tracks binned as they
    are, weighted. rate_per_mev is the rate scored: for measured, S with no
    floor. upper_limit says the floor set it. For one unweighted dataset
    (every w equal to unit) this is max(n, 2.303) x weight.
    """
    lo, hi = COSMIC_FLAT_RANGE
    p, w = np.asarray(p, np.float64), np.asarray(w, np.float64)
    in_range = (p >= lo) & (p < hi)
    n_flat = int(in_range.sum())
    s = float(w[in_range].sum())
    if shape == SHAPE_FLAT:
        floor = ZERO_COUNT_UPPER_LIMIT * unit
        upper_limit = s < floor
        per_mev = max(s, floor) / (hi - lo)
        values = np.full(like.nbins, per_mev * like.width)
    elif shape == SHAPE_MEASURED:
        upper_limit = False
        per_mev = s / (hi - lo)
        values, _ = np.histogram(p, bins=like.edges(), weights=w)
    else:
        raise CosmicError(f"cosmic_shape {shape!r} must be '{SHAPE_FLAT}' or "
                          f"'{SHAPE_MEASURED}'")
    return {"values": values.astype(np.float64), "n_flat_range": n_flat,
            "upper_limit": upper_limit, "rate_per_mev": per_mev}
