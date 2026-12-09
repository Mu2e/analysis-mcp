"""The cosmic background measured from cosmic EventNtuple files.

The cosmic sample is made with the same digitization, pileup and
reconstruction as the CE mix: the official cosmic mix (CosmicSignalMix1BB
for CeMLeadingLogMix1BB, same configuration), or a per-design study's own
cosmic ntuples, split into weighted streams. Its events go through the same
cuts and time window as the CE; the tracks a cosmic made are the cosmic
background.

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
add. An event's weight is the FamilySplit weight where its file stores one
(a split sample), else 1.
"""

import glob
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .provenance import dataset_of
from .tune import COSMIC_FLAT_MEV

# The cosmic_source value that reads no sample: the flat rate.
COSMIC_RATE = "rate"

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
# Production's cosmic jobs run with (JobConfig/cosmic/prolog.fcl). A file
# that stores this weight is a split sample and is counted with it: counted
# 1 per event it would overstate the rate (by ~100 for the cosmic streams).
# The stripped copy (event % stride == 0) weighs 1 minus its families'
# weights (Mu2e/Offline#2154): 0 or negative when they add up to 1 or more.
# Such a copy is kept and summed, so each input event still counts 1.
SPLIT_WEIGHT = "FamilySplit"
FAMILY_STRIDE = 4000
# What load_sample keeps of each file's selected events.
SAMPLE_KEYS = ("p", "t", "origin", "run", "subrun", "event")


def load_sample(groups: dict[str, list[Path]], reduce) -> dict:
    """A cosmic sample from its files grouped by dataset (dataset_groups):
    each file's selected events (reduce(path), reduce_data's output), their
    event weight w (the FamilySplit weight where the file stores one, else
    1) and rate weight (w over the livetime of their dataset, per second;
    datasets add), and the label their errors are grouped by: copies of one
    input event share one."""
    # Every dataset's livetime first: a file that stores none is refused
    # before the long read.
    livetimes = {dataset: read_livetime(paths) for dataset, paths in groups.items()}
    parts, datasets = [], {}
    for index, (dataset, paths) in enumerate(groups.items()):
        lt = livetimes[dataset]
        if lt["n_subruns"] == 0:
            raise CosmicError(f"{dataset}: its files list no subruns, so there "
                              "is no livetime to divide by")
        sum_all_w, n_all, n_events, n_split = 0.0, 0, 0, 0
        for path in paths:
            sel = reduce(path)
            n_events += int(sel["n_events"])
            part = {k: np.asarray(sel[k]) for k in SAMPLE_KEYS}
            split = sel["weights"].get(SPLIT_WEIGHT)
            if split is None:
                w = np.ones(len(part["p"]))
                family = part["event"].astype(np.int64)
                sum_all_w += int(sel["n_events"])
                n_all += int(sel["n_events"])
            else:
                w = split.astype(np.float64)[sel["row"]]
                bad = ~np.isfinite(w)
                if bad.any():
                    raise CosmicError(
                        f"{path.name}: {int(bad.sum())} of {len(w)} selected "
                        f"events have a {SPLIT_WEIGHT} weight that is not a "
                        f"finite number (e.g. {w[bad][0]!r})")
                family = part["event"].astype(np.int64) // FAMILY_STRIDE
                sum_all_w += float(split.sum())
                n_all += len(split)
                n_split += 1
            part.update(w=w, rate_w=w / lt["livetime_s"], family=family,
                        dataset_index=np.full(len(w), index, np.int64))
            parts.append(part)
        datasets[dataset] = {
            "n_files": len(paths), "n_subruns": lt["n_subruns"],
            "livetime_s": lt["livetime_s"], "n_events": n_events,
            # files storing the split weight, and the mean weight of an event
            "n_split_files": n_split,
            "mean_w": sum_all_w / n_all if n_all else 1.0}
    cat = {k: np.concatenate([part[k] for part in parts])
           for k in SAMPLE_KEYS + ("w", "rate_w", "family", "dataset_index")}
    _, group = np.unique(
        np.stack([cat["dataset_index"], cat["run"].astype(np.int64),
                  cat["subrun"].astype(np.int64), cat["family"]], axis=1),
        axis=0, return_inverse=True)
    ev = {k: cat[k] for k in SAMPLE_KEYS}
    ev["n_events"] = sum(ds["n_events"] for ds in datasets.values())
    return {"ev": ev, "w": cat["w"], "rate_w": cat["rate_w"],
            "dataset_index": cat["dataset_index"],
            "group": group.reshape(-1).astype(np.int64), "datasets": datasets}


def count_summary(rate_w: np.ndarray, group: np.ndarray, inside: np.ndarray) -> dict:
    """The weighted count of the events `inside` and its error: copies of one
    input event (one group) are correlated, so their weights add before
    squaring. n_eff, the effective number of tracks, is 1 / rate_rel_err**2.
    A count that is not positive (no track, or negative split weights that
    outweigh the few tracks beside them) is unmeasured: error -1, n_eff 0."""
    w, g = np.asarray(rate_w)[inside], np.asarray(group)[inside]
    sum_w = float(w.sum())
    if sum_w <= 0:
        return {"sum_w": sum_w, "rate_rel_err": -1.0, "n_eff": 0.0,
                "n_tracks": int(w.size), "max_weight_share": 0.0}
    per_group = np.bincount(g, weights=w)
    squares = float((per_group ** 2).sum())
    return {"sum_w": sum_w, "rate_rel_err": float(np.sqrt(squares) / sum_w),
            "n_eff": sum_w ** 2 / squares, "n_tracks": int(w.size),
            "max_weight_share": float(w.max() / sum_w)}


# --- the shape factor ---------------------------------------------------------

# Where cosmic tracks are counted to measure the 100-110 MeV/c rate with more
# statistics: counted cosmics lie in about 80-140 MeV/c, and 90-130 holds
# about 3 times the tracks of 100-110.
COUNT_WINDOW = (90.0, 130.0)


def in_window(p, window: tuple) -> np.ndarray:
    """Which momenta lie in window [low, high)."""
    return (np.asarray(p) >= window[0]) & (np.asarray(p) < window[1])


def check_windows(count_window: tuple, p_window: tuple) -> None:
    """The count window must be finite and contain p_window."""
    (lo, hi), (p_lo, p_hi) = count_window, p_window
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= p_lo < p_hi <= hi):
        raise CosmicError(
            f"count_window {lo:g},{hi:g} must be finite and contain p_window "
            f"{p_lo:g},{p_hi:g}: the shape factor is the share of its tracks "
            "that fall in p_window")


def window_top(rate_w, p, counts, low: float, share: float) -> float:
    """A count window's top taken from the sample: the momentum below which
    `share` of the counted rate at or above `low` lies (the first counted
    momentum at which the rate summed up from `low` reaches that share).
    Counted cosmics end in a thin tail, the top 5% above 90 MeV/c (130-140 at
    the nominal field), that a quadratic does not follow and that moves with
    the DS field; a share of 0.95 ends the window before it wherever it is."""
    rate_w, p = np.asarray(rate_w, np.float64), np.asarray(p, np.float64)
    above = np.asarray(counts, bool) & (p >= low)
    if not above.any():
        raise CosmicError(
            f"no track passed the cuts at or above {low:g} MeV/c, count_window's "
            "low edge: its top is a share of those tracks. Read more files")
    order = np.argsort(p[above])
    momenta, summed = p[above][order], np.cumsum(rate_w[above][order])
    # not searchsorted: a negative weight (a stripped split event) makes the
    # running sum dip, so it need not be sorted
    reached = summed >= share * summed[-1]
    return float(momenta[int(np.argmax(reached)) if reached.any() else -1])


def shape_factor(rate_w, group, in_count, in_p, p_width: float) -> dict:
    """The shape factor S: the share of the count window's cosmic rate that
    falls in p_window (a subset of it), per MeV/c of p_window, so the rate in
    p_window is R(count window) x S. Rate weights make datasets combine as
    rates; for one dataset the livetime cancels. The error groups copies of
    one input event, as count_summary does: with r = A/B,
    var(r) = sum over groups (a_g - r b_g)^2 / B^2."""
    n_count, n_p = int(np.sum(in_count)), int(np.sum(in_p))
    if n_p == 0:
        raise CosmicError(
            f"no track of the {n_count} in the count window is in p_window: "
            "the shape factor is unmeasured, not zero. Read more files")
    a_g, b_g = _grouped_rates(rate_w, group, in_count, in_p)
    ratio = a_g.sum() / b_g.sum()
    return {"value": float(ratio / p_width),
            "rel_err": float(np.sqrt(((a_g - ratio * b_g) ** 2).sum()) / a_g.sum()),
            "n_tracks_count": n_count, "n_tracks_p": n_p}


def _grouped_rates(rate_w, group, in_count, in_p) -> tuple[np.ndarray, np.ndarray]:
    """The rate in p_window and in the count window per input event (group)."""
    rate_w, group = np.asarray(rate_w, np.float64), np.asarray(group)
    size = int(group.max()) + 1
    return (np.bincount(group[in_p], weights=rate_w[in_p], minlength=size),
            np.bincount(group[in_count], weights=rate_w[in_count], minlength=size))


def shape_closure(rate_w, group, in_count, in_p, p_width: float,
                  reference: float, reference_rel_err: float) -> dict:
    """A sample's own shape factor against the one its count is scaled by.

    value: the sample's S (0 when no track is in p_window), rel_err its
    grouped error (-1 at 0). pull: (sample share - reference share) over the
    spread the sample's share would have if the reference held (the grouped
    formula at the reference share, so it is defined at 0 tracks), and the
    reference's own error in quadrature (left out when it is unknown, -1).
    The p_window tracks are a subset of the count window's, so this is the
    conditional test; comparing the direct and the scaled rate as if they
    were independent would overstate the spread.
    """
    a_g, b_g = _grouped_rates(rate_w, group, in_count, in_p)
    a, b = a_g.sum(), b_g.sum()
    share, ref = a / b, reference * p_width
    var = ((a_g - ref * b_g) ** 2).sum() / b ** 2
    if reference_rel_err >= 0:
        var += (ref * reference_rel_err) ** 2
    rel_err = float(np.sqrt(((a_g - share * b_g) ** 2).sum()) / a) if a > 0 else -1.0
    return {"value": float(share / p_width), "rel_err": rel_err,
            "pull": float((share - ref) / np.sqrt(var))}


# --- the shape fit -------------------------------------------------------------

# The fit: a quadratic in momentum over the count window, and its checks in
# bins of this width (MeV/c), against a cubic.
SHAPE_FIT_DEGREE = 2
SHAPE_FIT_BIN_MEVC = 5.0
# Fewer input events than this in the count window cannot fix a quadratic.
SHAPE_FIT_MIN_EVENTS = 3


def shape_kernel(count_window: tuple, p_window: tuple, degree: int = SHAPE_FIT_DEGREE):
    """g(p) such that the mean of g over the count window's tracks is the
    share in p_window of their density projected onto polynomials of
    `degree` (Legendre series in x, the momentum mapped onto [-1, 1]): an
    unbinned polynomial fit that is a weighted count, so it needs no
    optimizer and its error is exact. With f(x) = sum_k a_k P_k(x) and
    a_k = (2k + 1)/2 mean(P_k), the share is sum_k a_k I_k, I_k the integral
    of P_k over p_window, so g = sum_k (2k + 1)/2 I_k P_k."""
    from numpy.polynomial import legendre

    lo, hi = count_window

    def x_of(p):
        return 2.0 * (np.asarray(p, np.float64) - lo) / (hi - lo) - 1.0

    xa, xb = x_of(p_window[0]), x_of(p_window[1])
    coef = []
    for k in range(degree + 1):
        anti = legendre.legint(np.eye(degree + 1)[k][:k + 1])
        coef.append((2 * k + 1) / 2 * (legendre.legval(xb, anti) - legendre.legval(xa, anti)))
    return lambda p: legendre.legval(x_of(p), coef)


def _ratio_pull(a_g: np.ndarray, b_g: np.ndarray) -> float:
    """A/B over its grouped error (the formula of shape_factor); 0 when A and
    its spread are 0, -1 when only the spread is 0 (undefined)."""
    a, b = a_g.sum(), b_g.sum()
    var = ((a_g - a / b * b_g) ** 2).sum() / b ** 2
    if var > 0:
        return float(a / b / np.sqrt(var))
    return 0.0 if a == 0 else -1.0


def _positive_bins(expect: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The bins of the fit's chi2, each bin of a non-positive expected rate
    joined to its neighbour (the one below; above for the first), lowest
    first, while a bin would stay free. With few tracks the quadratic dips
    below zero over the window's top bin by less than its own error (2 in
    100 samples of 90 tracks); that is noise, and the fitted rate is good."""
    expect, seen = list(expect), list(seen)
    while min(expect) <= 0 and len(expect) > SHAPE_FIT_DEGREE + 2:
        low = int(np.argmin(expect))
        into = low - 1 if low > 0 else 1
        expect[into] += expect[low]
        seen[into] += seen[low]
        del expect[low], seen[low]
    return np.array(expect), np.array(seen)


def shape_fit(rate_w, group, p, in_count, count_window: tuple, p_window: tuple) -> dict:
    """The rate in p_window from the count window's tracks and their own
    shape: a quadratic fitted to them (shape_kernel), read as its average
    over p_window. Copies of one input event (one group) share an error
    group, as in count_summary.

    rate: per s per MeV/c of p_window, the weighted count sum(w g) over the
    width, with rate_rel_err its grouped error; value: the fitted shape
    factor (per MeV/c), with rel_err. The checks, for a shape a quadratic
    does not follow: chi2 and ndf of the fit in SHAPE_FIT_BIN_MEVC bins
    (Pearson, each bin's variance its expected rate times the sample's
    effective weight, so empty bins count; a bin the quadratic is negative
    over joins its neighbour, and chi2 is -1 with ndf 0 when that would
    leave no bin free; about 1.2-1.6 per degree of freedom for a sample
    the quadratic describes, as the fit is a projection, a chi2 minimum
    only for a flat spectrum); cubic_pull, the cubic's share
    minus the quadratic's over its grouped error; closure_pull, the direct
    share of p_window minus the fit's over its grouped error (one ratio, so
    the two shares' correlation is in it). A pull is -1 when undefined."""
    rate_w = np.asarray(rate_w, np.float64)[in_count]
    group, p = np.asarray(group)[in_count], np.asarray(p, np.float64)[in_count]
    n_events = np.unique(group).size
    if n_events < SHAPE_FIT_MIN_EVENTS:
        raise CosmicError(
            f"the shape fit needs tracks from at least {SHAPE_FIT_MIN_EVENTS} input "
            f"events in count_window, and found {n_events}: read more files, or "
            "scale by the table's shape factor (shape_method factor)")
    _, group = np.unique(group, return_inverse=True)

    def per_group(weights):
        return np.bincount(group, weights=weights)

    p_width = p_window[1] - p_window[0]
    g2 = shape_kernel(count_window, p_window)(p)
    a_g, b_g = per_group(rate_w * g2), per_group(rate_w)
    a, b = a_g.sum(), b_g.sum()
    if a <= 0:
        raise CosmicError(
            f"the fitted shape puts no rate in p_window ({a / b:.3g} of the count "
            "window's): the quadratic does not describe these tracks; read more "
            "files, or scale by the table's shape factor (shape_method factor)")
    share = a / b
    g3 = shape_kernel(count_window, p_window, SHAPE_FIT_DEGREE + 1)(p)
    in_p = (p >= p_window[0]) & (p < p_window[1])
    lo, hi = count_window
    edges = np.linspace(lo, hi, max(int(round((hi - lo) / SHAPE_FIT_BIN_MEVC)), 4) + 1)
    expect = np.array([(rate_w * shape_kernel(count_window, (e0, e1))(p)).sum()
                       for e0, e1 in zip(edges[:-1], edges[1:])])
    expect, seen = _positive_bins(expect, np.histogram(p, edges, weights=rate_w)[0])
    w_eff = (b_g ** 2).sum() / b
    chi2, ndf = -1.0, 0
    if np.all(expect > 0):
        chi2 = float(((seen - expect) ** 2 / (expect * w_eff)).sum())
        ndf = int(expect.size - (SHAPE_FIT_DEGREE + 1))
    return {"rate": float(a / p_width),
            "rate_rel_err": float(np.sqrt((a_g ** 2).sum()) / a),
            "value": float(share / p_width),
            "rel_err": float(np.sqrt(((a_g - share * b_g) ** 2).sum()) / a),
            "chi2": chi2, "ndf": ndf,
            "cubic_pull": _ratio_pull(per_group(rate_w * (g3 - g2)), b_g),
            "closure_pull": _ratio_pull(per_group(rate_w * (in_p - g2)), b_g)}


@dataclass(frozen=True)
class ShapeFactor:
    """A measured shape factor, for cut set `cut_set`'s default selection,
    on the cosmic sample `sample`."""
    cut_set: str
    count_window: tuple
    p_window: tuple
    value: float           # per MeV/c of p_window
    rel_err: float
    sample: str
    measured: str          # date and the cosmic_shape run that reproduces it


# Measured shape factors, oldest first. Add-only: a row holds for its cut
# set's default selection and for samples like its own (the same field and
# geometry away from the target); a better measurement is a new row, and the
# last matching row wins.
SHAPE_FACTORS: tuple = (
    # 279 of 888 counted tracks in 100-110; a Mu2eBO nominal point's own
    # sample gives 0.0322 +- 0.0036.
    ShapeFactor("run1a_v01", (90.0, 130.0), (100.0, 110.0), value=0.03142,
                rel_err=0.0496,
                sample="nts.mu2e.CosmicSignalOnSpill.MDC2025be_best_v1_5.root",
                measured="2026-12-01, cosmic_shape with its defaults on all 500 files"),
    # 279 of 938: 90-140 counts 6% more tracks than 90-130 (none are counted
    # above 140 MeV/c). Not lower than 90: below it, split per-design samples
    # hold rare unsplit tracks of weight about 1 that make their count noisy.
    ShapeFactor("run1a_v01", (90.0, 140.0), (100.0, 110.0), value=0.02974,
                rel_err=0.0502,
                sample="nts.mu2e.CosmicSignalOnSpill.MDC2025be_best_v1_5.root",
                measured="2026-12-02, cosmic_shape with count_window 90,140 on all "
                         "500 files"),
)


def find_shape_factor(cut_set: str, count_window: tuple,
                      p_window: tuple) -> ShapeFactor | None:
    """The last row of SHAPE_FACTORS for this cut set and windows, or None."""
    key = (cut_set, tuple(count_window), tuple(p_window))
    rows = [r for r in SHAPE_FACTORS if (r.cut_set, r.count_window, r.p_window) == key]
    return rows[-1] if rows else None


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
