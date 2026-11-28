"""The cosmic background measured from the official cosmic mix.

The CE mix (e.g. CeMLeadingLogMix1BB) has a cosmic counterpart made with the
same digitization, pileup and reconstruction (CosmicSignalMix1BB, same
configuration). Its events go through the same cuts and time window as the
CE; the tracks they leave that a cosmic made are the cosmic background, and
each stands for (on-spill time / simulated cosmic livetime) of the run.

The livetime is not read from the files' CosmicLivetime products. The S2
resampler stores them truncated by an integer division in
Mu2eProductMixer::endSubRun (zero, or up to ~25% low, for every resampled
cosmic sample from 2021 until Offline 52ff4a0d, 2026-08-24, which casts both
counts to float; samples made after it store a correct livetime), and
EventNtuple files carry none. It is computed
from what the S2 resampler was meant to store instead:

    livetime = (S2 events resampled) x (S1 livetime / S1 events generated)

The first factor is the cosmic files' dh.gencount in SAM: an S2 job's
gencount is the events it resampled (500k for CosmicCRYAll MDC2025ap), and
every later stage sums its parents'. So the gencount of a cosmic mix file's
mcs parent counts the S2 events behind it, whatever was filtered after. The
second factor, tau, is a property of the S1 CRY sample (its CRY settings
and area), measured once from its subrun products (S1_LIVETIME_PER_EVENT;
read_s1_livetime does it for a new one).
"""

import glob
import re
import struct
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

# S1 livetime per S1 generated event (s), per S1 dataset: summed
# CosmicLivetime over summed GenEventCount of its subruns.
# CosmicDSStopsCRYAll.MDC2025ab: 318 subruns (every 50th file, those on
# disk, 2026-11-19): 2.2882e-4, 0.27% rms per subrun, one CRY setting
# (area 90000 m^2, 0.05-100000 GeV).
S1_LIVETIME_PER_EVENT = {
    "sim.mu2e.CosmicDSStopsCRYAll.MDC2025ab.art": 2.2882e-4,
}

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

# The subrun products of an S1 CRY file, and their streamed layout after
# the 10-byte ROOT object header (byte count, version, checksum).
LIVETIME_BRANCH = ("mu2e::CosmicLivetime_generate__Primary./"
                   "mu2e::CosmicLivetime_generate__Primary.obj")
GENCOUNT_BRANCH = ("mu2e::GenEventCount_genCounter__Primary./"
                   "mu2e::GenEventCount_genCounter__Primary.obj")
OBJECT_HEADER = 10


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

# Per-event weights: one leaf-list branch of EventNtuple/ntuple,
# struct {int32_t nwts; float PBIWeight; float FamilySplit;}.
EVENT_TREE = "EventNtuple/ntuple"
WEIGHT_BRANCH = "evtwt."
# FamilySplitSource numbers the copies of one input event event // 4000, so
# copies share that label and their errors add linearly.
FAMILY_STRIDE = 4000
# What load_sample keeps of each file's selected events.
SAMPLE_KEYS = ("p", "t", "origin", "run", "subrun", "event")


def weight_member(members: tuple, name: str, where) -> str:
    """The member of the event-weight struct to read: `name`, if it is one."""
    if name not in members:
        raise CosmicError(
            f"{where}: its {WEIGHT_BRANCH} weights have no '{name}'; the file "
            f"has: {', '.join(members) or 'none'}. Name one of those, or leave "
            "the weight empty for an unweighted sample")
    return name


def read_event_weights(path: Path, member: str) -> dict:
    """run, subrun, event and the weight `member` (w) of every event of the
    file's EventNtuple tree."""
    import uproot

    try:
        rootfile = uproot.open(path)
    except Exception as exc:
        raise CosmicError(f"{path}: cannot be opened as a ROOT file ({exc})")
    with rootfile:
        try:
            tree = rootfile[EVENT_TREE]
        except KeyError:
            raise CosmicError(f"{path.name}: no {EVENT_TREE} tree") from None
        if WEIGHT_BRANCH not in tree.keys():
            raise CosmicError(
                f"{path.name}: {EVENT_TREE} has no {WEIGHT_BRANCH} branch, so it "
                f"carries no '{member}' weight. Is it a weighted (split) "
                "sample? Leave the weight empty for an unweighted one")
        weights = tree[WEIGHT_BRANCH].array(library="np")
        ids = tree.arrays(["run", "subrun", "event"], library="np")
    member = weight_member(tuple(weights.dtype.names or ()), member, path.name)
    return {"run": ids["run"], "subrun": ids["subrun"], "event": ids["event"],
            "w": weights[member].astype(np.float64)}


def join_weights(sel: dict, wt: dict) -> np.ndarray:
    """The weight of each selected event (sel: run, subrun, event arrays),
    looked up by (run, subrun, event) in wt."""
    lookup = dict(zip(zip(wt["run"].tolist(), wt["subrun"].tolist(),
                          wt["event"].tolist()), wt["w"].tolist()))
    if len(lookup) != len(wt["w"]):
        raise CosmicError("the weights list some (run, subrun, event) more than "
                          "once, so an event's weight is ambiguous")
    out = np.empty(len(sel["run"]), np.float64)
    keys = zip(sel["run"].tolist(), sel["subrun"].tolist(), sel["event"].tolist())
    for i, key in enumerate(keys):
        try:
            out[i] = lookup[key]
        except KeyError:
            raise CosmicError(
                f"selected event run {key[0]} subrun {key[1]} event {key[2]} has "
                "no weight in the file it came from") from None
    return out


def load_sample(groups: dict[str, list[Path]], weight: str, reduce) -> dict:
    """A cosmic sample from its files grouped by dataset (dataset_groups):
    each file's selected events (reduce(path), reduce_data's output), their
    event weight w (1 unweighted) and rate weight (w over the livetime of
    their dataset, per second; datasets add), and the label their errors are
    grouped by: copies of one input event (FamilySplit) share one."""
    parts, keys, datasets = [], [], {}
    for index, (dataset, paths) in enumerate(groups.items()):
        lt = read_livetime(paths)
        if lt["n_subruns"] == 0:
            raise CosmicError(f"{dataset}: its files list no subruns, so there "
                              "is no livetime to divide by")
        seen: dict[tuple, Path] = {}
        sum_all_w, n_all, n_events = 0.0, 0, 0
        for path in paths:
            sel = reduce(path)
            n_events += int(sel["n_events"])
            for key in zip(sel["run"].tolist(), sel["subrun"].tolist(),
                           sel["event"].tolist()):
                other = seen.setdefault(key, path)
                if other is not path:
                    raise CosmicError(
                        f"run {key[0]} subrun {key[1]} event {key[2]} is in both "
                        f"{other.name} and {path.name}: an input is repeated "
                        "(passed twice, or a recovery output next to the "
                        "original). Pass each file once")
            if weight:
                wt = read_event_weights(path, weight)
                w = join_weights(sel, wt)
                bad = ~np.isfinite(w) | (w <= 0)
                if bad.any():
                    raise CosmicError(
                        f"{path.name}: {int(bad.sum())} of {len(w)} selected "
                        f"events have a '{weight}' weight that is not a finite "
                        f"positive number (e.g. {w[bad][0]!r})")
                sum_all_w += float(wt["w"].sum())
                n_all += len(wt["w"])
            else:
                w = np.ones(len(sel["p"]))
            part = {k: np.asarray(sel[k]) for k in SAMPLE_KEYS}
            part.update(w=w, rate_w=w / lt["livetime_s"],
                        dataset_index=np.full(len(w), index, np.int64))
            parts.append(part)
            keys.append(np.stack([part["dataset_index"],
                                  part["run"].astype(np.int64),
                                  part["subrun"].astype(np.int64),
                                  part["event"].astype(np.int64) // FAMILY_STRIDE],
                                 axis=1))
        datasets[dataset] = {
            "files": [p.name for p in paths], "n_files": len(paths),
            "n_subruns": lt["n_subruns"], "livetime_s": lt["livetime_s"],
            "n_events": n_events,
            "mean_w": sum_all_w / n_all if weight and n_all else 1.0}
    cat = {k: np.concatenate([part[k] for part in parts])
           for k in SAMPLE_KEYS + ("w", "rate_w", "dataset_index")}
    if weight:
        _, group = np.unique(np.concatenate(keys), axis=0, return_inverse=True)
        group = group.reshape(-1).astype(np.int64)
    else:
        group = np.arange(len(cat["w"]), dtype=np.int64)
    ev = {k: cat[k] for k in SAMPLE_KEYS}
    ev["n_events"] = sum(ds["n_events"] for ds in datasets.values())
    return {"ev": ev, "w": cat["w"], "rate_w": cat["rate_w"],
            "dataset_index": cat["dataset_index"], "group": group,
            "datasets": datasets}


def count_summary(rate_w: np.ndarray, group: np.ndarray, inside: np.ndarray) -> dict:
    """The weighted count of the events `inside` and its error: copies of one
    input event (one group) are correlated, so their weights add before
    squaring. n_eff, the effective number of tracks, is 1 / rate_rel_err**2."""
    w, g = np.asarray(rate_w)[inside], np.asarray(group)[inside]
    if w.size == 0:
        return {"sum_w": 0.0, "rate_rel_err": -1.0, "n_eff": 0.0,
                "n_tracks": 0, "max_weight_share": 0.0}
    _, label = np.unique(g, return_inverse=True)
    per_group = np.bincount(label.reshape(-1), weights=w)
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
    different paths with the same file name are refused: the livetime is
    looked up in SAM by file name, so a copy would be read twice but
    counted once."""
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
            f"(e.g. {name} at {' and '.join(where)}); each file's livetime is "
            "counted by name, so name each file once")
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


def decode_s1_subrun(livetime_bytes: bytes, gencount_bytes: bytes) -> tuple[float, int]:
    """(livetime in s, events generated) of one S1 subrun from its streamed
    CosmicLivetime (uint64 primaries, then float area, lowE, highE,
    fluxConstant, livetime) and GenEventCount (uint64 count), big-endian.
    uproot's own model of these classes reads them misaligned."""
    *_, livetime = struct.unpack(
        ">Qfffff", livetime_bytes[OBJECT_HEADER:OBJECT_HEADER + 28])
    count, = struct.unpack(">Q", gencount_bytes[OBJECT_HEADER:OBJECT_HEADER + 8])
    return float(livetime), int(count)


def read_s1_livetime(paths: list[Path]) -> tuple[float, int]:
    """Summed livetime (s) and events generated over S1 CRY art files' subruns:
    their ratio is the dataset's S1_LIVETIME_PER_EVENT."""
    import uproot

    livetime, generated = 0.0, 0
    for path in paths:
        tree = uproot.open(path)["SubRuns"]
        for i in range(tree[LIVETIME_BRANCH].num_baskets):
            lt, n = decode_s1_subrun(tree[LIVETIME_BRANCH].basket(i).data.tobytes(),
                                     tree[GENCOUNT_BRANCH].basket(i).data.tobytes())
            livetime += lt
            generated += n
    return livetime, generated


def livetime_per_event(s1_file: str) -> float:
    """tau for the S1 dataset of SAM file `s1_file`."""
    dataset = dataset_of(s1_file)
    if dataset not in S1_LIVETIME_PER_EVENT:
        raise CosmicError(
            f"the cosmic sample descends from S1 file {s1_file}, whose "
            f"dataset {dataset} has no measured livetime per event (known: "
            f"{', '.join(S1_LIVETIME_PER_EVENT)}). Measure it with "
            "cosmics.read_s1_livetime on a few of its files (livetime / "
            "events) and pass it as cosmic_livetime_per_event")
    return S1_LIVETIME_PER_EVENT[dataset]


def cosmic_counts(ev: dict, time_window: tuple[float, float]) -> np.ndarray:
    """Which reduced events are cosmic background: a cosmic made the first
    selected track, inside the time window, with a finite momentum."""
    from .eventntuple import ORIGIN_COSMIC

    t_lo, t_hi = time_window
    return ((ev["origin"] == ORIGIN_COSMIC) & (ev["t"] > t_lo) & (ev["t"] < t_hi)
            & np.isfinite(ev["p"]))


def cosmic_spectrum(p: np.ndarray, weight: float, like, shape: str) -> dict:
    """The cosmic count per bin of spectrum `like`, from the cosmic tracks'
    momenta `p` each standing for `weight` run events.

    flat: the count in COSMIC_FLAT_RANGE, at least ZERO_COUNT_UPPER_LIMIT,
    spread evenly per MeV/c; measured: the tracks binned as they are.
    rate_per_mev is the rate scored: for measured, the tracks in
    COSMIC_FLAT_RANGE with no floor. upper_limit says the floor set it.
    """
    lo, hi = COSMIC_FLAT_RANGE
    n_flat = int(((p >= lo) & (p < hi)).sum())
    if shape == SHAPE_FLAT:
        upper_limit = n_flat < ZERO_COUNT_UPPER_LIMIT
        per_mev = max(n_flat, ZERO_COUNT_UPPER_LIMIT) * weight / (hi - lo)
        values = np.full(like.nbins, per_mev * like.width)
    elif shape == SHAPE_MEASURED:
        upper_limit = False
        per_mev = n_flat * weight / (hi - lo)
        values, _ = np.histogram(p, bins=like.edges())
        values = values * weight
    else:
        raise CosmicError(f"cosmic_shape {shape!r} must be '{SHAPE_FLAT}' or "
                          f"'{SHAPE_MEASURED}'")
    return {"values": values.astype(np.float64), "n_flat_range": n_flat,
            "upper_limit": upper_limit, "rate_per_mev": per_mev}
