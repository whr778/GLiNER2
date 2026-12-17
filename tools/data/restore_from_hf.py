"""Rebuild data/ from the private Hub mirrors.

`data/` is gitignored and holds 12 GB that took converters, LLM annotation and several
label-unification passes to produce. This restores it from the `hf_jsonl` repos recorded
in dataset_registry.yaml.

Coverage is NOT total, and the script says so rather than finishing quietly: a corpus with
no `hf_jsonl` cannot be restored and is listed under UNRECOVERABLE. Treat that list as a
backup gap to close, not as noise.

    uv run python tools/data/restore_from_hf.py --all --dry-run
    uv run python tools/data/restore_from_hf.py --config tools/train/config/base/joint-boundary-mmbert-137k.yaml
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from model_card import load_registry  # noqa: E402

DATA = Path("data")
SLICE = re.compile(r"\.[js]\d+k\.")


def repo_files(api, repo):
    """The .jsonl files a dataset repo holds, or None when the repo is absent.

    A missing mirror must not abort the restore: partial coverage plus an explicit list
    of what is missing is useful, a traceback on the first gap is not.
    """
    from huggingface_hub.errors import RepositoryNotFoundError
    try:
        return [f for f in api.list_repo_files(repo, repo_type="dataset")
                if f.endswith(".jsonl")]
    except RepositoryNotFoundError:
        return None


def wanted_from_config(config_path):
    """The exact split files one training config reads.

    ``eval.coref_calibration`` and ``eval.coref_control`` open ``{corpus}.val.jsonl``.
    That path is not implied by ``corpora`` or by ``event_files``: eb22d trains
    ``cmnee_ner_off`` and scores events on ``data/scaling_joint/cmnee.val.jsonl``,
    while the control reads ``data/cmnee.val.jsonl``.
    """
    import yaml
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    data = raw.get("data") or {}
    files = []
    for base in data.get("corpora") or []:
        files += [f"{base}.{split}.jsonl" for split in ("train", "val", "test")]
    for entry in (data.get("event_files") or {}).values():
        if isinstance(entry, dict):
            files += [v for v in entry.values() if isinstance(v, str)]
    ev = raw.get("eval") or {}
    for key in ("coref_calibration", "coref_control"):
        named = ev.get(key) or []
        if isinstance(named, str):
            named = [named]
        for base in named:
            if isinstance(base, str):
                files.append(f"{base}.val.jsonl")
    return sorted(set(files))


def _belongs_to_corpus(key: str, filename: str) -> bool:
    """True when ``filename`` in a shared archive repo belongs to corpus ``key``."""
    base = Path(filename).name
    return base == f"{key}.jsonl" or base.startswith(f"{key}.")


def _has_local_corpus(key: str, data_dir: Path = DATA) -> bool:
    """True when ``data_dir`` holds any local jsonl split for ``key``."""
    return (data_dir / f"{key}.jsonl").is_file() or any(data_dir.glob(f"{key}.*.jsonl"))


def plan(registry):
    """Return [(repo, path_in_repo, local_path)] for everything the registry can restore."""
    from collections import Counter
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    # PROVE THE TOKEN FIRST. The Hub answers a private repo the token cannot see with "not
    # found", so a missing or wrong-account token made every private mirror look ABSENT: traced
    # 2026-10-06, `--config eb20.yaml --force` printed "0 files mirrored | 0 to download" and filed
    # cc_news_events_sonnet55_v2 under "not on the Hub ... expected" -- a failure that read as a no-op.
    try:
        who = api.whoami()["name"]
    except Exception as exc:  # noqa: BLE001 -- any auth failure is fatal here, and its text is the diagnosis
        raise SystemExit(f"*** HF token rejected ({type(exc).__name__}: {exc}). Export HF_TOKEN for an account "
                         f"that can read the private mirrors; nothing was planned.")
    print(f"HF account: {who}")
    jobs, unrecoverable = [], []
    repo_cache = {}

    def cached_files(repo):
        if repo not in repo_cache:
            repo_cache[repo] = repo_files(api, repo)
        return repo_cache[repo]

    for directory, repo in (registry.get("jsonl_dirs") or {}).items():
        names = cached_files(repo)
        if names is None:
            unrecoverable.append(f"{directory}/ (repo {repo} not found -- absent, or private and invisible to this token)")
            continue
        for name in names:
            jobs.append((repo, name, DATA / directory / name))
    # Scaling SLICES live in a subdirectory, but several parent corpus repos also carry
    # copies at their root. Those copies are stale -- whr778/docfee still serves a
    # docfee.j100k.test.jsonl with 1,983 Chinese labels, fixed long ago in
    # whr778/scaling-joint -- and restoring one would write it to data/ rather than the
    # subdirectory it belongs in, under a name nothing reads.
    #
    # Only SLICES are skipped. A base split shares its basename across repos while
    # mapping to a DIFFERENT local path (data/x.val.jsonl vs data/scaling_joint/x.val.jsonl),
    # so suppressing those would silently drop files a config needs.
    datasets_reg = registry.get("datasets") or {}
    repo_counts = Counter(
        (entry or {}).get("hf_jsonl")
        for entry in datasets_reg.values()
        if (entry or {}).get("hf_jsonl")
    )
    shadowed = []
    for key, entry in datasets_reg.items():
        repo = (entry or {}).get("hf_jsonl")
        if not repo:
            unrecoverable.append(key)
            continue
        names = cached_files(repo)
        if names is None:
            unrecoverable.append(f"{key} (repo {repo} not found -- absent, or private and invisible to this token)")
            continue
        shared_archive = repo_counts[repo] > 1
        matched = 0
        for name in names:
            if shared_archive and not _belongs_to_corpus(key, name):
                continue
            if SLICE.search(name):
                shadowed.append(f"{repo}::{name}")
                continue
            jobs.append((repo, name, DATA / name))
            matched += 1
        if shared_archive and matched == 0:
            unrecoverable.append(f"{key} (no matching {key}.*.jsonl in shared repo {repo})")
    if shadowed:
        print(f"NOTE: {len(shadowed)} duplicate copies in parent repos ignored; the "
              f"directory mirror is authoritative. e.g. {shadowed[:2]}")
    return api, jobs, sorted(unrecoverable)


def with_notices(jobs):
    """Add ``<dataset>_notice.md`` beside each annotated corpus this restore fetches.

    The file comes from the same repo as the JSONL, through the same download
    loop. A converted benchmark is not in the notice list and gains nothing.
    """
    from annotation_notice import dataset_names, notice_filename
    names = sorted(dataset_names(), key=len, reverse=True)
    seen = set()
    extra = []
    for repo, name, local in jobs:
        if str(name).endswith("_notice.md"):
            continue
        base = Path(name).name
        match = next((key for key in names if _belongs_to_corpus(key, base)), None)
        if match is None or (repo, match) in seen:
            continue
        seen.add((repo, match))
        filename = notice_filename(match)
        extra.append((repo, filename, Path(local).parent / filename))
    return list(jobs) + extra


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="every corpus the registry can restore")
    parser.add_argument("--config", help="restore only the splits this training config reads")
    parser.add_argument("--force", action="store_true", help="re-download files already present")
    parser.add_argument("--dry-run", action="store_true", help="report without downloading")
    args = parser.parse_args()
    if not (args.all or args.config):
        parser.error("pass --all or --config")

    registry = load_registry()
    api, jobs, unrecoverable = plan(registry)
    if args.config:
        keep = set(wanted_from_config(args.config))
        jobs = [j for j in jobs if str(j[2]) in keep]
        absent = keep - {str(j[2]) for j in jobs}
        # A FILE THE HUB DOES NOT HAVE IS ONLY A BACKUP GAP IF WE HOLD IT LOCALLY.
        # `wanted_from_config` enumerates train/val/test for every corpus, because a
        # corpus is restored in full whether or not this config reads every split --
        # `train_only` must NOT narrow the download, or a train-only corpus would lose
        # its val and test copies on a restore. The cost of enumerating is that splits
        # which never existed get asked for: duee_ner has no test split anywhere, because
        # DuEE's upstream mirror ships train + validation only (convert_duee.py documents
        # it and the model card records an em-dash).
        #
        # Reporting those as "NOT RESTORABLE ... these die with the disk" put a
        # non-problem in the one list whose whole job is to be believed. Split it: on
        # disk with no Hub copy is a REAL gap and stays loud; absent from both never
        # existed and is a note.
        gaps = sorted(a for a in absent if Path(a).exists())
        never = sorted(a for a in absent if not Path(a).exists())
        if gaps:
            print(f"*** NOT BACKED UP ({len(gaps)}) -- on disk, no Hub copy, these die "
                  f"with the disk:")
            for a in gaps:
                print(f"   {a}")
        if never:
            print(f"not visible on the Hub, and not on disk ({len(never)}) -- nothing to restore. Expected only "
                  f"where a corpus has no such split; a WHOLE corpus listed here means its repo is absent or "
                  f"private to another account (check `HF account:` above):")
            for a in never:
                print(f"   {a}")

    jobs = with_notices(jobs)
    if not jobs:
        raise SystemExit("*** no mirrored file is visible to this token for this request -- that is a token or "
                         "access problem, not an empty restore. Check `HF account:` above.")
    todo = [j for j in jobs if args.force or not j[2].exists()]
    print(f"{len(jobs)} files mirrored | {len(jobs) - len(todo)} already local | "
          f"{len(todo)} to download")
    if args.dry_run:
        for repo, name, local in todo[:40]:
            print(f"   {repo} :: {name} -> {local}")
        if len(todo) > 40:
            print(f"   ... and {len(todo) - 40} more")
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import RemoteEntryNotFoundError
        from annotation_notice import download_notice
        for i, (repo, name, local) in enumerate(todo, 1):
            local.parent.mkdir(parents=True, exist_ok=True)
            if str(name).endswith("_notice.md"):
                dataset_name = Path(name).name[: -len("_notice.md")]
                try:
                    download_notice(repo, dataset_name, local.parent)
                except RemoteEntryNotFoundError:
                    print(f"  [{i}/{len(todo)}] NOTICE ABSENT {repo} :: {name}")
                    continue
            else:
                hf_hub_download(repo_id=repo, filename=name, repo_type="dataset",
                                local_dir=str(local.parent), token=os.environ.get("HF_TOKEN"))
            print(f"  [{i}/{len(todo)}] {local}")

    if args.all and unrecoverable:
        datasets_reg = registry.get("datasets") or {}
        on_disk = []
        not_mirrored = []
        for key in unrecoverable:
            if " (" in key or _has_local_corpus(key):
                on_disk.append(key)
            else:
                lic = ((datasets_reg.get(key) or {}).get("license") or "").strip()
                not_mirrored.append(f"{key} ({lic})" if lic else key)
        if on_disk:
            print(f"\nUNRECOVERABLE -- no hf_jsonl, these die with the disk ({len(on_disk)}):")
            for key in on_disk:
                print(f"   {key}")
        if not_mirrored:
            print(f"\nNOT MIRRORED ON HF (licensed / streamed / not on disk; {len(not_mirrored)}):")
            for key in not_mirrored:
                print(f"   {key}")


if __name__ == "__main__":
    main()
