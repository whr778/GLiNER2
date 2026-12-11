"""Dataset cards for the private Hub mirrors.

Each card lists the gold labels by category and the census from
``scripts/dataset_metrics.py``. Counts are the spellings stored in the JSONL.
A training label map is not applied.

    uv run python tools/data/dataset_cards.py --repo whr778/thainer_v2_2 --dry-run
    uv run python tools/data/dataset_cards.py
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "scripts"))
sys.path.insert(0, str(_ROOT / "tools" / "train"))
sys.path.insert(0, str(_ROOT / "tools" / "data"))

import dataset_metrics as M  # noqa: E402
import train as Train  # noqa: E402
from model_card import load_registry  # noqa: E402

START = "<!-- gliner2-dataset-card:start -->"
END = "<!-- gliner2-dataset-card:end -->"
DATA = _ROOT / "data"
# validate-yaml posts the whole README. Cards larger than this go to dataset_metrics.md.
README_MAX = 700_000
# Same rule as restore_from_hf: a scaling slice is not the parent corpus.
SLICE = re.compile(r"\.[js]\d+k\.")
_SPLIT_FILE = re.compile(r"\.(train|val|dev|test)\.jsonl$")
_LANG = re.compile(r"^[a-z]{2,3}$")
# SPDX ids only. "see card" and mixed notes stay in the prose, never in the YAML.
_SPDX = {
    "mit": "mit",
    "apache-2.0": "apache-2.0",
    "cc-by-3.0": "cc-by-3.0",
    "cc-by-4.0": "cc-by-4.0",
    "cc-by-sa-3.0": "cc-by-sa-3.0",
    "cc-by-sa-4.0": "cc-by-sa-4.0",
    "cc-by-nc-4.0": "cc-by-nc-4.0",
    "cc-by-nc-sa-4.0": "cc-by-nc-sa-4.0",
    "afl-3.0": "afl-3.0",
    "odc-by": "odc-by",
}


def promote_document_label(rec):
    """Copy a top-level ``label`` into the classification head.

    The Turkish event-type buys store the gold there, with no ``output`` object.
    Counting only ``output`` would report every category empty.
    """
    if not isinstance(rec, dict) or rec.get("output") or not isinstance(rec.get("label"), str):
        return rec
    return {**rec, "output": {"classifications": [{"task": "event_type", "true_label": [rec["label"]]}]}}


def measure_paths(paths, lang=None, prepare=None):
    """``{dataset: {split: metrics}}`` for these JSONL files."""
    grouped = defaultdict(list)
    for path in paths:
        dataset, split = M.parse_name(Path(path))
        grouped[(dataset, split)].append(Path(path))
    out = defaultdict(dict)
    for (dataset, split), group in grouped.items():
        metrics = M.new_metrics()
        for path in group:
            for rec in M.read_records(path):
                if prepare:
                    rec = prepare(rec)
                M.add_record(metrics, rec, lang)
        out[dataset][split] = metrics
    return out


def _sum(splits, key) -> Counter:
    total = Counter()
    for metrics in splits.values():
        total.update(metrics[key])
    return total


def _table(title: str, counts: Counter, unit: str, top: int) -> list:
    lines = [f"### {title}", ""]
    if not counts:
        lines.append(f"None. Unit: {unit}.")
        lines.append("")
        return lines
    shown = counts.most_common(top) if top else counts.most_common()
    total = sum(counts.values())
    lines.append(f"{len(counts)} labels. Unit: {unit}.")
    lines.append("")
    rows = [[name, f"{n:,}", f"{n / total:.2%}"] for name, n in shown]
    lines += M._md_table(["label", "count", "share"], rows)
    if top and len(counts) > top:
        rest = total - sum(n for _, n in shown)
        lines.append("")
        lines.append(f"{len(counts) - top} further labels, {rest:,} {unit}, are in `dataset_metrics.md`.")
    lines.append("")
    return lines


def labels_section(splits, top: int = 0) -> str:
    """Gold labels for one corpus, summed across its splits."""
    roles = Counter()
    classes = Counter()
    fields = Counter()
    for metrics in splits.values():
        for event_type, by_role in metrics["event_roles"].items():
            for role, n in by_role.items():
                roles[f"{event_type} / {role}"] += n
        for task, labels in metrics["classifications"].items():
            for label, n in labels.items():
                classes[f"{task} / {label}"] += n
        for name, body in metrics["structures"].items():
            for field, n in body.items():
                fields[f"{name} / {field}"] += n
    lines = ["### Labels", ""]
    lines += _table("NER", _sum(splits, "entities"), "mentions", top)
    lines += _table("Relations", _sum(splits, "relations"), "relation instances", top)
    lines += _table("Events", _sum(splits, "event_triggers"), "trigger mentions", top)
    lines += _table("Event roles", roles, "arguments", top)
    lines += _table("Classifications", classes, "true_label answers", top)
    lines += _table("Structures", fields, "filled fields", top)
    return "\n".join(lines).rstrip()


def card_body(repo: str, data, registry_datasets, top: int = 0) -> str:
    """Labels by category, then the dataset-metrics census, for one Hub repo.

    ``top`` keeps the most common labels. ``0`` keeps every label. A capped card
    points at ``dataset_metrics.md``, which holds the uncapped census.
    """
    lines = [
        f"# {repo}",
        "",
        "Gold labels stored in this repo, then the dataset metrics from "
        "`scripts/dataset_metrics.py`. Label counts sum every split. "
        "The census below is per split.",
        "",
    ]
    if top:
        lines.append(
            "This card lists the top labels. Every label and the full census "
            "are in `dataset_metrics.md`.")
        lines.append("")
    for dataset in sorted(data):
        entry = registry_entry(dataset, repo, registry_datasets)
        title = entry.get("name") or dataset
        key = dataset.split("/")[-1]
        if entry and key not in registry_datasets:
            title = f"{title} ({dataset})"
        lines.append(f"## {title}")
        lines.append("")
        bits = []
        if entry.get("license"):
            bits.append(f"License: {entry['license']}.")
        if entry.get("hf_id"):
            bits.append(f"Upstream: `{entry['hf_id']}`.")
        if entry.get("source_url"):
            bits.append(f"Source: {entry['source_url']}.")
        if bits:
            lines.append(" ".join(bits))
            lines.append("")
        papers = entry.get("papers") or []
        if isinstance(papers, str):
            papers = [papers]
        if papers:
            lines.append("Papers: " + " ".join(papers))
            lines.append("")
        lines.append(labels_section(data[dataset], top))
        lines.append("")
    lines.append(M.markdown_report(data, registry_datasets, top=top))
    return "\n".join(lines).rstrip() + "\n"


def card_files(repo: str, data, registry_datasets):
    """``(readme, sidecar)``. The sidecar is the full census when the README would be rejected."""
    full = card_body(repo, data, registry_datasets, top=0)
    if len(full.encode("utf-8")) <= README_MAX:
        return full, None
    short = card_body(repo, data, registry_datasets, top=40)
    if len(short.encode("utf-8")) > README_MAX:
        short = card_body(repo, data, registry_datasets, top=8)
    return short, full


def registry_entry(dataset: str, repo: str, registry) -> dict:
    """The registry row for this file, or the repo's only row when the filename differs."""
    entry = registry.get(str(dataset).split("/")[-1])
    if entry:
        return entry
    matches = [row for row in registry.values()
               if isinstance(row, dict) and row.get("hf_jsonl") == repo]
    return matches[0] if len(matches) == 1 else {}


def front_matter(dataset_names, registry, repo: str = "") -> str:
    """YAML the Hub can index. A license is included only when every corpus shares one SPDX id."""
    langs = []
    licenses = []
    for name in dataset_names:
        entry = registry_entry(name, repo, registry)
        for lang in entry.get("language") or []:
            if isinstance(lang, str) and _LANG.match(lang) and lang not in langs:
                langs.append(lang)
        lic = entry.get("license")
        if isinstance(lic, str):
            licenses.append(_SPDX.get(lic.strip().lower()))
    lines = ["---"]
    if licenses and all(licenses) and len(set(licenses)) == 1:
        lines.append(f"license: {licenses[0]}")
    if langs:
        lines.append("language:")
        lines.extend(f"- {lang}" for lang in langs)
    if len(lines) == 1:
        return ""
    lines.append("---")
    return "\n".join(lines) + "\n"


def merge_readme(existing: str, body: str) -> str:
    """Put ``body`` between the card markers. Keep any other README text."""
    block = f"{START}\n{body.rstrip()}\n{END}\n"
    if START in existing and END in existing:
        pre = existing[:existing.index(START)]
        post = existing[existing.index(END) + len(END):]
        return pre + block + post.lstrip("\n")
    if existing.startswith("---\n"):
        close = existing.find("\n---\n", 4)
        if close != -1:
            return existing[:close + 5] + "\n" + block + "\n" + existing[close + 5:].lstrip("\n")
    if not existing.strip():
        return block
    return block + "\n" + existing


def repo_paths(registry, data_dir: Path) -> dict:
    """``{repo: [jsonl paths]}}`` for every mirrored corpus that is on disk."""
    jobs = defaultdict(list)
    for key, entry in (registry.get("datasets") or {}).items():
        repo = (entry or {}).get("hf_jsonl")
        if not repo:
            continue
        splits = []
        for path in sorted(data_dir.glob(f"{key}.*.jsonl")):
            if SLICE.search(path.name) or ".pre" in path.name:
                continue
            splits.append(path)
        # The unsuffixed file is the same corpus written again when the splits exist.
        direct = data_dir / f"{key}.jsonl"
        if direct.is_file() and not any(_SPLIT_FILE.search(p.name) for p in splits):
            jobs[repo].append(direct)
        jobs[repo].extend(splits)
    for directory, repo in (registry.get("jsonl_dirs") or {}).items():
        folder = data_dir / directory
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.jsonl")):
            if ".pre" in path.name:
                continue
            jobs[repo].append(path)
    return {repo: paths for repo, paths in jobs.items() if paths}


# Private repos whose JSONL is on disk under a name the registry key does not match.
# Score files, run logs and the EKF feed repos are not in this list.
_LABEL_FIELD = {"whr778/turkish-event-type", "whr778/turkish-event-type-pilots"}


def extra_paths(data_dir: Path) -> dict:
    """Hub repos that hold gold JSONL outside ``data/<registry key>.*``."""
    specs = {
        "whr778/cas_ann_ccnews": [data_dir / "cas_ann_ccnews.jsonl"],
        "whr778/cc-news-raw-pulls": [
            data_dir / "cc_news_parts" / "cc_news_10k_raw.jsonl",
            data_dir / "cc_news_parts" / "cc_news_10k_b_raw.jsonl",
        ],
        "whr778/docee-en": [
            data_dir / "docee.train.jsonl",
            data_dir / "docee.val.jsonl",
            data_dir / "docee.test.jsonl",
        ],
        "whr778/gliner2-generation-ab": sorted(data_dir.glob("lg_*.jsonl")),
        "whr778/turkish-casualty-corpus": [
            data_dir / "turkish_gate" / "cas_ann_tr.jsonl",
            data_dir / "turkish_gate" / "cas_candidates_top38k.jsonl",
            data_dir / "turkish_gate" / "gate_ann_tr_heldout_full.jsonl",
        ],
        "whr778/turkish-event-type": [data_dir / "ev_ann_tr.jsonl"],
        "whr778/turkish-event-type-pilots": [
            data_dir / "ev_ann_tr_pilot.jsonl",
            data_dir / "ev_ann_tr_pilot2.jsonl",
        ],
        "whr778/zh_multitask_noreplay": [
            data_dir / "zh_multitask_noreplay.train.jsonl",
            data_dir / "zh_multitask_noreplay.val.jsonl",
            data_dir / "zh_multitask_noreplay.test.jsonl",
        ],
    }
    chinese = [
        "cas_ann_zh.jsonl", "cas_ann_zh2.jsonl", "gate_ann_chinese.jsonl",
        "zh_candidates.jsonl", "zh_cas_candidates.jsonl", "zh_cas_candidates_2.jsonl",
        "zh_gate_sample.jsonl", "zh_general_6k.jsonl",
        "zh_multitask.train.jsonl", "zh_multitask.val.jsonl", "zh_multitask.test.jsonl",
        "zh_multitask_6k.jsonl", "zh_multitask_6k_en.jsonl", "zh_pool_full.jsonl",
    ]
    specs["whr778/chinese-casualty-corpus"] = [data_dir / "chinese_gate" / name for name in chinese]
    found = {}
    for repo, paths in specs.items():
        existing = [path for path in paths if path.is_file()]
        if existing:
            found[repo] = existing
    return found


def _existing_readme(api, repo: str, dest: Path) -> str:
    from huggingface_hub.errors import EntryNotFoundError
    try:
        got = api.hf_hub_download(repo_id=repo, filename="README.md", repo_type="dataset",
                                  local_dir=str(dest))
    except EntryNotFoundError:
        return ""
    return Path(got).read_text(encoding="utf-8")


def publish_repo(api, repo: str, paths, registry_datasets, lang, dry_run: bool) -> str:
    """Write one card. Returns a one-line result. Refuses a public repo."""
    info = api.repo_info(repo, repo_type="dataset")
    if not info.private:
        return f"SKIP {repo}: public"
    nbytes = sum(p.stat().st_size for p in paths)
    print(f"measuring {repo}: {len(paths)} files, {nbytes} bytes", flush=True)
    prepare = promote_document_label if repo in _LABEL_FIELD else None
    data = measure_paths(paths, lang, prepare)
    body, sidecar = card_files(repo, data, registry_datasets)
    if dry_run:
        side = 0 if sidecar is None else len(sidecar.encode("utf-8"))
        return f"DRY {repo}: {len(data)} corpora, readme {len(body.encode('utf-8'))} bytes, sidecar {side} bytes"
    with tempfile.TemporaryDirectory(prefix="dataset-card-", dir="/Volumes/Development/tmp") as tmp:
        folder = Path(tmp)
        existing = _existing_readme(api, repo, folder)
        text = merge_readme(existing, body)
        front = front_matter(data.keys(), registry_datasets, repo)
        if front and not text.startswith("---\n"):
            text = front + "\n" + text
        card = folder / "README.md"
        card.write_text(text, encoding="utf-8")
        if sidecar is not None:
            side = folder / "dataset_metrics.md"
            side.write_text(sidecar, encoding="utf-8")
            api.upload_file(path_or_fileobj=str(side), path_in_repo="dataset_metrics.md",
                            repo_id=repo, repo_type="dataset",
                            commit_message="Add the full label list and dataset metrics.")
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md",
                        repo_id=repo, repo_type="dataset",
                        commit_message="Add gold labels and dataset metrics to the dataset card.")
    checked = api.repo_info(repo, repo_type="dataset", files_metadata=True)
    readme = next((s for s in checked.siblings if s.rfilename == "README.md"), None)
    if not checked.private or readme is None or not readme.size:
        raise RuntimeError(f"{repo}: card upload did not show a private README on the file list")
    side = next((s for s in checked.siblings if s.rfilename == "dataset_metrics.md"), None)
    side_note = f", dataset_metrics.md {side.size} bytes" if side and side.size else ""
    return f"OK {repo}: private readme {readme.size} bytes{side_note}, {len(data)} corpora"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", action="append", help="Only these dataset repos. Repeat the flag.")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-ok-log", action="append", default=[], type=Path,
                        help="Skip repos whose line in this log starts with OK.")
    args = parser.parse_args(argv)

    registry = load_registry()
    jobs = repo_paths(registry, args.data_dir)
    for repo, paths in extra_paths(args.data_dir).items():
        jobs.setdefault(repo, paths)
    if args.repo:
        missing = [repo for repo in args.repo if repo not in jobs]
        if missing:
            raise SystemExit(f"no local JSONL for {', '.join(missing)}")
        jobs = {repo: jobs[repo] for repo in args.repo}
    if not jobs:
        raise SystemExit("no mirrored JSONL on disk")
    datasets = registry.get("datasets") or {}
    if not args.repo:
        present = set(jobs)
        mirrored = {(entry or {}).get("hf_jsonl") for entry in datasets.values()}
        for repo in sorted(mirrored - present - {None}):
            print(f"NO LOCAL JSONL {repo}", flush=True)
    if args.skip_ok_log:
        done = set()
        for path in args.skip_ok_log:
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("OK "):
                    done.add(line.split()[1].rstrip(":"))
        before = len(jobs)
        jobs = {repo: paths for repo, paths in jobs.items() if repo not in done}
        print(f"skip {before - len(jobs)} already published", flush=True)
    if not jobs:
        print("nothing left to publish", flush=True)
        return 0

    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    if not args.dry_run:
        try:
            who = api.whoami()["name"]
        except Exception as exc:
            raise SystemExit(f"HF token rejected ({type(exc).__name__}: {exc})")
        print(f"HF account: {who}", flush=True)

    lang = None if args.dry_run else Train._detect_lang
    order = sorted(jobs, key=lambda repo: sum(p.stat().st_size for p in jobs[repo]))
    print(f"{len(order)} repos", flush=True)
    failed = []
    for repo in order:
        try:
            print(publish_repo(api, repo, jobs[repo], datasets, lang, args.dry_run), flush=True)
        except Exception as exc:
            failed.append(repo)
            print(f"FAIL {repo}: {type(exc).__name__}: {exc}", flush=True)
    if failed:
        print(f"FAILED {len(failed)}: {', '.join(failed)}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
