"""Annotation notices for corpora William Roe (whr778) annotated.

The cards in ``tools/data/docs/notices/`` are the text. This module reads
them. It does not rewrite them. A converted public benchmark has no card
and therefore no notice.

``<dataset_name>_notice.md`` is the file restore downloads and the file
uploaded beside the JSONL on an existing dataset repo.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
NOTICE_DIR = _ROOT / "tools" / "data" / "docs" / "notices"
DATA_NOTICES = _ROOT / "data" / "notices"

# Same annotations, a second training file. The card names the parent.
ALIASES = {
    "casualty_ml_eb22g": "casualty_ml",
    "gate3_eb22g": "gate3",
    "zh_multitask_noreplay": "zh_multitask",
    "cmnee_typed": "cmnee_ner",
    "duee_typed": "duee_ner",
    "cmnee_ner_off": "cmnee_ner",
    "cmnee_cls_role": "cmnee_ner",
}

# JSONL lives on a Hub repo whose registry key is not this corpus name.
EXTRA_REPOS = {
    "cas_ann_ccnews": "whr778/cas_ann_ccnews",
    "cas_ann_tr": "whr778/turkish-casualty-corpus",
    "gate_ann_tr": "whr778/turkish-casualty-corpus",
    "cas_ann_zh": "whr778/chinese-casualty-corpus",
    "gate_ann_zh": "whr778/chinese-casualty-corpus",
}

_NOTICE = re.compile(r"^## Notice\n+(.*?)(?=\n## |\Z)", re.DOTALL | re.MULTILINE)


def notice_filename(dataset_name: str) -> str:
    """``<dataset_name>_notice.md``."""
    return f"{dataset_name}_notice.md"


def dataset_names() -> list[str]:
    """Annotated corpora, plus training files that carry the same annotations."""
    names = [
        path.stem for path in sorted(NOTICE_DIR.glob("*.md"))
        if path.name != "README.md"
    ]
    for alias in ALIASES:
        if alias not in names:
            names.append(alias)
    return names


def card_key(dataset_name: str) -> str | None:
    """Notice-card stem for this training set, or None when it is not one."""
    if dataset_name in ALIASES:
        return ALIASES[dataset_name]
    if (NOTICE_DIR / f"{dataset_name}.md").is_file():
        return dataset_name
    return None


def is_annotated(dataset_name: str) -> bool:
    return card_key(dataset_name) is not None


def notice_body(dataset_name: str) -> str | None:
    """Copyright line and source sentence. None when this dataset has no notice."""
    key = card_key(dataset_name)
    if key is None:
        return None
    text = (NOTICE_DIR / f"{key}.md").read_text(encoding="utf-8")
    found = _NOTICE.search(text)
    if not found:
        return None
    return found.group(1).strip()


def notice_document(dataset_name: str) -> str:
    """Full card, retitled when the training file is an alias of the card."""
    key = card_key(dataset_name)
    if key is None:
        raise KeyError(dataset_name)
    text = (NOTICE_DIR / f"{key}.md").read_text(encoding="utf-8")
    if key != dataset_name:
        text = re.sub(r"^# .+$", f"# {dataset_name}", text, count=1, flags=re.MULTILINE)
    if not text.endswith("\n"):
        text += "\n"
    return text


def repo_for(dataset_name: str, registry: dict | None = None) -> str | None:
    """Existing ``hf_jsonl`` repo, or None when this corpus has no Hub mirror."""
    if registry is None:
        from model_card import load_registry
        registry = load_registry()
    entry = (registry.get("datasets") or {}).get(dataset_name) or {}
    return entry.get("hf_jsonl") or EXTRA_REPOS.get(dataset_name)


def _file_belongs(dataset_name: str, filename: str) -> bool:
    base = Path(filename).name
    return base == f"{dataset_name}.jsonl" or base.startswith(f"{dataset_name}.")


def notice_dirs(dataset_name: str) -> list[Path]:
    """Folders that hold this corpus's JSONL. The notice is written in each."""
    key = card_key(dataset_name) or dataset_name
    meta_path = DATA_NOTICES / f"{key}.json"
    if not meta_path.is_file():
        return [_ROOT / "data"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    folders = []
    for rel in meta.get("files") or []:
        if dataset_name != key and not _file_belongs(dataset_name, rel):
            continue
        folder = (_ROOT / rel).parent
        if folder not in folders:
            folders.append(folder)
    return folders or [_ROOT / "data"]


def download_notice(repo: str, dataset_name: str, dest_dir, token: str | None = None) -> Path:
    """Pull ``<dataset_name>_notice.md`` into ``dest_dir``.

    Uses ``hf_hub_download``, the same call the JSONL restore uses.
    """
    from huggingface_hub import hf_hub_download
    name = notice_filename(dataset_name)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    hf_hub_download(
        repo_id=repo,
        filename=name,
        repo_type="dataset",
        local_dir=str(dest),
        token=token or os.environ.get("HF_TOKEN"),
    )
    return dest / name


def readme_with_notice(existing: str, dataset_name: str, body: str) -> str | None:
    """Append the notice. None when this text is already in the card."""
    if body and body in existing:
        return None
    heading = f"## Annotation notice ({dataset_name})"
    block = f"{heading}\n\n{body}\n"
    if not existing.strip():
        return f"# {dataset_name}\n\n{block}"
    if not existing.endswith("\n"):
        existing += "\n"
    return existing + "\n" + block


def write_local_notice(dataset_name: str) -> list[Path]:
    """Write the notice beside local JSONL. Leave a file that already has it."""
    text = notice_document(dataset_name)
    written = []
    for folder in notice_dirs(dataset_name):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / notice_filename(dataset_name)
        if path.is_file() and "Internal Research Use Only" in path.read_text(encoding="utf-8"):
            written.append(path)
            continue
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def _safe(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if "Bearer" in text or "hf_" in text:
        return type(exc).__name__
    return text


def push_notices() -> int:
    """Upload each notice to its existing dataset repo. Do not create a repo."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import RepositoryNotFoundError, EntryNotFoundError
    from model_card import load_registry

    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set")
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    who = api.whoami()["name"]
    print(f"HF account: {who}", flush=True)
    registry = load_registry()
    proof = Path("/Volumes/Development/tmp/notice-proof")
    proof.mkdir(parents=True, exist_ok=True)
    failed = []
    local_only = []
    for dataset_name in dataset_names():
        repo = repo_for(dataset_name, registry)
        filename = notice_filename(dataset_name)
        if not repo:
            paths = write_local_notice(dataset_name)
            local_only.append(dataset_name)
            print(f"NO REPO {dataset_name}: local {paths[0]}", flush=True)
            continue
        try:
            info = api.repo_info(repo, repo_type="dataset")
        except RepositoryNotFoundError:
            paths = write_local_notice(dataset_name)
            local_only.append(f"{dataset_name} ({repo})")
            print(f"NO REPO {dataset_name}: {repo} not found; local {paths[0]}", flush=True)
            continue
        if not info.private:
            write_local_notice(dataset_name)
            print(f"SKIP {dataset_name}: {repo} is public", flush=True)
            continue
        try:
            folder = proof / repo.replace("/", "__")
            folder.mkdir(parents=True, exist_ok=True)
            card = folder / filename
            card.write_text(notice_document(dataset_name), encoding="utf-8")
            api.upload_file(
                path_or_fileobj=str(card),
                path_in_repo=filename,
                repo_id=repo,
                repo_type="dataset",
                commit_message=f"Add {filename}.",
            )
            body = notice_body(dataset_name) or ""
            readme_path = folder / "README.md"
            try:
                got = hf_hub_download(
                    repo_id=repo, filename="README.md", repo_type="dataset",
                    local_dir=str(folder / dataset_name), force_download=True,
                    token=os.environ.get("HF_TOKEN"),
                )
                existing = Path(got).read_text(encoding="utf-8")
            except EntryNotFoundError:
                existing = ""
            updated = readme_with_notice(existing, dataset_name, body)
            if updated is None:
                print(f"README unchanged {repo}: notice already present", flush=True)
            else:
                readme_path.write_text(updated, encoding="utf-8")
                api.upload_file(
                    path_or_fileobj=str(readme_path),
                    path_in_repo="README.md",
                    repo_id=repo,
                    repo_type="dataset",
                    commit_message=f"Add the annotation notice for {dataset_name}.",
                )
            files = api.list_repo_files(repo, repo_type="dataset")
            if filename not in files:
                raise RuntimeError(f"{filename} missing from {repo} file list")
            checked = api.repo_info(repo, repo_type="dataset")
            if not checked.private:
                raise RuntimeError(f"{repo} is public after upload")
            quoted = hf_hub_download(
                repo_id=repo, filename=filename, repo_type="dataset",
                local_dir=str(folder / "downloaded"), force_download=True,
                token=os.environ.get("HF_TOKEN"),
            )
            text = Path(quoted).read_text(encoding="utf-8")
            copyright_line = next(
                (line for line in text.splitlines() if line.startswith("Copyright ©")),
                "",
            )
            for dest in notice_dirs(dataset_name):
                target = dest / filename
                if target.is_file() and "Internal Research Use Only" in target.read_text(encoding="utf-8"):
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                download_notice(repo, dataset_name, dest)
            print(f"OK {repo} {filename} private=True", flush=True)
            print(f"   {copyright_line}", flush=True)
        except Exception as exc:  # noqa: BLE001 -- one repo must not abort the rest
            failed.append(dataset_name)
            print(f"FAIL {dataset_name} {repo}: {_safe(exc)}", flush=True)
    if local_only:
        print(f"LOCAL ONLY: {', '.join(local_only)}", flush=True)
    if failed:
        print(f"FAILED {len(failed)}: {', '.join(failed)}", flush=True)
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--push", action="store_true", help="upload notices to existing dataset repos")
    args = parser.parse_args(argv)
    if not args.push:
        parser.error("pass --push")
    return push_notices()


if __name__ == "__main__":
    raise SystemExit(main())
