"""Verify the immutable NEURA archive chain and import byte-identical research sources.

Usage: python tools/import_archive.py PATH_TO_V1.3_ZIP [--destination PATH] [--full]
Default destination: repository root. Full workspaces are ignored by Git.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile

ARCHIVES = [
    ("1.3", "NEURA_L", "0fff0987c05933a3368f9e74f2bd40f0cc8ddea3286cde02a2abe7b732122017"),
    ("1.2", "NEURA_K", "90a85ee60eb7819742712f09226ae70f3079f419fa9782fbb0c0b02b9391b897"),
    ("1.1", "NEURA_J", "b7a6b93e3919080bf7e23569dfb78155197f6fdf7f81c608250bb8eeea85e86b"),
    ("1.0", "NEURA_v1.0", "1472f0c54ba24bfd1589ada67beaeeda37ae5fd9ebe380d3780f609adacd08a7"),
]
SOURCE_SUFFIXES = {".py", ".md", ".txt", ".json", ".csv", ".png", ".log"}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def validate_member(info):
    name = info.filename
    path = PurePosixPath(name)
    if (path.is_absolute() or "\\" in name or ":" in name or
            any(p in {"", ".", ".."} for p in name.split("/")) or
            stat.S_ISLNK(info.external_attr >> 16) or info.is_dir()):
        raise ValueError(f"Unsafe archive member: {name}")
    return name

def plan(archive, full=False):
    """Return all verified outputs and an inventory; no filesystem writes."""
    data = archive.read_bytes()
    outputs = {}
    report = []
    for index, (version, root, expected) in enumerate(ARCHIVES):
        if digest(data) != expected:
            raise ValueError(f"Archive digest mismatch: {version}")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = [validate_member(i) for i in z.infolist()]
            if len({n.casefold() for n in names}) != len(names):
                raise ValueError("Duplicate archive member")
            manifest = f"{root}/SHA256SUMS"
            verified = set()
            for line in z.read(manifest).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                h, f = line.split(maxsplit=1)
                name = root + "/" + f.lstrip("*").removeprefix("./")
                if not re.fullmatch(r"[a-f0-9]{64}", h) or name in verified:
                    raise ValueError(f"Malformed manifest: {name}")
                if digest(z.read(name)) != h:
                    raise ValueError(f"Manifest mismatch: {name}")
                verified.add(name)
            parent = (f"history/NEURA_Research_Package_v{ARCHIVES[index+1][0]}.zip"
                      if index + 1 < len(ARCHIVES) else None)
            permitted = verified | {manifest} | ({parent} if parent else set())
            if set(names) != permitted:
                raise ValueError(f"Unaccounted archive members: {set(names) ^ permitted}")
            if z.testzip() is not None:
                raise ValueError("CRC failure")
            selected = []
            for name in names:
                if full:
                    outputs[f"workspaces/v{version}/{name}"] = z.read(name)
                p = PurePosixPath(name)
                if name.startswith(root + "/") and (
                    name == manifest or (p.suffix in SOURCE_SUFFIXES
                    and not any(part in {"logs", "models", "weights", "checkpoints"} for part in p.parts)
                    and p.suffix != ".log")
                ):
                    content = z.read(name)
                    dest = f"research/{name}"
                    outputs[dest] = content
                    selected.append({"path": dest, "sha256": digest(content), "bytes": len(content)})
            report.append({"version": version, "root": root, "archive_sha256": expected,
                           "manifest_entries": len(verified), "imported": selected})
            if parent:
                data = z.read(parent)
    inventory = {"schema": 1, "note": "Original manifests also cover external logs and weights; source import is a subset.", "archives": report}
    outputs["research/ARCHIVE_INDEX.json"] = (json.dumps(inventory, indent=2, sort_keys=True) + "\n").encode()
    return outputs, inventory

def write_verified(destination, outputs):
    # Preflight all conflicts before modifying any destination file.
    destination = destination.resolve()
    for name, content in outputs.items():
        p = destination / name
        if not p.resolve().is_relative_to(destination):
            raise ValueError(f"Unsafe destination: {name}")
        if p.exists() and (not p.is_file() or p.read_bytes() != content):
            raise FileExistsError(f"Refusing to overwrite changed file: {p}")
    for name, content in outputs.items():
        p = destination / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            with p.open("xb") as f:
                f.write(content)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--destination", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--full", action="store_true", help="Also extract all original data and nested archives to workspaces/")
    args = parser.parse_args()
    outputs, inventory = plan(args.archive, args.full)
    write_verified(args.destination, outputs)
    for row in inventory["archives"]:
        print(f"v{row['version']}: {row['manifest_entries']} verified manifest entries; {len(row['imported'])} curated files")
    print(f"Verified and imported {len(outputs)} paths (existing identical files retained).")

if __name__ == "__main__":
    main()
