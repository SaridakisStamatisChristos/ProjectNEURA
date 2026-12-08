"""M0 independent read-only release verification; no training or extraction."""
import hashlib
import io
import json
import pathlib
import platform
import subprocess
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
CHAIN = [
    ("1.3", "NEURA_L", "0fff0987c05933a3368f9e74f2bd40f0cc8ddea3286cde02a2abe7b732122017", 90, 53),
    ("1.2", "NEURA_K", "90a85ee60eb7819742712f09226ae70f3079f419fa9782fbb0c0b02b9391b897", 114, 65),
    ("1.1", "NEURA_J", "b7a6b93e3919080bf7e23569dfb78155197f6fdf7f81c608250bb8eeea85e86b", 108, 38),
    ("1.0", "NEURA_v1.0", "1472f0c54ba24bfd1589ada67beaeeda37ae5fd9ebe380d3780f609adacd08a7", 557, 44),
]

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def verify(data, index, root):
    rows = []
    require(len(index["archives"]) == len(CHAIN), "archive count")
    for pos, (version, prefix, expected, count, curated) in enumerate(CHAIN):
        require(sha(data) == expected, "archive digest " + version)
        row = index["archives"][pos]
        require((row["version"], row["root"], row["archive_sha256"], row["manifest_entries"], len(row["imported"])) == (version, prefix, expected, count, curated), "index metadata " + version)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            require(len(set(n.casefold() for n in names)) == len(names), "duplicate members")
            require(z.testzip() is None, "CRC " + version)
            manifest = prefix + "/SHA256SUMS"
            verified = set()
            for line in z.read(manifest).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                digest, relative = line.split(maxsplit=1)
                name = prefix + "/" + relative.lstrip("*").removeprefix("./")
                require(name not in verified and sha(z.read(name)) == digest, "manifest " + name)
                verified.add(name)
            require(len(verified) == count, "manifest count")
            parent = "history/NEURA_Research_Package_v" + CHAIN[pos + 1][0] + ".zip" if pos + 1 < len(CHAIN) else None
            require(set(names) == verified | {manifest} | ({parent} if parent else set()), "unaccounted members")
            paths = set()
            for f in row["imported"]:
                p = f["path"]
                require(p.startswith("research/" + prefix + "/") and p not in paths, "curated path " + p)
                paths.add(p)
                b = z.read(p.removeprefix("research/"))
                require(len(b) == f["bytes"] and sha(b) == f["sha256"], "index hash " + p)
                require((root / p).read_bytes() == b, "committed bytes " + p)
            actual = {p.relative_to(root).as_posix() for p in (root / "research" / prefix).rglob("*") if p.is_file() and "__pycache__" not in p.parts}
            require(actual == paths, "curated inventory mismatch " + version)
            rows.append({"version": version, "sha256": expected, "crc": "PASS", "manifest_entries": len(verified), "curated_byte_matches": len(paths)})
            if parent:
                data = z.read(parent)
    return rows

if __name__ == "__main__":
    index = json.loads((ROOT / "research/ARCHIVE_INDEX.json").read_text())
    rows = verify(pathlib.Path(sys.argv[1]).read_bytes(), index, ROOT)
    print(json.dumps({"gate": "M0", "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "platform": platform.platform(), "python": sys.version, "archives": rows, "manifest_entries": sum(r["manifest_entries"] for r in rows), "curated_byte_matches": sum(r["curated_byte_matches"] for r in rows), "result": "PASS"}, indent=2))
