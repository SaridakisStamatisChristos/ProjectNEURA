"""Join Project NEURA v3 evidence parts, verifying original ZIP bytes and CRCs."""
import hashlib
from pathlib import Path
import tempfile
import zipfile

root = Path(__file__).resolve().parent
output = root / "restored"
output.mkdir(exist_ok=True)
for line in (root / "SHA256SUMS").read_text(encoding="ascii").splitlines():
    expected, name = line.split()
    dest = output / name
    parts = sorted((root / "parts").glob(name + ".[0-9][0-9][0-9]"))
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        tmp = Path(scratch) / name
        digest = hashlib.sha256()
        with tmp.open("wb") as stream:
            for index, part in enumerate(parts):
                if part.name != f"{name}.{index:03d}":
                    raise ValueError(f"Missing part {index} of {name}")
                block = part.read_bytes()
                digest.update(block)
                stream.write(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
        with zipfile.ZipFile(tmp) as archive:
            damaged = archive.testzip()
            if damaged is not None:
                raise ValueError(f"Damaged entry {damaged} in {name}")
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
                raise FileExistsError(f"Move the conflicting file before restoring {dest}")
        else:
            tmp.rename(dest)
        print("Verified", name, dest.stat().st_size, expected)
