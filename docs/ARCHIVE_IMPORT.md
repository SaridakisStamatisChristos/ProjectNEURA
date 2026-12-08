# Archive import and reproduction

The v1.3 cumulative archive is the canonical historical record. Obtain the actual archive from its owner; it is not hosted in this repository yet. Do not substitute regenerated data for the original bytes.

```sh
python tools/import_archive.py /path/to/NEURA_Research_Package_v1.3.zip
```

This verifies the four pinned archive digests, ZIP CRCs and every manifest entry before writing. It imports the original source, documentation, figures and curated text results to `research/`, preserving the historical directory names and generating a SHA-256 inventory. It excludes raw logs and binary model parameters from Git. Original manifests refer to all original entries, including omitted artifacts.

For complete working copies with raw logs, models and nested archives:

```sh
python tools/import_archive.py /path/to/NEURA_Research_Package_v1.3.zip --full
```

Full workspaces are ignored by Git. Run each historical campaign from its own extracted workspace (e.g. `workspaces/v1.3/NEURA_L`) following its original README and requirements. Do not run training in immutable archive copies: outputs may be overwritten.

After examining the public-safe curated files, commit them with Git. Do not commit full ZIPs, raw logs or model binaries. Attach the unchanged cumulative ZIP and checksum as GitHub release assets manually or from a network-enabled authenticated CLI; no release upload is claimed by this bootstrap.

Linux CPU was the historical execution environment. Windows/macOS qualification and external independent replication remain open.
