# Archive import and reproduction

The v1.3 cumulative archive is the canonical historical record. Download the canonical ZIP from the [research-v1.3 release](https://github.com/SaridakisStamatisChristos/ProjectNEURA/releases/tag/research-v1.3). Do not substitute regenerated data for the original bytes.

```sh
python tools/import_archive.py /path/to/NEURA_Research_Package_v1.3.zip
```

This verifies the four pinned archive digests, ZIP CRCs and every manifest entry before writing. It imports the original source, documentation, figures and curated text results to `research/`, preserving the historical directory names and generating a SHA-256 inventory. It excludes raw logs and binary model parameters from Git. Original manifests refer to all original entries, including omitted artifacts.

For complete working copies with raw logs, models and nested archives:

```sh
python tools/import_archive.py /path/to/NEURA_Research_Package_v1.3.zip --full
```

Full workspaces are ignored by Git. Run each historical campaign from its own extracted workspace (e.g. `workspaces/v1.3/NEURA_L`) following its original README and requirements. Do not run training in immutable archive copies: outputs may be overwritten.

Keep full ZIPs, raw logs and model binaries in the release archive and extracted workspaces. The curated Git import preserves the original selected files byte-for-byte.

Linux CPU was the historical execution environment. Windows/macOS qualification and external independent replication remain open.

## GitHub-assisted migration (no local Git required)

Publishing the `research-v1.3` release triggered the bounded archive import workflow. The workflow verified all four archive hashes and all manifests, imported the curated research tree, syntax-checked Python, and pushed the `archive-import/v1.3` review branch. It does not merge automatically or run model training. The workflow never force-pushes.
