# Project NEURA v3 evidence

This public archive preserves the original pilot and Series 01–06 ZIPs, including experiment logs, raw arrays, evaluation records and saved policy weights. File contents vary by study. Saved weights do not imply resumable optimizer state. Historical references to private storage in the original ZIPs describe their status before publication.

## Restore all seven ZIPs

Use Git and Python 3.9 or newer. From a terminal run

```sh
git clone --single-branch --depth 1 --branch archive/v3-evidence https://github.com/SaridakisStamatisChristos/ProjectNEURA.git NEURA-evidence
cd NEURA-evidence/evidence/v3
python restore.py
```

On Linux use `python3` if needed. Allow about 1.6 GB of free space before cloning. The script joins 81 binary parts of up to 6 MiB each, verifies the original SHA-256 digests and tests every ZIP member. It writes 483,844,603 bytes under `restored/`. Extract each ZIP into its own directory to keep the separate versions intact. No Git LFS or third-party Python packages are needed for restoration.

| Archive | Contents |
|---|---|
| U2-Pilot01 | First visual signaling pilot |
| Series01 | Familiar signaling and withheld combinations |
| Series02 | Distractor exposure and three-factor experiments |
| Series03 | Roles and temporal sequence |
| Series04 | Hierarchical depth and exchange |
| Series05 | Feedback, population turnover and growth |
| Series06 | Internal replication and sensitivity tests |

The [research checkpoint](https://github.com/SaridakisStamatisChristos/ProjectNEURA/blob/e080e71e72557e26ef94eee07509d8d055fe78c1/research/NEURA_U/checkpoint.json) records the source revisions and original hashes. The [manuscript](https://github.com/SaridakisStamatisChristos/ProjectNEURA/blob/e080e71e72557e26ef94eee07509d8d055fe78c1/research/NEURA_Z/NEURA-v3-Manuscript.md) describes the results and limitations. External replication remains open.
