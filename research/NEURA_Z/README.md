# Series 06 • Campaign Z

Read REPLICATION.md for the two questions, METHODS.md for the frozen decisions, and EXTERNAL.md for independent returns. The implementation and data files in this directory are for internal replication. The implementation-free brief and blank form alone can be given to a separate investigator. No external contact has been made.

## Reproduction levels

1. **Portable results.** In a research checkout enter research/NEURA_Z. Use Python 3.12 with NumPy 2.3.5. Run python portable.py then python analysis.py. The first command regenerates each target and tray and restores the ordered decision indices for every scorer. It checks each vector against the archived SHA-256 digest and recalculates its accuracy. Compression stores the chosen object per stimulus or shuffled source plus any trial exceptions. Uniform random guesses and fixed positions use the deterministic schedule. The second command redoes the replication statistics and all eleven original tests from per-lineage records. The original cases are not individual bootstrap units.
2. **Full frozen replay.** Extract the private archive. In NEURA_Z run python replay.py with GCC available. This checks file hashes, compiles the visual front end, runs five smoke arms, verifies the training records, rerenders the evaluation views, recomputes decisions from the private weights and checks a second forward implementation in a fresh process. The raw training trials store target, packet digits, chosen position and binary reward. The generator reconstructs the tray. Weights include the final states and the primary halfway state. No optimizer resume state is implied.
3. **New training.** Use a disposable clean project copy. Keep the protocols, code and splits. In NEURA_Z remove only the copy's generated data directory, policies.json, pilots.json, results.json, summary.json and trials-*.json. Then run python replay.py --train. Runs are serial. New numerical environments can produce different weights. Preserve differences as new evidence.

The Windows and Linux CI jobs compile the sensor, test all treatments on small cases and reproduce the portable analysis. The full frozen weight archive is private. CI does not download the archive or launch a full training sweep.

## Evidence and limits

The analysis uses the original four early reporting directories NEURA_U, NEURA_W, NEURA_X and NEURA_Y next to NEURA_Z. Included U entries cover the primary V endpoints as well. The original series archives are separate. The frozen policy lock identifies compressed training files by hash. Different ZIP encoders can generate different bytes for the same arrays. The package check uses the original bytes and the frozen forward replay checks the numerical arrays.
