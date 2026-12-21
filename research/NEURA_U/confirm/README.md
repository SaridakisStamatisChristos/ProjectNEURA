# Series 02 replay

From the archive root run sha256sum -c NEURA_U/confirm/SHA256SUMS. From NEURA_U use CPython 3.12.16, NumPy 2.3.5, GCC and Bash on Linux. Run bash confirm/replay.sh and bash triples/replay.sh. Do not disable assertions. Archive model files include sampled training records and final parameters. Trays are regenerated from streams. Each replay checks saved evaluation arrays. Source-only checkout can instead train from scratch. Use the same numerical stack for exact comparisons.

V4 training freeze 07525ee, scoring 81daec4. V5 pilot freeze f8431f3, corrected transport and confirmation freeze 559283e, confirmation scoring b409e81. See confirm/REPORT.md and triples/REPORT.md. These are execution checks and exploratory statistical families separate from the initial language claims.
