# Restoring M–O research evidence

At b330823, 45 original Actions ZIPs (781,775,827 bytes) from ledger runs were copied without modification and verified against GitHub SHA-256, byte counts and internal ZIP CRCs. The private backup volumes contain the complete inventory and volume-specific SHA256SUMS. The three intermediate N0 attempts are retained for provenance only. These are separate from the historical v1.3 release and earlier candidate bundles. Source expiry dates apply to Actions.

```text
90530cad1aa131f675fc9c6a17d849ed5d436a778447d1898f708e9bdf2ff3ad  NEURA-M1-M3-M5.zip
22a518e57efa4be5c503db2f499c462bd8224efbd4aa259a437ecfe9b885a212  NEURA-M4.zip
c96b7ccfdd059939c23fa3222959d80bd969e93aadd71c429f1b7e3c0d7d9ac4  NEURA-N-O.zip
```

Check volume hashes with sha256sum. Extract each volume into a separate directory and run `sha256sum -c SHA256SUMS` inside it. Look up the artifact by run and ID in [checkpoint](../research/NEURA_M/checkpoint.json). Each inner filename is the decimal ID plus .zip. Unpack required input archives into separate directories for offline replay. Legacy workflow downloads by artifact ID will expire. Checkpoint v2.2 uses id and digest (sha256 prefix) throughout, and expired is a snapshot at backup time. Recovery metadata describes a dated audit point. Resolve the live ref before continuing.
