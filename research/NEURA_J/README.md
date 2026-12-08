# Project NEURA — research package v1.1 / Campaign J
The parent archive v1.0 is bundled byte-for-byte, with its own manifest and scripts. See docs/REPORT.md, docs/PROTOCOL.md, docs/LITERATURE.md, checkpoint.json, results/summary.json and figures. All J experiments actually executed on CPU. To rerun in a separate copy (scripts overwrite matching J outputs):

```
python -m pip install -r requirements.txt
python j_train.py
python j_train.py modular:factor:exact modular:opaque:exact
python j_numpy.py
python j_isolated.py
python j_controls.py
python j_verify.py
python j_gamma.py
python j_relational.py
python j_verify_extra.py
python j_analyze.py
```

Do not treat learned fixed-slot codes as a full language. Read limitations and checkpoint. The package is cumulative: historical zip at parent path and J evidence alongside. No proprietary hidden states used. No network required to execute after installing dependencies.
