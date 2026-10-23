# Implementation notes

Supporting references for the [Codex workspace](../README.md). For operating the setup or
sharing instructions with colleagues, use the [guides](../../docs/guides) linked from
the [root README](../../README.md).

| Reference | Purpose |
| --- | --- |
| [Angle reconstruction](angle_reconstruction.md) | Implementation conventions, model choices and numerical checks |
| [Interference investigation](history/interference_investigation.md) | Historical diagnostic definitions, calculations and debugging notes |
| [Changelog](history/changelog.md) | Historical development notes; Git records subsequent changes |
| [Relocation map](relocation_map.json) | Old → new paths from the 23 October cleanup |
| [Parked approaches](../parked/README.md) | Retired code and methods retained for reference |

The shared annular model is in `src/polarcam/optics.py`. The portable measured-mask
model is `docs/guides/Signal Processing Guide/optics_simulation.py`, also retained
in `codex/work/signal_processing_guide/` with the figure-generation helpers. These
two mask-script copies are currently identical; keep them in sync when updating
the shared guide package. The broader old recovery interface is parked.

## Checks

From the repository root, with its configured Python environment:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s codex/tests -v
.\.venv\Scripts\python.exe codex/tests/test_interference_metrics.py
.\.venv\Scripts\python.exe -m unittest discover -s codex/work/apd_recording_analysis -p test_apd_analysis.py -v
```

The interference-metrics file contains standalone checks that unittest discovery
does not run. Parked code has its own explicit test commands in its README.
Synthetic checks verify software behaviour, not camera timing, stage response or
experimental validity. Keep the regression tests with the software.

`scripts/Install-DesktopShortcut.ps1` installs the launcher shortcut.
`scripts/import_local_data.py` copies local inputs with hash checks and records
them in `data/index.csv`; it does not need the deleted data README or catalogue.
The synthetic orientation example is under `analysis/examples/`.

Keep generated results, raw recordings, private emails and whole Python
environments out of Git. Notebook outputs should be cleared before committing;
local executed backups may be retained. Folder moves do not constitute a new
analysis or hardware validation.

## Source attribution and history


Hugh Bowman's `polarcam_live/` implementation was imported from local Polarcam_v3
revision `5fe41d5bdd9f089a441f30554888c0b4773e62a7` (10 September 2026), on
15 September. The 17 upstream Python files were initially copied byte-for-byte
into `src/polarcam/live/` in commit `bb47c6490379f4c8ae90cbfe6d3e4315dad2792c`;
subsequent targeted changes mean the current tree is no longer identical.
Hugh developed the v3 application on Daping Xu's earlier camera software; the
upstream history also records contributions under Hugh T. This is a snapshot
import, not a merge of upstream history.

The existing [LICENSE](../../LICENSE) is unchanged. The imported checkout had no
top-level project licence; this import does not assign a new licence to Hugh's
contributions. Permission and applicable notices for redistribution remain to be
resolved. Calibration assets, backgrounds, recordings and the original Python
environment were not included in that source import. A Git checkout alone is
therefore not an equivalent deployment of the lab installation.

Earlier application versions remain in Git at
`6c36303084b4ff799a277166df016b8b62e9c53d`. Removed historical Markdown files can
also be recovered through Git; they are not current operating instructions.
