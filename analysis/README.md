# Reusable analysis tools

Start here for scripts and notebooks you can run yourself or with colleagues,
without continuing an AI conversation.

| Tool | Inputs and purpose |
| --- | --- |
| [Framestack quickstart](framestack_analysis/Framestack_quickstart.ipynb) | A camera frame stack and matching minimum background → spot inspection, saturation checks and r/theta statistics |
| [Synthetic orientation example](examples/simulate_intensity_orientation.py) | No experimental input → known-angle examples for trying detection and averaging in the GUI |

The quickstart's optional median/p95 comparison also needs the raw background
capture. Keep available JSON and diagnostic companions beside the recordings.
Detection results remain candidates, not confirmed rods or hinges.

Use this repository's Python environment and `src/polarcam/` code. These tools
do not depend on the exploratory scripts in `codex/`; copying a notebook alone
does not include its software dependencies. Setup and launch commands are in the
[root README](../README.md). To generate the synthetic example, run from the root:

```powershell
.\.venv\Scripts\python.exe analysis/examples/simulate_intensity_orientation.py
```

For portable measured-mask recovery, share the separate
[Signal Processing Guide package](../docs/guides/Signal%20Processing%20Guide),
which includes its PDF, Python file and both masks.

New ideas and unfinished workflows belong in [codex/work/](../codex/README.md).
Once you have chosen and checked a method, put its usable notebook/script here
with clear inputs, settings and outputs. Then archive or remove its exploratory
scaffolding. The APD notebook is still at that drafting stage.

Generated results and raw data stay local. Clear notebook outputs before a
source-code commit; keep local executed copies when useful.
