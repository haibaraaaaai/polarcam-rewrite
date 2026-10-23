# Polarcam

Camera acquisition and nanorod orientation analysis.

- **`analysis/`**: reusable notebooks and scripts to run yourself or with colleagues.
- **`codex/`**: ideas, trials, drafts and software checks to work on with AI.
- **`docs/guides/`**: instructions and sharing packages.

A useful result from AI exploration becomes a reusable tool in `analysis/` once
its inputs, processing and outputs have been checked and you have chosen to keep
it. Being recent does not make a draft a finished tool.

## Use or share

| Task | Start here |
| --- | --- |
| Make camera recordings | [Polarcam Recording Guide v2](docs/guides/Polarcam%20Recording%20Guide%20v2.docx) |
| Set up the optics and interference cancellation | [Optics Guide v2, based on Hugh's handover](docs/guides/Polarcam%20Optics%20Guide%20v2%20%28originally%20Hugh%20Bowman%20handover%209.9.26%29.docx) — working notes, not a final protocol |
| Prepare samples | [Nanorod Sample Preparation Guide](docs/guides/Nanorod%20Sample%20Preparation%20Guide.docx) |
| Understand intensity-to-angle recovery | [Signal Processing Guide](docs/guides/Signal%20Processing%20Guide/Signal%20Processing%20Guide.pdf) |
| Look up optional GUI controls and plots | [Controls reference](docs/guides/gui_controls.md) |
| Analyse a camera frame stack | [Framestack quickstart notebook](analysis/framestack_analysis/Framestack_quickstart.ipynb) |
| Try a synthetic orientation example | [Example generator](analysis/examples/simulate_intensity_orientation.py) |

For the signal-processing guide, share the whole
[Signal Processing Guide folder](docs/guides/Signal%20Processing%20Guide): PDF,
`optics_simulation.py` and both TIFF masks. Its separate
[source folder](docs/guides/Signal%20Processing%20Guide%20Source) is only needed to
edit/recompile the PDF. Older setup documents in `docs/guides/` remain references;
the table above lists the current starting points.

The analysis tools can be run without an AI chat. They use this repository's code
and Python environment; copying a notebook alone does not include those
dependencies. See [analysis entry points](analysis/README.md).

## Install and launch

On an already configured machine, run `Launch-Polarcam.cmd`.
For a new checkout, use Python >=3.12.10 with Tk support. In PowerShell at the
repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\Launch-Polarcam.cmd
```

For live acquisition, install the IDS peak SDK and camera drivers. Check camera
access in IDS Cockpit, close Cockpit, then install the Python camera bindings:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[camera]"
```

For notebooks, install the analysis tools and open the quickstart:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[analysis]"
.\.venv\Scripts\python.exe -m jupyterlab analysis/framestack_analysis/Framestack_quickstart.ipynb
```

Select this checkout's Python environment as the kernel. Hardware access, actual
frame timing and calibration still need checking on the acquisition machine.

Recordings stay under `data/`, grouped by sample and detector. Generated outputs
and raw data are excluded from Git. Keep recording JSON/diagnostic companions
with their data; the notebooks use them to interpret acquisition settings.

## Working with AI and maintaining the software

| Location | Purpose |
| --- | --- |
| [codex/](codex/README.md) | Exploratory work, drafts, tests and supporting notes; no need to use this for ordinary recording/analysis |
| `src/polarcam/` | Application and shared processing code |
| `scripts/` | Desktop-shortcut installer and local-data import utility |
| `_tmp/`, `.venv/` | Local working files and environment; not sharing material |

The [APD recording notebook](codex/work/apd_recording_analysis/APD_recording_analysis.ipynb)
is still an AI working draft. It stays in `codex/work/` until the reusable version
is ready. The [Codex workspace](codex/README.md) explains the explore → check →
make reusable workflow. Previous locations are recorded in the
[relocation map](codex/notes/relocation_map.json).
