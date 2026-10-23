# Work with Codex

Ideas, trials, working drafts and software maintenance live here. You do not
need to browse or run these files to use the GUI, the guides or the reusable
tools in [analysis/](../analysis/README.md).

The distinction is **exploring a method versus having a tool you can use**.
It is not based on the date of the work. A draft may already contain useful plots
and still need work before it belongs in `analysis/`.

## Explore → check → make reusable

1. Explore a topic in `work/<topic>/`: quick scripts, comparisons, draft notebooks
   and intermediate plots can stay together.
2. Choose the result or method worth keeping and check its behaviour and limits.
3. Make the usable version in `analysis/`: clear inputs/settings, documented
   dependencies and outputs, and no reliance on one-off Codex scripts or caches.
   Test that it runs with its declared inputs. It can still use shared `src/` code.
4. Once that version works and you are happy with it, archive or remove the
   exploration. Retain any source or reference needed to reproduce the result.

Keep regression checks for maintained tools; they are maintenance files rather
than disposable research trials. Nothing is promoted simply by moving a folder.

## Contents

| Location | Purpose |
| --- | --- |
| [work/apd_recording_analysis/](work/apd_recording_analysis/APD_recording_analysis.ipynb) | APD notebook still being developed and reviewed |
| `work/signal_processing_guide/` | Mask/figure builders and supporting calculations; the usable package is already in `docs/guides/Signal Processing Guide/` |
| `tests/` | Software regression checks, including fake-camera tests |
| [notes/](notes/README.md) | Implementation decisions, background references and check commands |
| [archive/](archive/README.md) | Earlier explorations retained together with local results |
| [parked/](parked/README.md) | Retired or unadopted approaches that may be useful later |

Generated results, private correspondence, raw data and Python environments stay
out of Git. In particular, `source_review/` is local material. Historical output
and provenance files may still contain old paths; use the
[relocation map](notes/relocation_map.json) to find their current location.
