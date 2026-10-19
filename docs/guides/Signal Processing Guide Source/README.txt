Rebuild the Signal Processing Guide

Keep the .tex file and both PNG images together in this folder.
With a standard TeX Live or MiKTeX installation, run from this folder:

    latexmk -pdf -interaction=nonstopmode -halt-on-error "Signal Processing Guide.tex"

Alternatively run pdflatex twice on the same .tex file, or upload the three
files to an ordinary LaTeX project and select pdfLaTeX.

The document uses standard packages: geometry, fontenc, amsmath, amssymb,
newtxtext, newtxmath, booktabs, array, enumitem, microtype, graphicx and hyperref.
There are no external bibliography, font, style or data files to copy.

The resulting PDF can replace the PDF in the neighbouring reader package.
The reader package also contains optics_simulation.py and the two TIFF masks;
those three files are not required to compile this document.
