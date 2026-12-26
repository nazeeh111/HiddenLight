# Article source

The single driver is [main.tex](main.tex). The reference list is embedded in the source and the seven figures are vector PDFs. No bibliography processor, shell escape, external downloads, custom fonts or nonstandard class are required after installing a complete TeX distribution. The manuscript contains no project branding. Add author details and submission metadata before submitting it anywhere.

## Compile the exact source bundle

Run from the checkout root with Python and a local TeX distribution.

```sh
mkdir -p work/article
python -m scripts.bundle_paper work/Source.zip
unzip work/Source.zip -d work/article
cd work/article
pdflatex -halt-on-error -interaction=nonstopmode main.tex
pdflatex -halt-on-error -interaction=nonstopmode main.tex
```

Alternatively, from the unpacked directory use `tectonic --keep-logs main.tex`. The release PDF was compiled from an unpacked bundle with Tectonic. Check that all references resolve and inspect every page. The archive contains only the necessary TeX inputs and figure files. The compiled article is distributed separately.

## Evidence

The table macros in `numbers.tex` come from [the numerical exporter](../scripts/paper_numbers.py). The figures use the released simulated inputs and [the plotting script](../scripts/figures.py). The [reproduction guide](../docs/reproduction.md) explains how to check trace arithmetic and regenerate simulation inputs. Timing measurements depend on host conditions and should be recorded anew when rerunning an experiment.

## Source checks

The bibliography gives the archival papers where available. The sensor discussion also cites the manufacturer's CNH guide, and the measurement replay identifies the authors' repository revision. References include product documentation and preprints as labeled. The new interference example is a pilot plot derived from the saved decision scores. Rebuild it with `python -m scripts.figures --only selection --out work/figures`. No supplementary dataset is required to compile the manuscript.
