#!/bin/sh
set -eu
cd "$(dirname "$0")"
for pass in 1 2 3 4; do
  pdflatex -interaction=nonstopmode -halt-on-error manuscript108.tex
  pdflatex -interaction=nonstopmode -halt-on-error supplement108.tex
done
