#!/usr/bin/env bash
# Rebuild docs/MegaDescriptor_FineTuning_Seeds_Bootstrap.pdf from results/*.csv.
# Needs xelatex (TeX Live) with TeX Gyre Heros.
set -euo pipefail
cd "$(dirname "$0")"
python3 make_tables.py ../../results .
for _ in 1 2; do xelatex -interaction=nonstopmode -halt-on-error bericht.tex > build.log; done
cp bericht.pdf ../MegaDescriptor_FineTuning_Seeds_Bootstrap.pdf
echo "→ docs/MegaDescriptor_FineTuning_Seeds_Bootstrap.pdf"
