# Render every diagram to SVG: `make -C docs/diagrams` (needs the typst Python package: pip install -e ".[viz]")
# Only diagrams whose .typ (or style.typ, values.typ) changed are rendered again. values.typ holds the real numbers
# some diagrams draw: regenerate it from the built data with `python docs/diagrams/values.py` (from the repo root).

PYTHON ?= python
SVGS := $(patsubst %.typ,%.svg,$(filter-out style.typ values.typ,$(wildcard *.typ)))

all: $(SVGS)

%.svg: %.typ style.typ values.typ
	$(PYTHON) -c "import sys, typst; open(sys.argv[2], 'wb').write(typst.compile(sys.argv[1], format='svg') + b'\\n')" $< $@

.PHONY: all
