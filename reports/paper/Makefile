# Build the S6 note. Needs a TeX distribution with latexmk (TeX Live: latex-recommended,
# latex-extra, fonts-recommended, science).
main.pdf: main.tex macros.tex refs.bib sections/*.tex figures/*.tex figures/data/*
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C main.tex
	rm -f main.bbl

.PHONY: clean
