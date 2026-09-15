# UB Data Intensive Computing — Phase Report Template

A LaTeX template for CSE 587 (Data Intensive Computing) phase reports at the
University at Buffalo. Styled with the official UB blue palette.

## Files

| File | What it is |
|---|---|
| `main.tex` | The document. **All group-specific settings live in the CONFIG block at the top.** |
| `ubdic.sty` | All styling — colours, title page, headings, boxes, code listings. You should not need to edit this. |
| `sections/*.tex` | One file per section. Split this way so several people can write at once without merge conflicts. |
| `references.bib` | Bibliography (BibTeX). |
| `figures/` | Put your plots and images here. |

## Getting started on Overleaf

1. Zip this folder and upload it: **New Project → Upload Project**.
2. Set the main document to `main.tex` (Menu → Main document).
3. Compiler: **pdfLaTeX**. Bibliography is BibTeX — Overleaf runs it automatically.

## Add the UB logo

The title page looks for a file called **`ub-logo.png`** in the project root.
If it isn't there, the template falls back to a clean text lockup, so the
project always compiles — but for a submitted report you want the real mark.

Download the official file from UB's brand site (no login needed; the links
go to Buffalo Box):
<https://www.buffalo.edu/brand/resources-tools/downloads.html>

Use **Master Brand Logos → University Lockup, Horizontal**, in PNG or PDF.
Rename it to `ub-logo.png` (or point at it with `\ubLogoFile{...}` in
`main.tex`) and drop it in the project root. That's the only asset you need.

> The logo is a UB trademark. Use it per the brand guidelines — don't recolour,
> stretch, or redraw it.

## Filling in your details

Everything is in the CONFIG block of `main.tex`:

```latex
\ubPhase        {2}
\ubProjectTitle {Predicting Transit Delays in Erie County}
\ubGroupNumber  {Group 14}
\ubGroupName    {Bulls Analytics}

\ubMember{Ada Lovelace}{50123456}{alovelac}
\ubMember{Alan Turing}{50123457}{aturing}
```

Add one `\ubMember{Name}{Person Number}{UBITName}` line per person — the title
page table grows automatically.

## Style commands you can use in your writing

```latex
\begin{ubnote}[Optional title] ... \end{ubnote}       % light blue note box
\begin{ubkey}[Key finding]     ... \end{ubkey}        % solid blue header box
\begin{ubcaution}[Caution]     ... \end{ubcaution}    % orange warning box

\ubchip{F1 = 0.91}        % small inline metric badge
\ubaccent{important}      % bold UB blue text
\ubterm{Term}             % bold sans, for defining a term
\ubdivider                % thin horizontal rule
\ubplaceholder{text}      % dashed placeholder box where a figure will go
```

Tables use `\ubheaderrow` for the blue header band, `\ubth{...}` for the
header cell text, and `\ubaltrow` for a tinted alternating row:

```latex
\begin{tabularx}{\textwidth}{@{}X C{2cm} C{2cm}@{}}
  \ubheaderrow
  \ubth{Model} & \ubth{Accuracy} & \ubth{F\textsubscript{1}} \\
  \midrule
  Baseline & 0.612 & 0.380 \\
  \ubaltrow
  XGBoost  & 0.891 & 0.864 \\
  \bottomrule
\end{tabularx}
```

Code blocks are pre-styled — just use `lstlisting`:

```latex
\begin{lstlisting}[language=Python,caption={What it does.},label={lst:x}]
df = pd.read_parquet("data/clean.parquet")
\end{lstlisting}
```

## Colours

`UBBlue` (`#005BBB`) is the primary. Also available: `HarrimanBlue`,
`VictorBlue`, `NiagaraWhirlpool`, `LakeLaSalle`, `SolarStrand`,
`LetchworthAutumn`, `OlmstedGreen`, `CapenBrick`, `BronzeBuffalo`,
`BairdPoint`, `TownsendGray` — all official UB palette values from
<https://www.buffalo.edu/brand/creative/color/color-palette.html>.

## Compiling locally

```bash
pdflatex main
bibtex   main
pdflatex main
pdflatex main
```

or just `latexmk -pdf main.tex`.

## Nicer fonts (optional)

The template uses Charter + Helvetica, which exist in every TeX
installation. On Overleaf you can uncomment `\usepackage{inconsolata}` near
the top of `ubdic.sty` for a much better code font.
