## Directories

```
code/dataset/   the script that built the games CSV, and where to download it
code/H1/        the H1 analysis code, in three steps
results/H1/     the numbers behind the writeup: metrics tables and summaries
figures/H1/     the five figures, as they appear in the writeup
```

`code/H1/README.md` explains how to run the pipeline and what each step does.
`code/dataset/README.md` has the download links, the columns and the known
issues with the data.

The datasets are not included; they are far too large. Both READMEs say where
to get them. Cached intermediates are not included either: running the pipeline
rebuilds them into an `artifacts/` folder beside `results/` and `figures/`.

Everything in `results/` and `figures/` was produced by the code in `code/`.
The five figures redraw from the shipped `results/` files alone, so you can
regenerate them without downloading anything.
