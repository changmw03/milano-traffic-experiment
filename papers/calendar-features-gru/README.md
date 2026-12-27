# Calendar Features for GRU-Based Cellular Traffic Forecasting

## A Single-Grid Case Study in Milan

Myoung Woo Chang, Department of Information and Communication Engineering, Incheon National University

This repository manuscript compares a traffic-only GRU with a GRU that also receives calendar features. It reports the existing experiment on Milan Square 1, November 1-28, 2013; it is not presented as a published or peer-reviewed article.

- [Read the paper (PDF)](Calendar_Features_GRU_Milan.pdf)
- [Download the editable manuscript (Word)](Calendar_Features_GRU_Milan.docx)
- [Read the full text on GitHub](paper.md)
- [BibTeX for cited literature](references.bib)
- [Evidence and artifact hashes](provenance.json)

Across seeds 42, 43, and 44, calendar-feature augmentation reduced mean RMSE by 8.85-13.54% relative to the GRU trained on activity alone. These are within-experiment comparisons, not improvements over published benchmark scores. The study uses one grid cell, one chronological split, and a short test period. No significance test or per-feature ablation is reported.

## Reproduce the experiment

From the repository's `milano-traffic-forecasting` directory:

```shell
python -m pip install -r requirements-lock.txt
python -m unittest discover -s tests
python -m milano.experiment --series outputs/nov01_28/series.csv --config configs/experiment.json --out outputs/paper_reproduction
```

Use a new output directory to preserve the saved experiment. The package lock, original forecasts, histories, and checkpoints are stored under [the research outputs](../../milano-traffic-forecasting/outputs/research_nov01_28/). Download original daily data separately from [Harvard Dataverse](https://doi.org/10.7910/DVN/EGZHFV) if rebuilding the aggregation.

The figures in this folder reproduce the existing experiment plots without selecting a different seed or changing model results. Figure 2 displays actual activity, both GRUs, and persistence on matched targets for seed 42, with Europe/Rome timestamps. Experimental data and citations retain their original sources; no new license is assigned to them here.
