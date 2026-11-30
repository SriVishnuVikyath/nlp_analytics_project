# Signal Desk data collection

The project specification calls for at least 2,000 labeled texts across four
classes, plus a shifted test set of at least 200 texts with the same classes.
The collector uses arXiv abstracts and their source-provided primary categories:
`cs.CL`, `cs.CV`, `cs.LG`, and `cs.AI`. It samples 500 abstracts per class from
the 2022-2026 window and 50 per class from 2018-2020, using seed 42. The API
returns the newest matching records first; the collector randomly samples from
those candidates. The manifest records the actual date ranges. The older
submission period is the distribution-shift test set.

Run from the project folder with network access:

```powershell
python scripts/collect_arxiv.py
```

The script uses only Python's standard library, waits at least 3.1 seconds
between API requests, deduplicates by arXiv identifier, stores abstracts and
source metadata, and omits author names, usernames, and email addresses. It
writes `data/raw/arxiv_signal_desk.csv` and
`data/raw/collection_manifest.json`. The collection completed on 2026-11-30:
2,000 main rows and 200 shifted rows, with the target count in every class.
The training, validation, and original test split should be created later from
the `main` rows with a fixed seed; the `shifted` rows must remain separate.
In this collection, the main rows span 2026-11-02 through 2026-11-27, and the
shifted rows span 2020-12-07 through 2020-12-31. The API results are ordered by
submission date, so these observed ranges are narrower than the query windows.

Source: [arXiv API User's Manual](https://info.arxiv.org/help/api/user-manual.html)
and [arXiv API endpoint](https://export.arxiv.org/api/query). arXiv abstracts
are returned by the public API. arXiv's API terms distinguish descriptive
metadata, which is available under CC0, from e-print content, whose
redistribution requires permission from the applicable copyright holder. The
raw abstract CSV is excluded from Git; review per-submission licenses before
publishing the text corpus.

