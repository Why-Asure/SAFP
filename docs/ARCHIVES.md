# Private archive tools

The original archive ingestion and table re-analysis tools are retained under
tools/. They reconstruct tables/figures, not trained models, and were built
around the original research archive filenames and internal directory layout.
Use them only in an authorized private workspace with the original archives.

```bash
python tools/import_archives.py --help
python tools/replay.py --help
```

The optional lightweight environment is env/analysis.txt (env/analysis.yml).
The original archives and detailed research outputs remain private.
