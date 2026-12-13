Dataset arrays are generated automatically with:

```bash
python run_experiment.py --stage data
```

The source is TFDS `uc_merced` (official `train` split only), and only original label IDs 5–9 are selected. After a real data run, commit `split_manifest.csv`, `class_names.json`, `dataset_summary.json`, and the near-duplicate audit CSV. The `.npz` RGB arrays are intentionally gitignored due to size.

For scientific integrity, visually review any flagged cross-split near-duplicate candidates before claiming leakage-free data. The source byte hashes are checked when the same manifest is reloaded. This directory initially contains documentation rather than made-up data.
