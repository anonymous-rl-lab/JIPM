# External PARP inhibitor comparison

The default paper command `base parpi` checks the released PARPi scores on the original combinations, fits the four calibration coefficients, and scores the nominations. The external K-PMF-b and MF-b predictions in that comparison come from the fitted published-reference adapter.

## Optional training from public measurements

Run the following from this directory using the environment pinned in `requirements.txt`. CPython 3.12.14 and Linux x86-64 were used for the recorded fits. Set each absolute path below to a working location. The study includes the original adapter sources, protocol, split assignments, convergence settings, and source manifests.

```bash
python -m pip install -r requirements.txt
python code/prepare_refit.py --source-dir . --workdir /absolute/empty/refit --raw-dir /absolute/raw --download
python code/refit_all.py --root /absolute/empty/refit --dry-run
python code/refit_all.py --root /absolute/empty/refit
```

Preparation verifies five public files totalling 415,844,713 bytes. These are the two GSE284018 count files, guide reference, GEO metadata and the K562 GWPS H5AD. URLs, sizes and SHA-256 checksums are in `raw/`. Supply verified local files in the raw directory to use the same command without `--download`. The mappings retained under `parp_data/rna/` fix gene identifiers for the historical inputs. Preserve the raw directory for the duration of fitting and scoring. See [the full driver instructions](docs/FULL_REFIT.md).

The training driver verifies the scientific inputs and training-only access audit before fitting. The workflow fits the kernel and external adapter, seals the predictions, extracts the evaluation targets and scores the frozen predictions. The EMF source snapshot is MIT licensed and NG-MC is GPL-3.0 licensed. Both commits, original licenses, source checksums, citations and the scope of the CPU adapters are documented in [SOURCES.md](SOURCES.md), `external_sources/` and `external_models/LICENSES/`. The supplied validation records document the original input rebuild and dry run. A direct public-source refit requires access to the original files.
