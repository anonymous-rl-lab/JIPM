# Test-only RNA parent assignment audit in PARPi

From the repository root, restore the original PARPi inputs and run the crossed-input fitting script:

```bash
python studies/correspondence/materialize.py parpi
python studies/insights/jipm_mining/crossed_parpi/fit_cross.py --bundle studies/correspondence/parpi --out output/crossed_parpi --workers 1
```

Each of the twelve training fits is compared with the deposited reference before attaching test outcomes. The experiment changes the correspondence presented to the fitted model at test time.
