# E0 hierarchy-to-update-utility diagnostic

Run from the repository root, without installing packages:

```powershell
python -B -m research_integration.hguc_e0.run_e0 --phase audit
python -B -m research_integration.hguc_e0.run_e0 --phase offline
python -B -m research_integration.hguc_e0.run_e0 --phase export
```

`python` here is the installed Python 3.14 with NumPy, scikit-learn and the local NLTK WordNet 3.0 corpus. All primary caches are read-only. The original frozen protocol is `E0_PROTOCOL.md`; the explicitly exploratory recovery amendments are in `E0_B_PROTOCOL_AMENDMENT.md`. Outputs are confined to this directory. No benchmark was launched.

The E0-A GPU preflight failed at JSON serialization before interventions. `E0_UPDATE_FAILURE.md` preserves that failure and documents the E0-B recovery. The first routed-only selection was infeasible under its frozen matching calipers; the **forced-admission oracle** amendment subsequently executed three bounded branches, not a deployable method.

E0-B reproduction requires new trial IDs to avoid overwriting existing outcomes:

```powershell
$py = 'C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\python.exe'
& $py -B -m unittest research_integration.hguc_e0.test_serialization research_integration.hguc_e0.test_update_contract -v
& $py -B -m research_integration.hguc_e0.run_e0 --phase update --execute --trial-id repro_glass_20 --domain glass_blur --probe-start 20
& $py -B -m research_integration.hguc_e0.summarize_e0b
```

The new trial writes only to `trials/repro_glass_20/`. The summarizer validates and aggregates the three **original** frozen trial IDs, not arbitrary reruns. The existing glass result is `E0_UPDATE_RESULTS.csv`; the other raw results are `trials/defocus_40/E0_UPDATE_RESULTS.csv` and `trials/shot_60/E0_UPDATE_RESULTS.csv`. `E0_COUNTERFACTUAL_SUMMARY.csv` holds paired contrasts, `E0_B_VALIDATION.json` checks state/probe identity and output consistency, and `E0_UPDATE_EXECUTION_REPORT.md` interprets the bounded experiment. `E0_VERDICT.md` gives the research decision.
