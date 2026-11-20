# E1 source-anchored taxonomy-direction screening

This isolated E1 experiment reuses verified E0/P1 states and probes. Start with `E1_PROTOCOL.md` and `E1_FEASIBILITY.md`; `REPORT.md` gives the measured outcome and `VERDICT.md` the decision.

From the repository root, with no package install or data generation:

```powershell
$py = 'C:\Users\s2\cl try\DOCO\reproduction_setup\.runtime\mamba\envs\doco\python.exe'
& $py -B -m unittest research_integration.hguc_e1.test_math -v
& $py -B -m research_integration.hguc_e1.run_e1 --domain glass_blur
& $py -B -m research_integration.hguc_e1.run_e1 --domain defocus_blur
& $py -B -m research_integration.hguc_e1.run_e1 --domain shot_noise
& $py -B -m research_integration.hguc_e1.summarize
```

The runner refuses to overwrite `trials/<domain>`; preserve existing results and use a new isolated output directory if repeating. Each trial writes its exact preflight/source manifest, five pre-arm checkpoints, raw `results.csv`, native logs and progress JSON. The aggregated `E1_PAIRED_OUTCOMES.csv` and `E1_VALIDATION.json` are recomputable from those read-only trial artifacts. No native DOCO or P1 code was changed.
