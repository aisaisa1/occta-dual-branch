# PART 11 start on the RTX 5080: pull setup-5080, verify, then run PART 11

The `setup-5080` branch on `occta` already contains everything PART 11 needs:
- this file;
- `PART11_5080_ONLINE_RATIO_SENS_PROMPT.md`;
- `AUDIT_ICIP/` with the approved `PREREG_ONLINE.md` (incl. the §6b decision rules).

On the 5080 only a pull is needed. Nothing has to be copied by hand.

## 1. Update the working copy (no GPU, no deletion)
1. Go to the repo root of the 5080 working copy (the one that produced `PACE_FINAL`, branch `setup-5080`).
2. Run `git status`.
   - If there are uncommitted changes to tracked files: STOP and report them. Do not discard, reset or stash them
     without the researcher.
   - Untracked run outputs are fine.
3. Run:
   ```
   git fetch occta
   git checkout setup-5080
   git pull --ff-only occta setup-5080
   ```
   If the fast-forward fails (local commits not on occta), do not rebase or force. Report `git log --oneline -5` for
   both `HEAD` and `occta/setup-5080`, then stop.

## 2. Verify
- `git log -1 --format=%s` contains "PART 11 prompt and AUDIT_ICIP merged into setup-5080".
- These files exist:
  - `research_integration/port_5080/PART11_5080_ONLINE_RATIO_SENS_PROMPT.md`
  - `research_integration/port_5080/AUDIT_ICIP/PREREG_ONLINE.md` (contains "## 6b. Aturan keputusan")
  - `research_integration/port_5080/AUDIT_ICIP/AUDIT_ICIP.md`
  - `research_integration/port_5080/PACE_FINAL/05_unknown_ratio/e5a_per_domain.csv` (PART 7 results)
- All text files are LF: Python `open(f,'rb').read().count(b'\r\n') == 0` for the three .md files above.
- The stored logits PART 11 reads exist under `$VRDD_WORK_ROOT/DOCO_SM/runs/` (Textures seed 1 PO_LR and A0; PART 7
  r 0.75/0.90 PO_LR; LAION-C seeds 1-3 PO_LR) and in the DINOv2 caches. List anything missing as BLOCKED for that
  section only.
- The GPU is idle: `nvidia-smi` shows no other compute process.

## 3. Run
Follow `research_integration/port_5080/PART11_5080_ONLINE_RATIO_SENS_PROMPT.md` from §0. That includes committing
amendment A11 and the PREREG copy **before** any run, the order A → B → C, and the decision table §E.

Commit results to `setup-5080`, push to `occta setup-5080`, and end commit messages with
`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
