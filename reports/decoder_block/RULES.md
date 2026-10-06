# Rules for this study (Codex runs READ-ONLY; the director writes and runs its files)
- Codex output format: for every file '=== FILE: <name> ===' + full content + '=== END ==='. Only files directly inside reports/decoder_block/.
- Scripts are run by the director on devon in conda env `adair-distill` from repo root /home/minura/fyp-adair-distill, `taskset -c 0-7,12-31`,
  GPU 0 shared (inference only, batch 1, < 8 GB). Scripts must write their results as JSON into reports/decoder_block/.
- Never invent a number: cite file:line, a measurement from a script in this folder, or a paper URL.
- Do not anchor on the project's earlier hypotheses ("don't bias what we did so far"); earlier attempts are listed only to avoid repeating a measured failure.
- Disk on devon is nearly full: small outputs only.
