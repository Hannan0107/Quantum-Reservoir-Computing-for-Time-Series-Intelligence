# QQQ / GLD runs for the QMI submission

This branch (`qmi-revisions`) is being run on two machines. The owner's laptop runs **SPY**.
This machine runs **QQQ and GLD** only. These instructions are for the Claude Code session on this machine.

> **On the owner's laptop** (the repo is under `C:\Users\Dell\Desktop\`), this file does not apply: that machine runs SPY.
> Don't start QQQ/GLD runs there.

## Rules
- Run **only QQQ and GLD**. Never run anything for SPY, and never edit, delete or commit any `*_SPY*` file.
- **Do not run the classical step** (`benchmark_classical.py`). Its QQQ/GLD results are already committed
  (`classical_predictions_*.csv`, `benchmark_*`); `dm_test.py` reads them.
- Do not change the experiment code, the grid, the seeds or `data/*.csv`. All of them are frozen for the paper.
  If something crashes, report the error to the person rather than patching the code.
- Push results to the branch **`qmi-qqq-gld`**, never to `qmi-revisions` or `master`.
- Never commit `logs/`.

## Setup (once)
1. Python **3.11** must be available as `py -3.11` (the Windows launcher). Check with `py -3.11 --version`.
2. `py -3.11 -m pip install -r requirements.txt`. The versions are pinned so the results match the SPY run. Don't upgrade them.
3. `git checkout -b qmi-qqq-gld`
4. Quick check that it works: `py -3.11 experiment_finance_simulation.py --mode grid --ticker QQQ --n-qubits 4 --periods 1y`.
   It should start printing `[1/...] period=1y ...` lines. Stop it after a couple of configs. The finished ones are
   saved and will be skipped later.

## What to run
Each ticker needs four grids (q10, q8, q6, q4; 1000 configs each), then the champion step, then the DM test.
`handoff\run_ticker.ps1` does all of that in order. It sets one BLAS thread per process and appends to `logs\`.

Run **one process per physical CPU core**, at most. Check with `(Get-CimInstance Win32_Processor).NumberOfCores`.

- **2 cores:** one runner per ticker.
  ```
  Start-Process powershell -WindowStyle Minimized -ArgumentList '-NoProfile','-File','handoff\run_ticker.ps1','-Ticker','QQQ'
  Start-Process powershell -WindowStyle Minimized -ArgumentList '-NoProfile','-File','handoff\run_ticker.ps1','-Ticker','GLD'
  ```
- **4+ cores:** split each ticker into two lanes. The lanes with `-NoFinal` run only grids. The other lane runs
  the champion step when it finishes, but only if all four grids are complete. If the champion step was skipped,
  rerun `handoff\run_ticker.ps1 -Ticker <T> -Qubits none` once the other lane is done.
  ```
  run_ticker.ps1 -Ticker QQQ -Qubits 10,4          run_ticker.ps1 -Ticker QQQ -Qubits 8,6 -NoFinal
  run_ticker.ps1 -Ticker GLD -Qubits 10,4          run_ticker.ps1 -Ticker GLD -Qubits 8,6 -NoFinal
  ```
- Also start `handoff\keep_awake.ps1` in the same way. It stops Windows idle-sleeping while experiments run.
  It does **not** stop sleep when the lid closes, so the laptop must stay plugged in with the lid open.

On launching: don't pass `-ExecutionPolicy Bypass` if the session's permission mode blocks it. If scripts are blocked,
ask the person to run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` themselves.

## Time
On a 2-core i3 laptop, one ticker takes about 13 days of runtime on one core (q10 ~4.7 d, q8 ~3.5 d, q6 ~2.6 d,
q4 ~1.9 d, champion 0.5–1.8 d). A faster machine is quicker. Configs get slower as the period grows (1y → 10y), so
estimate the time left from the configs still to run, not from configs per hour so far.

## Progress, pausing, resuming
- Progress: `logs\runner_<T>.log` (start/end markers) and the row count of `qrc_grid_<T>_q<N>_val.csv`.
  Grid logs can stay unchanged for a while because Python buffers output. Check python CPU use instead.
- Pause: stop the `run_ticker.ps1` powershell processes **first**, so they can't move on to the next step. Then stop
  their `py`/`python`/`cmd` child processes and `keep_awake`. Only stop processes this setup started.
- Resume: rerun the same `run_ticker.ps1` commands. Configs already in the CSV are skipped. A config interrupted
  mid-run is redone.
- Ask the person before resuming after a pause, or before starting anything that takes days.

## Saving results
Commit and push to `qmi-qqq-gld` regularly, e.g. once a day and when each grid finishes, so nothing is lost:
```
git add qrc_grid_QQQ_*.csv qrc_grid_GLD_*.csv qrc_champion_QQQ_* qrc_champion_GLD_* qrc_predictions_QQQ.csv qrc_predictions_GLD.csv dm_results_QQQ.csv dm_results_GLD.csv
git commit -m "QQQ/GLD results: <what finished>"
git push -u origin qmi-qqq-gld
```
(Some of these files exist only once the champion and DM steps have run. Add only the ones that exist.)
The final deliverables per ticker are: 4 grid CSVs, `qrc_champion_<T>_seeds.csv`, `qrc_champion_<T>_summary.csv`,
`qrc_predictions_<T>.csv` and `dm_results_<T>.csv`.
