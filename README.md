# SCE672 Phase4 - eight physical trials

Start with `SCE672_Phase4_Report_Draft.pdf`. The editable report is
`REPORT_DRAFT.md`. This package contains eight uploaded real recordings,
experimenter-reported endpoints, source code, numerical outputs and figures.
It excludes the pilot and synthetic data from final-trial calculations.

## Outcome

All eight, documented gap-tolerant analysis: mean endpoint error3.39cm odometry,
4.70cm EKF. Original strict timing subset (five runs):4.04cm odometry,4.71cm EKF.
The EKF did not improve mean endpoint accuracy. Keep this outcome; do not tune
Q/R or select runs by whether the EKF wins.

## Timing policy - read before using results

The original code used a0.25-second maximum odometry-gap cutoff. Trials03,04,06
exceed it (approximately0.294,0.295,0.378s), so earlier interim summaries omitted
them. Review found each gap starts after the final bearing observation in that
run. Accumulated odometry before and after the gap retains the net displacement.

The all-eight replay permits up to0.50s, uses the measured odometry increments
and actual elapsed time, and propagates covariance accordingly. No camera data
is inserted during gaps. This acceptance change was made AFTER data collection,
not preregistered. It is an explicit modelling/processing assumption, not a
proof that no motion information was lost. Q/R and geometry are unchanged.

The five runs admitted by the ORIGINAL0.25s rule are01,02,05,07,08. Their numerical
results are identical in both policies. The strict-subset sensitivity analysis
is supplied alongside the all-eight table. The assignment itself does not
specify a0.25s cutoff. Do not describe all eight as having passed the original
rule, or silently remove the timing flags.

## Measurements and assumptions

Origin: starting chassis centre. x forward, y left, yaw counterclockwise.
Tag centre(1.00,0.40)m. Lens offset(0.08,0)m. Fixed level forward camera assumed;
its yaw was not independently quantified. AprilTag36h11 ID3, black side0.140m.
Actual final x for trials01-08:1.23,1.25,1.22,1.22,1.24,1.17,1.21,1.24m.
Actual final y:0 for01-07; +0.010m LEFT for08, confirmed by experimenter.
Endpoint measurements were provided in centimetres; accuracy was not quantified.

Q/R, P0, coordinate signs and timing offset remain fixed supplied assumptions;
no final-endpoint tuning or arbitrary camera bias subtraction was performed.
Read the report for unresolved bearing accuracy, SDK frame/fusion correlations,
latency, calibration and physical-ground-truth limitations. The raw sensor
calibration archive and original camera.npz were not uploaded; add them from
your laptop for a complete recording/reproduction archive.

## Contents

- `raw/`: unchanged trial CSVs; verify against `raw_sha256.json`.
- `ground_truth.csv`: all eight measured endpoints.
- `recording_audit.csv`: sample counts, timing flags and recording destination.
- `config_gap_tolerant.json` and `config_strict.json`: exact policies.
- `summary_all_eight/`: required table, means, coordinate uncertainty checks.
- `summary_strict_subset/`: original timing-policy sensitivity.
- `results/`: per-trial trajectories, gains and complete final covariance.
- `optional_comparison/`: trial01 with/without covariance propagation; K_y plot.
- `figures/`: report figures, including independently measured endpoint markers.
- `camera_calibration_reported.json`: transcription of supplied calibration output.
- `code/`: numerical filter, processing, recorder with AprilTag dictionary,
  calibration and noise-check code, tests and reproduction entry point.

## Reproduce without a robot

Use an environment containing numpy and matplotlib, such as the existing
`sce672_robot` environment. From the extracted package root:

```bash
source "$HOME/.venvs/sce672_robot/bin/activate"
python -m unittest discover -s code -v
python code/reproduce_results.py --out reproduced
```

The output directory must be new to protect previous results. Numerical results
can differ at floating-point precision between library versions. The report
uses the equations and source code included here. For comparison, `process.py
compare` omits covariance prediction entirely while retaining mean prediction
and measurement correction.

## Recording environment and missing local files

Setup observed/reported during the conversation: Windows with Ubuntu26.04 WSL2,
mirrored networking; Python3.8 environment; OpenCV4.10.0; SDK installation target
robomaster0.1.1.68. Analysis dependencies include numpy and matplotlib. Exact
local versions must be captured on the experiment laptop (`python -m pip freeze`).

From the ORIGINAL project folder on your laptop, save:

```bash
python --version > environment_used.txt
python -m pip freeze >> environment_used.txt
```

Add original `camera.npz`, `camera.report.json`, calibration views, actual local
recorder/configuration sources and metadata, and chosen demonstration videos.
The included recorder matches the supplied implementation plus the instructed
AprilTag dictionary change; check it against your actual local file before
publishing the repository. No script is executed against the robot by this
package's reproduction command.

AVI recording uses nominal20fps. Actual incoming frame rate can differ; use CSV
frame receive timestamps when interpreting timing. An external video should
show the physical tag/path, start conditions and robot motion. A camera-only
view does not show the complete external setup.

## Finish submission

1. Review report assumptions and add student ID, repository and video links.
2. Add setup photograph/sketch and the missing local calibration/environment files.
3. Put code, raw data, measurements, configs, results and report in your GitHub repo.
4. Submit the report, repository link and demonstration video as requested.

No repository has been created/uploaded or video published by this package.
