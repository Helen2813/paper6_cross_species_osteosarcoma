# Paper 6 | Paired transfer and reliability experiments

Additive source snapshot, 17 December 2026. Exploratory synthetic work and candidate analysis code. This snapshot leaves earlier frozen decisions unchanged. No clinical training is authorized by this release. Local inputs, patient records, prediction or coefficient banks, licensed data, fitted models and execution logs are excluded.

| Directory | Purpose |
|---|---|
| engine09 | Clinical engine candidate with R07 cache, R08 survival probability and R09 resumable evaluation source and tests |
| paired08, paired09, paired10 | Separate synthetic split, stability and vote implementations with version-specific engine dependencies |
| prefit_audit | P3b bounds reader and synthetic agreement diagnostics. The readers require separately retained verified run artifacts |
| prefit11 | Local inventory and split verification, synthetic fixtures and aggregate evidence pins |
| paired12_15 | Draft R12 reducer and aggregate design roster, R13 transfer, R14 prediction capture and evaluation, R15 sensitivity and retraining. Identical shared files appear once |
| sizes16 | Fixed-score sample size simulation and reporting |
| mechanisms17 | Small synthetic mechanism experiment. See its README for execution |

Use a trusted Python environment with NumPy and SciPy. External Uno checks require the separate pinned scikit-survival 0.23.1 environment. Run tests from individual directories to keep local imports isolated. Earlier audit readers and replay scripts require source archives, private inputs or synthetic banks as applicable. A missing bank is not a negative result.

Run the following from the snapshot directory for the self-contained synthetic checks.

```bash
for part in prefit11 prefit_audit paired12_15 mechanisms17
do
  (cd "$part" && python -B -m unittest) || exit 1
done
```

For the fixed-score grid, run in a disposable copy of sizes16 on Linux. Matplotlib is used only for plotting.

```bash
g++ -std=c++17 -O3 -fopenmp-simd -march=native -ffp-contract=off -shared -fPIC kernel.cpp -o kernel.so
python checks.py
python run.py bank 4
python extend.py extra 4
python report.py . R16.csv
```

The extension was selected after inspecting the initial grid. Sample-size calculations hold scores fixed. Mechanism experiments use a smaller feature set and an analytic population comparator. Neither analysis estimates clinical efficacy.
