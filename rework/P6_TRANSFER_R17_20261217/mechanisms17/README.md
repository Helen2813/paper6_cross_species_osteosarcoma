# R17 | Mechanisms of paired-platform transfer

Exploratory synthetic experiment. No clinical files or clinical execution. The design uses 100 independent random seeds shared across five conditions. For each condition we use the first preassigned outer fold of a simulated 58-person cohort with 32 events. The 36 selected training donors include 20 events. The R13 procedure tunes ridge separately within the permitted training data using three inner folds. All transformations and reliability weights are refitted within each fold. The two directions are dependent and averaged within a world for Monte Carlo standard errors.

The pilot uses 128 simulated features, of which the first 12 measure a common Gaussian prognostic factor with loading 0.45 on each platform. Correlations of paired residual errors on signal and nuisance features are (0.70, 0.05), (0, 0.2025), and (0, 0.82) in the informative, neutral and distractor conditions. Neutral equalizes the marginal cross-platform Pearson correlation of individual features. Reversal flips the second platform loading and uses residual correlations (0, 0.05). The null condition removes outcome association. The time and censoring model follows R15. Residual correlation can reflect shared measurement noise. This is a stress test with stylized assumptions.

The warning uses only training data. It flags a negative Pearson correlation between the same source model's scores on the two training assays, using their respective training scales. It is an apparent diagnostic on donors used for fitting. No thresholds were tuned. The weighted and equal procedures are locked before assessment. Oracle discrimination uses the analytic truncated concordance at the common nominal population horizon from R15, for fresh independent donors before event-count conditioning. No clinical test outcomes or held-out Uno C estimates enter the calculation.

Weight delta compares weighted and equal raw transfer. Transfer delta compares weighted transfer with a weighted target-trained model using the same paired representation. A loss is a decrease of at least 0.02. Both quantities are population discrimination differences. The warning concerns transfer loss only. This experiment does not validate the warning in clinical deployment or replace R12.

Run from this directory in a trusted environment with Python, NumPy and SciPy. Keep outputs outside the repository.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v test17
out=$(mktemp -d)
python experiment.py "$out/bank" 100 4 > "$out/bank.sha256" &&
python assess.py "$out/bank" "$(cat "$out/bank.sha256")" "$out/report"
```

An interrupted capture can resume in the same directory with the same code and environment before LOCK.json is created. Retain the digest independently. Scores are computed only after validation of the locked model files. Never commit the model bank.
