# Negative Correlation Hidden Layer ELM (NCHL-ELM)

A Python implementation of the method proposed in:

Perales-González, C., Fernández-Navarro, F., Pérez-Rodríguez, J., & Carbonero-Ruz, M. (2021). Negative Correlation Hidden Layer for the Extreme Learning Machine. *Applied Soft Computing*, 109, 107482. [doi:10.1016/j.asoc.2021.107482](https://doi.org/10.1016/j.asoc.2021.107482).

The repository implements NCHL-ELM for regression and multiclass classification (Section 2). ELM, PCA-ELM, S-ELM and PL-ELM are comparison methods in Section 3, not new methods proposed in the paper, and are not implemented here. This is a new, equation-based implementation rather than a copy of the authors' benchmark library mentioned in the article.

## Quick start

Python 3.12 is recommended. The example dataset is included; no download is required.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell, instead of the previous line:
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python test_nchl_elm.py
python run_experiment.py
python verify_results.py --reselect
python audit/independent_core_audit.py
python audit/independent_results_audit.py
```

The default experiment uses the full hyperparameter grid from Section 3.3. A quicker example can be run with `python run_experiment.py --grid compact --output results_compact` and verified with `python verify_results.py --output results_compact --reselect`.

## Dataset

The only dataset is [UCI Wine](https://doi.org/10.24432/C5PC7J), included as `data/wine.csv`. It contains 178 observations, 13 chemical attributes and three cultivars (59, 71 and 48 observations). Wine appears in Table 1 of the paper (dataset 29).

- **Classification:** predict the cultivar using the 13 original chemical attributes.
- **Regression:** predict the alcohol measurement using the other 12 attributes. This is a supplementary example using the same rows, not a regression benchmark from Table 2. Alcohol is excluded from the regression predictors. Cultivar and row ID are excluded from both sets of predictors.

The data are distributed with scikit-learn and can be regenerated with `python generate_data.py`. The data license is CC BY 4.0; see [data/README.md](data/README.md) for attribution and provenance.

## Model

### Architecture (Section 2.1 and Figures 1–2)

For an input matrix with N rows and K features, draw D random weight vectors and keep them fixed. The hidden output is sigmoid-transformed, with no separate bias in Figure 2. We use independent draws from U[0,1), following the pseudocode `rand(K)`; the precise interval is not specified in the text.

```math
\begin{aligned}
\Phi_{nd} &= \frac{1}{1+\exp(-x_n^\top w_d)},\\
B_{nd} &= \beta_d\Phi_{nd},\\
f &= \frac{1}{D}\Phi\beta.
\end{aligned}
```

The corrected hidden outputs form the columns of B. The network output is their average, rather than a separately trained output layer.

### Objective (Equation 2)

```math
\mathcal{J}(\beta)=\frac{1}{D}\|\beta\|_2^2
+C\|f-t\|_2^2
-\frac{\lambda}{D}\sum_{d=1}^{D}\|b_d-f\|_2^2.
```

The norms are squared Euclidean norms (sums of squares, without division by N). The last term encourages diversity between the corrected hidden outputs. Section 2.4 reparameterizes C and lambda as follows:

```math
\begin{aligned}
\gamma &= \frac{C-\lambda(D-1)}{D}, & \delta &= \frac{\lambda}{\gamma},\\
\lambda &= \gamma\delta, & C &= D\gamma+(D-1)\lambda.
\end{aligned}
```

### Analytic solution (Section 2.4 and Figure 2)

Let G be the hidden Gram matrix and Q its diagonal part.

```math
G=\Phi^\top\Phi,\qquad Q=\mathrm{diag}(G_{11},\ldots,G_{DD}).
```

The paper's matrix and linear system are

```math
\begin{aligned}
A &= \frac{1}{\gamma}I_D+(1+\delta)G-\delta Q,\\
A\beta &= [D+\delta(D-1)]\Phi^\top t,\\
\widehat f &= \frac{1}{D}\Phi_{\mathrm{test}}\beta.
\end{aligned}
```

Equivalently, each diagonal entry is $1/\gamma+\phi_d^\top\phi_d$ and each off-diagonal entry is $(1+\delta)\phi_d^\top\phi_k$. The code solves the system directly rather than forming an explicit matrix inverse.

### A qualification concerning the global minimum

Section 2.4 states a positive-definiteness condition for the quadratic in one parameter at a time; Section 3.3 also suggests that positive gamma and delta ensure invertibility of A. These conditions alone are not sufficient for the **joint** quadratic over all D parameters. Expanding Equation (2) gives the constant Hessian

```math
\nabla^2\mathcal{J}(\beta)=\frac{2\gamma}{D}A.
```

A positive-definite A guarantees a unique global minimum. An invertible but indefinite A only guarantees a stationary point. For example, take D = 2, gamma = delta = 1 (C = 3, lambda = 1), and eight rows of hidden activations equal to 0.5. Such activations are attainable with zero inputs after standardization. The matrix is

```math
A=\begin{pmatrix}3&4\\4&3\end{pmatrix},
\qquad \mathrm{eig}(A)=(-1,7).
```

For zero targets, the value along beta = (a, -a) is minus a squared, which tends to minus infinity. With four rows instead of eight, the matrix is singular:

```math
A=\begin{pmatrix}2&2\\2&2\end{pmatrix},
\qquad \mathrm{eig}(A)=(0,4).
```

Both examples satisfy the positive hyperparameter conditions. They are reproduced in the automated tests. The implementation therefore requires a strictly positive eigenvalue margin (a scale-dependent floating-point threshold) and successful Cholesky factorization, and checks the relative residual. Singular, indefinite and numerically uncertifiable cases are rejected, without adding jitter, changing the parameters, or replacing the inverse with a pseudoinverse. In nested validation, a candidate must pass in all five inner training folds; if it fails on the outer training set, the next internally ranked candidate is tried, without using outer test data. This is a safeguard beyond the procedure printed in the paper, not a different objective.

Section 2.4 occasionally writes S instead of D, and the Figure 2 caption and Section 2.6 refer to GNCL. The formulas and algorithm here consistently use D and NCHL-ELM.

### Classification (Section 2.6)

For J classes, one-hot encode the targets and solve the same system for each target column. The implementation shares the randomly generated hidden layer and solves for J right-hand sides at once, which is algebraically equivalent to separate regressions on that fixed layer. Prediction is the class with the highest score. The scores are not probabilities.

## Experimental protocol

The example follows Sections 3.1–3.3, with explicitly stated practical choices:

- Ten stratified outer folds, shared by both tasks; three independent random hidden-layer initializations for each fold.
- Five stratified inner folds on each outer training set. Stratification uses cultivar for both tasks; the paper does not specify the exact split seeds or this choice for regression.
- Input standardization is fitted on each training partition only. Regression targets are linearly scaled to [0,1] using that partition's minimum and range; predictions are also returned in original units. Held-out values are not clipped and may lie outside [0,1].
- Candidate hyperparameters are ranked independently per task and repetition by mean inner classification error or mean inner scaled RMSE. The full grid consists of the 75 combinations in Section 3.3:

```math
\begin{aligned}
D &\in \{10,20,30,40,50\},\\
\gamma &\in \{10^{-7},10^{-2},10^{-1},1,10^5\},\\
\delta &\in \{10^{-7},10^{-2},10^3\}.
\end{aligned}
```

- The genetic search reported by the authors was used to determine the grid; we use the final published grid and do not repeat that preliminary search.
- Outer splits use seed 2021, inner splits use 2022 + the zero-based outer fold, and each initialization uses `100000 + 1000*fold + 100*repeat + inner` (inner index 99 for the outer fit). The same seed across widths gives nested prefixes of a common random weight draw. Ties use grid order. The paper does not give the original seeds.
- The standard RMSE is used for model selection and as the primary regression metric, as indicated by its name in Section 3.2. The printed Equation (4) places the factor 1/N outside the square root; its literal value equals standard RMSE divided by the square root of N. Both quantities are recorded explicitly, but the literal expression is not used to select hyperparameters.

Results are 30 held-out fold/repetition measures for each task. These are descriptive statistics; they are not independent samples or confidence intervals. The paper's comparisons across dozens of datasets and statistical ranking tests are not claimed to be reproduced by this single-dataset example. Gram matrix construction costs O(ND²) and factorization O(D³); a total cost of O(ND² + D³) accounts for both.

## Example results

Full grid; mean and sample standard deviation over 30 outer measures per task:

| Task | Metric | Mean | Std. dev. |
|---|---|---:|---:|
| Classification | Accuracy | 0.93606 | 0.05087 |
| Regression | Standard RMSE (scaled target) | 0.18642 | 0.04711 |
| Regression | Standard RMSE (original units) | 0.68837 | 0.14612 |
| Regression | Literal Eq. (4) (scaled target, diagnostic only) | 0.04419 | 0.01110 |

Of the 2,250 candidate configurations evaluated per task across the 30 inner searches, 750 were rejected by the numerical certificate, and no selected candidate failed on outer training. The maximum relative system residual was below 7e-17 in this run. The figures will not necessarily match the article's tables: the seeds and initialization convention are our own, the regression example is new, and nonconvex candidates are excluded. Results in the last few digits and runtime may vary with BLAS and operating system.

## Use as a Python module

```python
from nchl_elm import NCHLELMClassifier, NCHLELMRegressor
from run_experiment import load_data, outer_splits

X, labels, _ = load_data()
train, test = outer_splits(labels)[0]

classifier = NCHLELMClassifier(D=40, gamma=1, delta=1e-7,
                                random_state=100099).fit(X[train], labels[train])
print(classifier.predict(X[test]))

regressor = NCHLELMRegressor(D=50, gamma=1, delta=0.01,
                              random_state=100099).fit(X[train, 1:], X[train, 0])
print(regressor.predict(X[test, 1:]))  # alcohol in original units
print(regressor.diagnostics_)
```

The parameters in this snippet are the selected configurations for outer fold 0, repetition 0. The reported results were selected by nested cross-validation. For other data or parameters the fit may raise `NonConvexSystemError`.

## Repository contents

- `nchl_elm.py`: analytic matrix, objective, solver, regressor and classifier.
- `run_experiment.py`: nested validation and generation of out-of-sample results.
- `generate_data.py`, `data/wine.csv`, `data/README.md`: the single dataset and provenance.
- `test_nchl_elm.py`: mathematical and functional unit tests.
- `verify_results.py`: reconstructs the saved fitted models, predictions and metrics; `--reselect` also rebuilds every nested selection.
- `audit/`: independent reference calculations and result checks.
- `results/folds.csv`: 60 fitted models, metrics, parameters and numerical diagnostics.
- `results/predictions.csv`: 1,068 held-out predictions, including scores and scaled values where applicable.
- `results/summary.json`, `results/run.log`, `results/verification.txt`: aggregate metrics, run log and verification results.
- `results/independent_audit.txt`: independent scientific review and audit verdict.
- `requirements.txt`: tested dependency versions.

## License

The implementation is released under the [MIT License](LICENSE). The Wine data retain their CC BY 4.0 license. The article itself is not distributed in this repository.
