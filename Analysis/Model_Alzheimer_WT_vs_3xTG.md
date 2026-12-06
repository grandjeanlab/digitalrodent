# Wild-type and 3xTG-AD both unseen: deviation scores (log DR, warped BLR)


The 3xTG study has two groups: wild-type (WT) controls and 3xTG-AD mice.
Normally the WT controls (`Dataset_name == "3xTG"`) are part of the
training set. Here the normative model is **refit without them**, so
that **both** groups are unseen, exactly like a new lab sending its
data:

- **WT controls** test generalization: healthy mice from a lab the model
  has never seen should get z ~ N(0, 1) (mean ~ 0, SD ~ 1, ~5 % beyond
  ±1.96).
- **3xTG-AD vs WT** tests the clinical question: do the deviation scores
  separate the two groups better than the raw DR values?

The model settings are the same as `Model_Training_log.qmd` (B version):
log(DR), warped BLR (SinhArcsinh), heteroskedastic, B-splines on age, FD
and log tSNR, no batch effects.

- With **PCNToolkit ≥ 1.3** the log is done by the toolkit
  (`y_transform="log"`).
- With 1.1.2 it is done by hand; the z-scores are identical.

Results go to `results/normative_model_WT_heldout_log/`. The older
`Model_Alzheimer_Comparison.qmd` (no warp, no log) and its folder are
left untouched.

``` python
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, norm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, roc_curve

from pcntoolkit import BLR, BsplineBasisFunction, NormativeModel, NormData
import pcntoolkit.util.output

from component_labels import COMPONENTS, ACRONYM, NAME, SELECTED_COMPONENTS

warnings.filterwarnings("ignore", category=FutureWarning)
# mixed models with ~2 scans per animal often hit the variance boundary
warnings.filterwarnings("ignore", category=ConvergenceWarning)
pcntoolkit.util.output.Output.set_show_messages(False)
plt.style.use("default")   # pcntoolkit turns on seaborn's dark grid at import

# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------
# Sex as a batch effect (fixed_effect + fixed_effect_var), as suggested by
# Konstantinos. False = B version (no batch effects at all).
# Only changes anything with PCNToolkit >= 1.3. Keep False until Jo agrees.
SEX_AS_BATCH_EFFECT = True

PCN_VERSION = version("pcntoolkit")
USE_Y_TRANSFORM = tuple(int(v) for v in PCN_VERSION.split(".")[:2]) >= (1, 3)
print(f"PCNToolkit {PCN_VERSION}; log done by",
      "y_transform='log'" if USE_Y_TRANSFORM else "hand (np.log)")
NEW_PCN = USE_Y_TRANSFORM
def spline_basis(columns):
    """B-splines (degree 3, 5 uniform knots) on the given covariate columns.

    PCNToolkit >= 1.3 needs one BsplineBasisFunction per column, combined with
    CompositeBasisFunction: a single BsplineBasisFunction with a list of
    columns silently makes no splines there (the covariates stay linear).
    PCNToolkit 1.1.2 accepts the list directly.
    """
    if NEW_PCN:
        from pcntoolkit.math_functions.basis_function import CompositeBasisFunction
        return CompositeBasisFunction(parts=[
            BsplineBasisFunction(basis_column=c, degree=3, nknots=5) for c in columns])
    return BsplineBasisFunction(basis_column=columns, degree=3, nknots=5)


if SEX_AS_BATCH_EFFECT and not USE_Y_TRANSFORM:
    print("NOTE: sex batch effect is only run with PCNToolkit >= 1.3")

# networks in the figures: the main selection + dorsal hippocampus (comp11)
FIG_COMPONENTS = SELECTED_COMPONENTS[:-1] + ["comp11", SELECTED_COMPONENTS[-1]]

root = Path.cwd().parent
tag = "_sexBE" if (SEX_AS_BATCH_EFFECT and USE_Y_TRANSFORM) else ""
out_dir = root / "results" / f"normative_model_WT_heldout_log{tag}"
fig_dir = out_dir / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

MM = 1 / 25.4
WT_COLOR = "#F2C200"   # yellow, as in the centile plots
AD_COLOR = "crimson"   # red, as in the centile plots
RAW_COLOR = "#6b6a64"
Z_COLOR = "#6250d6"
INK = "#2b2b29"
MUTED = "#6b6a64"

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 6, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "svg.fonttype": "none",
})
```

    PCNToolkit 1.4.0; log done by y_transform='log'

## Refit the normative model without the wild-type controls

``` python
model_df = pd.read_csv(root / "results" / "combined_dataset" / "Model_dataframe.csv")

id_cols = ["Scan_id", "Participant_Id", "Session", "Dataset_name"]
covariates = [c for c in model_df.columns if c not in id_cols + COMPONENTS]
assert (model_df[COMPONENTS].dropna() > 0).all().all(), "log needs positive DR values"

batch_effects = []
if SEX_AS_BATCH_EFFECT and USE_Y_TRANSFORM:
    model_df["Sex"] = np.where(model_df["Sex_encoded"] == 1, "M", "F")
    covariates.remove("Sex_encoded")   # sex moves from covariate to batch effect
    batch_effects = ["Sex"]


def prepare_y(df):
    """log(DR) by hand only for PCNToolkit < 1.3 (otherwise y_transform does it)."""
    df = df.copy()
    if not USE_Y_TRANSFORM:
        df[COMPONENTS] = np.log(df[COMPONENTS])
    return df


def to_normdata(name, df):
    return NormData.from_dataframe(
        name=name, dataframe=prepare_y(df), covariates=covariates,
        batch_effects=batch_effects, response_vars=COMPONENTS, remove_Nan=False,
    )


train_df = (
    model_df[model_df["Dataset_name"] != "3xTG"]
    .dropna(subset=covariates + COMPONENTS)
)

spline_columns = [covariates.index(c) for c in ["Age(week)", "FD average", "log_tSNR"]]

blr_kwargs = dict(
    basis_function_mean=spline_basis(spline_columns),
    basis_function_var=spline_basis(spline_columns),
    heteroskedastic=True,
    warp_name="WarpSinhArcsinh",
)
if batch_effects:
    blr_kwargs.update(fixed_effect=True, fixed_effect_var=True)

model_kwargs = dict(
    inscaler="standardize", outscaler="standardize",
    savemodel=True, evaluate_model=False, saveresults=False, saveplots=False,
    save_dir=str(out_dir),
)
if USE_Y_TRANSFORM:
    model_kwargs["y_transform"] = "log"

model = NormativeModel(BLR(**blr_kwargs), **model_kwargs)
model.fit(to_normdata("train_without_WT", train_df))
print(f"Model refit on {len(train_df)} scans from "
      f"{train_df['Dataset_name'].nunique()} datasets; 3xTG WT controls held out")
```

    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4906944876794822e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:30:36 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4874445148861943e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.420834802437909e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4271179068846983e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4814292576376968e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7461523116296344e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.6556214239663278e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4308854332131166e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4176429614081774e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4780423290730106e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4902474206317432e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4906944876797213e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4906944876743463e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4762709117110236e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4163882258190937e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4341631859879293e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.48996543370688e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5464378872801936e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5629235420702857e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5348359467863506e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.674077256567956e-156.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5091070075477908e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5765227227191393e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.512514084082169e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.638483582639025e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5119316471943869e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5336765925701888e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.150540671029149e-156.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5664484529306918e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3488361513123419e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3488361513111839e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4906944876809504e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.6474721955190425e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.568235289590363e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:30:40 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.1536324737634675e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:30:40 - Posterior estimation failed: 
    A singular matrix detected: slice(s) [0] are singular.. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5860019425166046e-163.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.27232279993413e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.102909041973302e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1158526093595018e-164.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.5291900552988028e-164.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.5862055824099833e-162.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.6907308134933996e-163.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.154193059170458e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.852134784991002e-163.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.733091798067707e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.125945707550854e-164.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.63187911781939e-166.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.611785427251536e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.354471590600446e-162.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.8532763300883716e-175.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.478663058368002e-163.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.829771612282368e-164.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.284297468784798e-163.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0402485937118932e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116539676271771e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:30:45 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1253343832964631e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1114135489281052e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0998950171007226e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1101211712115202e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116552893215302e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.111654364012269e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116528562517135e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0011754587970549e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116606439087065e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1463749314621653e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0967088467355871e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0941763020175223e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1101338522268856e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116559472178046e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116547175486071e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116543720649821e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116541304003928e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1103692562528906e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0704581822112084e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0619493755750768e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1660213608238274e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1530857625719926e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1119753933508112e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116566051174579e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4398051012933265e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.664307358063067e-36.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116530266669666e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116545105840445e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116544128920329e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.111655580850485e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.098614484408114e-36.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116543844383718e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.6259152385972914e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116573171269329e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.64624910983991e-36.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116532384087945e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116417457534649e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1116583498025853e-35.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.658805220034188e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:30:49 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.747154975891424e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.42892976380185e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.640746577629938e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.802696520377434e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.825148904317595e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.51097058840935e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.054905238497643e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.155549341276614e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.535540796491599e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.723583720126215e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.625175242459035e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.0691850068169574e-97.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.953908972725744e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.06287548968812e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.818572850748752e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.914031299317286e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.032029099105875e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.953040797295121e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.935189553029146e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.582318697976136e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.660377581196457e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.82073566406719e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.692793902853033e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.79135641950053e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.821684794674354e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.9428796145614575e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.734464917446394e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.51601201521683e-97.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.343876920150242e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.825887848691643e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.580474308442892e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.833690058304035e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.665562425864124e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.886680912217709e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.305844690479497e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.821053881249382e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.634561110082618e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.170387193058228e-98.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.209391527769772e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:30:53 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7462054189099778e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.733148662794672e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.411241420193889e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.6206581133166758e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.503074645778373e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.286258539646059e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.854301250068825e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.538065349770265e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.02887829524557e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.335590470918227e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.242907961965991e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.556148938819714e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.121469110404854e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.3437270541149973e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1677662952086367e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.8488634245548386e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.818096458794007e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.638281995399998e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.76149128895248e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.1436395546787357e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.073257086948912e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.530721269655458e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.41079633901693e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.534032781706517e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.87256925595311e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.125936557141564e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.0024799473570666e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.533879649897992e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.504321200350858e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.74556017629675e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.61716239048132e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.872209791072658e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.50764512659498e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.494471478287792e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.013967912669469e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.0866682290469504e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.051117603620969e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1443808944312583e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3772993406224645e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:30:59 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.382479711365259e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.4941859286109584e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.4832815168795618e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3675307879477752e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.2793876916207717e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.277010341631766e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3660054293168204e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.7389527123419265e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.4460274071413663e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3587686721129063e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.263570107289404e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.2907682882396516e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.363030681488282e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3974802482669664e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.5005030159696858e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.4761275190697135e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3659986297301e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.262138854894866e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.2846947582574707e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.414416785491744e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.523268624724065e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.4232908102990113e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3772993406224776e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3775990223541894e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.079054116415008e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3772918287171153e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3773621086344257e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0398685504585173e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.377299340622738e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3773055480062142e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3772954833240246e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3772993406224743e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.377596459047208e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3772993406227556e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.056529898241476e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.3772377414726315e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.1510708948124543e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.627249268783824e-68.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.059181541964978e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:08 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.041611126989654e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:08 - Posterior estimation failed: 
    A singular matrix detected: slice(s) [0] are singular.. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:09 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:09 - Posterior estimation failed: 
    A singular matrix detected: slice(s) [0] are singular.. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.65773979007494e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.986785282392234e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.059181533681672e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.360548576499428e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.158725641369714e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.177145410507175e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.858177685068473e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.173996566358546e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.2915568470550895e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.947081315753501e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.292249017914889e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.906773063671763e-165.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.9205859188193675e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:14 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.01514853896834e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5502165559428283e-110.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.2670888938734211e-108.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1890310216699998e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.547054208681957e-107.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:14 - Posterior estimation failed: 
    A singular matrix detected: slice(s) [0] are singular.. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.363563368290284e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.984082598885447e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.926213690524017e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.044912861606594e-110.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.172079829264248e-108.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.376446775708603e-108.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.527851565543314e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3657959166440287e-108.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.565324044065553e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.326941045425711e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.885537725550988e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.4781261806513617e-108.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.464110914130371e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.876154263006472e-110.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.073396041257177e-111.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.2611762598446615e-108.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.557925796311749e-110.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.1595632767816244e-108.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.797660749851271e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.809491391109225e-108.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.8929413429303025e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.1241117773910603e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.34672828180174e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.264419175709936e-107.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.045809702266524e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.164195638316625e-109.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.673400467863725e-108.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.413064779075692e-108.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.5478599413630635e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:29 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.998785561544518e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.2809275714768602e-129.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.541157120743852e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.347783194243394e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.02700351216226e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.170771893973763e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1557241978142503e-129.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.752624666407631e-129.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.1425002485012165e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3878765365613735e-129.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.7783352068978645e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.7599941412721973e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.969594567335103e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3787418510670426e-129.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.916955088406525e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.97890438080313e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.139220183343117e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0414207612172786e-129.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.027289351191312e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0206682409257678e-129.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.50822486848701e-131.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.178974520122455e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.709260145269949e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.139422054243373e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.159687431489998e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1774999054255754e-129.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.0523198402471145e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.161171736175223e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.347915521805087e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.357443064967015e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.5254958040384254e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.289654853718926e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.9559345371091123e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.339732940034045e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.585399449893255e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.754860619557815e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.873143774767822e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.181918309576902e-130.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.6073639454362365e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:34 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.454592442636019e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.230372244687379e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.496534565604767e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.601139258216559e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.7396568662477e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.641984450706646e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.383662376772917e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.259093111439883e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.535329156169374e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.604419773170615e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.607363935981941e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.5151931790441e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.243908294845217e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.4162140438495086e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.607250661479979e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.031884482526355e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.927512476029961e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.690319097250498e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.6761241935737185e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.688975718289975e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.987789572812491e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.704077266486696e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.2624252914299225e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.701495669436417e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.797878106790023e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.055891600238557e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.943136313860419e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.978590132412958e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.6073639454311374e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.978590132416796e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.3022664776377094e-155.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.02233126287795e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:38 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.2828460813731057e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.1864110076791884e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.6229720862019794e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.268000596557803e-79.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.328100351339033e-77.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.627086430313966e-79.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.139105011412366e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.67123586510406e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.10887414487745e-79.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.631756558494112e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0038363151937409e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.975730061775225e-79.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.4492856982468106e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.4899870755198216e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.612063656924537e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.593227507687218e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.579684046825257e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.041852765145606e-79.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.2175209294471748e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.2809238014414397e-79.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.212111450443479e-79.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.3917471936027185e-77.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.308541690792745e-79.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.162695959017948e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.378400073177316e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.570234968340612e-79.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.625022532366075e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4990500231440644e-77.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.980575054998693e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.0137059933622417e-77.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.2828823773671739e-77.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.49340930378371e-79.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.281352221875608e-77.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.2009545404280699e-77.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.031522580384912e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.0844405604794e-79.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.233988175014399e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.6361425398703206e-78.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.909183496067424e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:43 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.8650405013380354e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:43 - Posterior estimation failed: 
    A singular matrix detected: slice(s) [0] are singular.. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.90738488618219e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.9291507984024404e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.8153926640737534e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7998648588417848e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4539521187982505e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.965716974860828e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.9290516208094847e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.932765041007819e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.96423215020939e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.560390197586866e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7275006651385007e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.727500665138475e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.1099740771237126e-237.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0435024435654248e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:47 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0361166365101995e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.86185379149842e-120.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0095765487136839e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0400110961108855e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.054415972213067e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.359971270477906e-120.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0435024422198966e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0419361216212458e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0065606033334175e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.86230977459058e-120.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0371637163101984e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0435005644184542e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0434988557471549e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0204930201187959e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.841162012396371e-120.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0237495715377067e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0434873650894212e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0825234328940585e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0940635715337398e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.074401947665204e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0543617647150483e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0563914088319941e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.727954791440063e-120.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0587763996657272e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.387512101786957e-120.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0583686874747757e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0735903870399215e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0651056485223534e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0965310476842005e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.44200056749948e-120.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.442000567499291e-120.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0435024435654284e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.1532485535693838e-119.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.22809666618575e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:51 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.221058855565187e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.07681562336476e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.090421675636795e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.208032824356443e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.2280966661655434e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.228096666056229e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.228096666075432e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.7812901984861346e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.5852457028958046e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.1054990633033415e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.065619458975086e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.198189370522389e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.226986527423572e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.228096666171971e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.228096666185755e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.2280966663792467e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.2280966671801185e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.198135939566136e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.06921353840368e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.1026755690581745e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.2262261713954494e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.34880891409601e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.3845085739706587e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.323684941667744e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.228720568417964e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.267968950239446e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.413957579944266e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.275346969344972e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.548133728814858e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.2740857031413764e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.3211743496143474e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.981548203106409e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.3921417638848243e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.9209026523593e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.920902652358733e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.228096666186275e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.567598556473751e-153.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.774250965204818e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:31:55 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.326692477749368e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7555615504640283e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 5.677399770969629e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.783627796466063e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.774208191796976e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7742861975416064e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7742513928088834e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.905224076088882e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.510132516737684e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.737720256917036e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.060228552295513e-174.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3949599729973727e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.7539538087257e-174.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.8647270728445666e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.847972198406584e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7754209509673526e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7746115283148325e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.2040069475393293e-172.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.8107756419955904e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0592870170431511e-172.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5212869488527994e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7741982753905414e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7741925694112515e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5378235659665556e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3992575233636719e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.593705556659853e-174.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.798247158899429e-174.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.281611832046612e-175.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.108656764342456e-174.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.6187063356272248e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.1676572940971677e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3875845762079089e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7741826753142732e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5908009239077905e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.8529096045935914e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 4.923062549106855e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4825286045705983e-171.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.7742246120686275e-173.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3421607085006107e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/util/output.py:342: UserWarning: Process: 2329829 - 2026-12-06 21:32:00 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3111280742719529e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.2655819920233317e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3196478210413858e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3408962812712853e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.5721645469399377e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.292754370720943e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3143970798388605e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.2648259490516421e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3173860826808062e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3406586277402522e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3421607081543953e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3421607083017821e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3421607084974904e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3421607084986569e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3195715485232296e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.2644710866209714e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3111586972128361e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3421203452324772e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3923497993546119e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4071928127333567e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 9.527493953018808e-245.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3561280492874813e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3587385928626e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4194369621396944e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3618061860656161e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4752240000118334e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.361281783569845e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.3808600483849652e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.238774781115652e-245.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4103664991731174e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.21443722942806e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/pcntoolkit/regression_model/blr.py:697: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4833169831270092e-244.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)

    Model refit on 1886 scans from 13 datasets; 3xTG WT controls held out

    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/xarray/computation/apply_ufunc.py:820: RuntimeWarning: overflow encountered in exp
      result_data = func(*input_data)

## Covariates of both groups

Both groups come from the same study (11.75 T, cryo coil, GE-EPI,
medetomidine + isoflurane, high dose), so the **protocol** covariates
are taken from the WT rows of `Model_dataframe.csv` for both groups.
Only age, FD, tSNR and sex are per scan.

`Alzheimer.csv` says *Ventilation = No* while the 3xTG metadata of the
WT controls says *y*. This is the same protocol, so the WT value is used
for both. Otherwise the two groups would differ in a covariate and that
difference would leak into the z-scores. Check this with the lab.

``` python
wt = model_df[model_df["Dataset_name"] == "3xTG"].copy()
wt["Group"] = "Wild-type"

alz_raw = pd.read_csv(root / "data" / "Alzheimer" / "Alzheimer.csv")
assert (alz_raw["Anesthesia"].str.lower() == "mediso").all()
assert (alz_raw["Anesthesia level"].str.lower() == "high").all()

per_scan = ["Age(week)", "FD average", "log_tSNR", "Sex_encoded"]
protocol_cols = [c for c in covariates if c not in per_scan]
protocol = wt[protocol_cols].iloc[0]
assert (wt[protocol_cols] == protocol).all().all(), "WT rows differ in protocol"

ad = pd.DataFrame(index=alz_raw.index)
ad["Age(week)"] = pd.to_numeric(alz_raw["Age(week)"])
ad["FD average"] = pd.to_numeric(alz_raw["FD average"])
ad["log_tSNR"] = np.log(pd.to_numeric(alz_raw["tSNR"]))
sex = alz_raw["Sex"].astype(str).str.strip().str.upper().str[0]
ad["Sex_encoded"] = sex.map({"F": 0.0, "M": 1.0})
for c in protocol_cols:
    ad[c] = protocol[c]

vent_alz = alz_raw["Ventilation"].astype(str).str.lower().str[0].eq("y").astype(float)
if "Ventilation_encoded" in protocol_cols and (vent_alz != protocol["Ventilation_encoded"]).any():
    print(f"WARNING: Alzheimer.csv ventilation = {sorted(alz_raw['Ventilation'].unique())}, "
          f"WT metadata = {protocol['Ventilation_encoded']:.0f}; using the WT value for both")

for c in COMPONENTS + ["Scan_id", "Participant_Id", "Session"]:
    ad[c] = alz_raw[c]
ad["Dataset_name"] = "3xTG-AD"
ad["Group"] = "3xTG-AD"
if batch_effects:
    ad["Sex"] = np.where(ad["Sex_encoded"] == 1, "M", "F")
assert ad[covariates].notna().all().all(), "missing covariates in the 3xTG-AD scans"

both = pd.concat([wt, ad], ignore_index=True)
both["Animal"] = both["Group"] + "_" + both["Participant_Id"].astype(str)
both["Age"] = np.where(both["Age(week)"] < 20, "3 mo", "6 mo")
both["AD"] = (both["Group"] == "3xTG-AD").astype(int)

print(both.groupby(["Group", "Age"]).agg(scans=("Scan_id", "size"),
                                         animals=("Animal", "nunique")))
print("\nPer-scan covariates by group (median):")
print(both.groupby("Group")[["Age(week)", "FD average", "log_tSNR"]].median().round(3))
```

    WARNING: Alzheimer.csv ventilation = ['No'], WT metadata = 1; using the WT value for both
                    scans  animals
    Group     Age                 
    3xTG-AD   3 mo     13       13
              6 mo      9        9
    Wild-type 3 mo     11       11
              6 mo     10       10

    Per-scan covariates by group (median):
               Age(week)  FD average  log_tSNR
    Group                                     
    3xTG-AD         13.0       0.014     3.790
    Wild-type       13.0       0.013     3.936

## Deviation scores

``` python
norm_both = to_normdata("WT_vs_3xTG", both[covariates + batch_effects + COMPONENTS])
model.compute_zscores(norm_both)

z = pd.DataFrame(norm_both.Z.values,
                 columns=[str(r) for r in norm_both.Z.coords["response_vars"].values])
for c in COMPONENTS:
    both[f"{c}_Z"] = z[c].to_numpy()

both.to_csv(out_dir / "WT_vs_3xTG_raw_and_z.csv", index=False)
```

## Generalization check: are the unseen WT controls N(0, 1)?

``` python
rows = []
for grp in ["Wild-type", "3xTG-AD"]:
    g = both[both.Group == grp]
    for c in COMPONENTS:
        zz = g[f"{c}_Z"]
        rows.append(dict(Group=grp, Component=c, Network=ACRONYM[c],
                         mean_z=zz.mean(), sd_z=zz.std(),
                         pct_beyond_196=100 * (zz.abs() > 1.96).mean()))
calib = pd.DataFrame(rows)
calib.round(3).to_csv(out_dir / "z_summary_by_group.csv", index=False)

summary = calib.groupby("Group")[["mean_z", "sd_z", "pct_beyond_196"]].agg(["mean", "min", "max"])
print("Over the 18 networks (ideal for WT: mean 0, SD 1, ~5 % beyond ±1.96):")
print(summary.round(2).to_string())
print("\nSelected networks:")
print(calib[calib.Component.isin(FIG_COMPONENTS)]
      .pivot(index="Network", columns="Group", values=["mean_z", "sd_z"]).round(2))
```

    Over the 18 networks (ideal for WT: mean 0, SD 1, ~5 % beyond ±1.96):
              mean_z              sd_z             pct_beyond_196            
                mean   min   max  mean   min   max           mean  min    max
    Group                                                                    
    3xTG-AD    -0.71 -1.63 -0.15  0.41  0.15  0.85           3.79  0.0  36.36
    Wild-type  -0.60 -1.58 -0.07  0.36  0.16  0.66           1.59  0.0  19.05

    Selected networks:
                  mean_z              sd_z          
    Group        3xTG-AD Wild-type 3xTG-AD Wild-type
    Network                                         
    Cg1 + RS       -1.63     -1.13    0.85      0.66
    Dorsal HP/SC   -1.63     -1.58    0.37      0.38
    M1             -0.58     -0.49    0.40      0.26
    S1uLp + S2     -0.20     -0.19    0.62      0.63
    V2 + RSD       -0.31     -0.63    0.50      0.35
    Ventral HP     -0.83     -0.73    0.15      0.24

QQ plot of the unseen WT controls (all 18 networks pooled, and the
3xTG-AD mice for comparison):

``` python
fig, ax = plt.subplots(figsize=(60 * MM, 60 * MM))
for grp, color in [("Wild-type", WT_COLOR), ("3xTG-AD", AD_COLOR)]:
    zz = np.sort(both.loc[both.Group == grp, [f"{c}_Z" for c in COMPONENTS]].to_numpy().ravel())
    theo = norm.ppf((np.arange(1, len(zz) + 1) - 0.5) / len(zz))
    ax.scatter(theo, zz, s=4, color=color, alpha=0.7, edgecolors="#39434B", linewidths=0.15, label=f"{grp} (18 networks pooled)")
lim = [-4, 4]
ax.plot(lim, lim, "--", color=MUTED, lw=0.7)
ax.set(xlim=lim, ylim=lim, xlabel="Theoretical N(0,1) quantile", ylabel="Observed z")
ax.legend(frameon=False, loc="upper left")
ax.set_title("Both groups unseen by the model")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(fig_dir / "qq_WT_and_3xTG_unseen.svg", bbox_inches="tight")
fig.savefig(fig_dir / "qq_WT_and_3xTG_unseen.png", dpi=300, bbox_inches="tight")
plt.show()
```

    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.

![](Model_Alzheimer_WT_vs_3xTG_files/figure-commonmark/cell-7-output-2.png)

## Age centiles for the 3xTG protocol, with both groups

The curves are computed for **this study’s own protocol** (11.75 T,
cryo, med + iso high, study-median FD and tSNR), not for the Awake
reference mouse. Both groups can then be compared to the same curve.

``` python
age_grid = np.linspace(8, 30, 100)
grid = pd.DataFrame({c: [protocol[c]] * len(age_grid) for c in protocol_cols})
grid["Age(week)"] = age_grid
grid["FD average"] = both["FD average"].median()
grid["log_tSNR"] = both["log_tSNR"].median()
grid["Sex_encoded"] = 1.0                     # all mice in this study are male
if batch_effects:
    grid["Sex"] = "M"
for c in COMPONENTS:
    grid[c] = 1.0                             # placeholder Y (log(1) = 0), not used
grid_nd = to_normdata("grid_3xTG_protocol", grid[covariates + batch_effects + COMPONENTS])
CENTILES = [0.05, 0.25, 0.5, 0.75, 0.95]
model.compute_centiles(grid_nd, centiles=CENTILES)
cent = grid_nd["centiles"]
if not USE_Y_TRANSFORM:                       # hand log: back to DR units
    cent = np.exp(cent)

fig, axes = plt.subplots(1, len(FIG_COMPONENTS), figsize=(36 * MM * len(FIG_COMPONENTS), 45 * MM))
for ax, comp in zip(axes, FIG_COMPONENTS):
    c = cent.sel(response_vars=comp)
    ax.fill_between(age_grid, c.sel(centile=0.05), c.sel(centile=0.95), color="#e4e3dd", lw=0)
    ax.fill_between(age_grid, c.sel(centile=0.25), c.sel(centile=0.75), color="#cfcdc5", lw=0)
    ax.plot(age_grid, c.sel(centile=0.5), color=INK, lw=1)
    for grp, color, dx in [("Wild-type", WT_COLOR, -0.6), ("3xTG-AD", AD_COLOR, 0.6)]:
        g = both[both.Group == grp]
        ax.scatter(g["Age(week)"] + dx, g[comp], s=9, color=color, edgecolors="#39434B", linewidths=0.25, alpha=0.9,
                   label=f"{grp} (n={len(g)})")
    ax.set_title(ACRONYM[comp])
    ax.set_xlabel("Age (weeks)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("DR value")
axes[-1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
fig.suptitle("Normative centiles (5/25/50/75/95) for the 3xTG protocol; "
             "both groups unseen by the model", fontsize=7, color=INK)
fig.tight_layout()
fig.savefig(fig_dir / "centiles_3xTG_protocol_WT_and_AD.svg", bbox_inches="tight")
fig.savefig(fig_dir / "centiles_3xTG_protocol_WT_and_AD.png", dpi=300, bbox_inches="tight")
plt.show()
```

    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.

![](Model_Alzheimer_WT_vs_3xTG_files/figure-commonmark/cell-8-output-2.png)

## Figure 4A: group difference, raw values vs deviation scores

``` python
def density(ax, values, color, label):
    values = values.dropna().to_numpy(dtype=float)
    if len(values) < 3 or np.std(values) == 0:
        return
    pad = 0.25 * (values.max() - values.min())
    x = np.linspace(values.min() - pad, values.max() + pad, 300)
    y = gaussian_kde(values)(x)
    ax.plot(x, y, color=color, lw=1.6, label=label)
    ax.fill_between(x, 0, y, color=color, alpha=0.12, lw=0)
    ax.axvline(np.mean(values), color=color, lw=1, ls="--")


n_wt = both.loc[both.Group == "Wild-type", "Animal"].nunique()
n_ad = both.loc[both.Group == "3xTG-AD", "Animal"].nunique()

fig, axes = plt.subplots(2, len(FIG_COMPONENTS), figsize=(36 * MM * len(FIG_COMPONENTS), 70 * MM))
for j, comp in enumerate(FIG_COMPONENTS):
    for i, (suffix, xlabel) in enumerate([("", "DR value"), ("_Z", "Deviation score (z)")]):
        ax = axes[i, j]
        density(ax, both.loc[both.Group == "Wild-type", comp + suffix], WT_COLOR, f"Wild-type ({n_wt} mice)")
        density(ax, both.loc[both.Group == "3xTG-AD", comp + suffix], AD_COLOR, f"3xTG-AD ({n_ad} mice)")
        ax.set_xlabel(xlabel)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        if i == 0:
            ax.set_title(ACRONYM[comp], color=INK)
        if j == 0:
            ax.set_ylabel(["Raw values", "Deviation scores"][i], color=INK)
axes[0, -1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
fig.suptitle("Wild-type vs 3xTG-AD, both unseen: raw values (top) and deviation scores (bottom)\n"
             "dashed line = group mean; all scans of both ages", fontsize=7, color=INK)
fig.tight_layout()
fig.savefig(fig_dir / "figure4A_WT_vs_3xTG_distributions.svg", bbox_inches="tight")
fig.savefig(fig_dir / "figure4A_WT_vs_3xTG_distributions.png", dpi=300, bbox_inches="tight")
plt.show()
```

    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.

![](Model_Alzheimer_WT_vs_3xTG_files/figure-commonmark/cell-9-output-2.png)

## Figure 4B: group testing and classification

The group tests use a mixed model (value ~ group + age, random intercept
per animal). The SVM is a linear SVM on all 18 networks,
leave-one-animal-out, with a 200-permutation test at the animal level.

``` python
def group_test(col):
    d = both[[col, "AD", "Age", "Animal"]].rename(columns={col: "y"}).dropna()
    d["y"] = (d["y"] - d["y"].mean()) / d["y"].std()
    fit = smf.mixedlm("y ~ AD + C(Age)", d, groups=d["Animal"]).fit(reml=True)
    return fit.params["AD"], fit.pvalues["AD"]


def cohen_d(col):
    a, b = both.loc[both.AD == 1, col], both.loc[both.AD == 0, col]
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / pooled


rows = []
for comp in COMPONENTS:
    beta_raw, p_raw = group_test(comp)
    beta_z, p_z = group_test(comp + "_Z")
    rows.append(dict(Component=comp, Network=ACRONYM[comp],
                     beta_raw=beta_raw, p_raw=p_raw, d_raw=cohen_d(comp),
                     beta_z=beta_z, p_z=p_z, d_z=cohen_d(comp + "_Z")))
group_diff = pd.DataFrame(rows)
group_diff["pFDR_raw"] = multipletests(group_diff["p_raw"], method="fdr_bh")[1]
group_diff["pFDR_z"] = multipletests(group_diff["p_z"], method="fdr_bh")[1]
group_diff.round(4).to_csv(out_dir / "group_differences_raw_vs_z.csv", index=False)
print(group_diff.round(3).to_string(index=False))


def svm_scores(columns, labels):
    X = both[columns].to_numpy()
    groups = both["Animal"].to_numpy()
    scores = np.zeros(len(labels))
    for tr, te in LeaveOneGroupOut().split(X, labels, groups):
        if len(np.unique(labels[tr])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))
        clf.fit(X[tr], labels[tr])
        scores[te] = clf.decision_function(X[te])
    return scores


rng = np.random.default_rng(0)
animals = both.drop_duplicates("Animal")[["Animal", "AD"]]
svm = {}
for name, columns in [("Raw", COMPONENTS), ("Deviation (z)", [c + "_Z" for c in COMPONENTS])]:
    y = both["AD"].to_numpy()
    scores = svm_scores(columns, y)
    auc = roc_auc_score(y, scores)
    null = []
    for _ in range(200):
        permuted = dict(zip(animals["Animal"], rng.permutation(animals["AD"].to_numpy())))
        y_perm = both["Animal"].map(permuted).to_numpy()
        null.append(roc_auc_score(y_perm, svm_scores(columns, y_perm)))
    p = (1 + np.sum(np.array(null) >= auc)) / (1 + len(null))
    svm[name] = dict(scores=scores, auc=auc, p=p)
    print(f"SVM {name}: AUC = {auc:.2f}, permutation p = {p:.3f}")
pd.DataFrame({k: dict(AUC=v["auc"], p_perm=v["p"]) for k, v in svm.items()}).T \
    .round(3).to_csv(out_dir / "svm_raw_vs_z.csv")

fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 62 * MM),
                         gridspec_kw=dict(width_ratios=[0.7, 1, 1.3]))
ax = axes[0]
n_sig = [(group_diff["pFDR_raw"] < 0.05).sum(), (group_diff["pFDR_z"] < 0.05).sum()]
ax.bar([0, 1], n_sig, color=[RAW_COLOR, Z_COLOR], width=0.55)
for x, v in zip([0, 1], n_sig):
    ax.text(x, v + 0.2, str(v), ha="center", va="bottom", color=INK)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Raw", "Deviation (z)"])
ax.set_ylim(0, max(n_sig + [1]) + 2)
ax.set_ylabel("Networks with group difference\n(FDR p < 0.05, of 18)")
ax.set_title("Group difference testing")

ax = axes[1]
for name, color in [("Raw", RAW_COLOR), ("Deviation (z)", Z_COLOR)]:
    fpr, tpr, _ = roc_curve(both["AD"], svm[name]["scores"])
    ax.plot(fpr, tpr, color=color, lw=1.6,
            label=f"{name}: AUC {svm[name]['auc']:.2f} (p {svm[name]['p']:.3f})")
ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=0.7)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.legend(frameon=False, loc="lower right")
ax.set_title("SVM classification, 18 networks\n(leave-one-animal-out)")

ax = axes[2]
order = group_diff.sort_values("d_z").reset_index(drop=True)
ypos = np.arange(len(order))
ax.hlines(ypos, order["d_raw"], order["d_z"], color="#d6d5cf", lw=1.2)
ax.scatter(order["d_raw"], ypos, color=RAW_COLOR, s=12, zorder=2, label="Raw")
ax.scatter(order["d_z"], ypos, color=Z_COLOR, s=12, zorder=3, label="Deviation (z)")
ax.axvline(0, color=MUTED, lw=0.7)
ax.set_yticks(ypos)
ax.set_yticklabels(order["Network"])
ax.set_xlabel("Cohen's d (3xTG-AD − wild-type)")
ax.legend(frameon=False, loc="lower right")
ax.set_title("Effect size per network")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(fig_dir / "figure4B_raw_vs_z_comparison.svg", bbox_inches="tight")
fig.savefig(fig_dir / "figure4B_raw_vs_z_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
```

    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/statsmodels/base/model.py:589: SingularMatrixWarning: Random effects covariance is singular
      return -self.score(params, *args) / nobs
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/statsmodels/base/model.py:589: SingularMatrixWarning: Random effects covariance is singular
      return -self.score(params, *args) / nobs
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/statsmodels/base/model.py:589: SingularMatrixWarning: Random effects covariance is singular
      return -self.score(params, *args) / nobs
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/statsmodels/base/model.py:589: SingularMatrixWarning: Random effects covariance is singular
      return -self.score(params, *args) / nobs
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/statsmodels/base/model.py:589: SingularMatrixWarning: Random effects covariance is singular
      return -self.score(params, *args) / nobs
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/statsmodels/base/model.py:589: SingularMatrixWarning: Random effects covariance is singular
      return -self.score(params, *args) / nobs
    /home/traaffneu/giuvas/.conda/envs/pcn14/lib/python3.12/site-packages/statsmodels/base/model.py:589: SingularMatrixWarning: Random effects covariance is singular
      return -self.score(params, *args) / nobs

    Component           Network  beta_raw  p_raw  d_raw  beta_z   p_z    d_z  pFDR_raw  pFDR_z
        comp1               Pir    -0.659  0.081 -0.945  -1.245 0.000 -1.815     0.146   0.000
        comp2                M1     0.284  0.383  0.274  -0.206 0.536 -0.262     0.492   0.731
        comp3        S1uLp + S2     0.346  0.290  0.333   0.043 0.891 -0.026     0.402   0.893
        comp4        S1 HL + FL     0.631  0.073  0.551   0.204 0.569  0.069     0.145   0.731
        comp5     S1 FL + S1 BF     0.856  0.002  0.895   0.234 0.424  0.178     0.011   0.635
        comp6             S1 BF     1.197  0.000  1.275   0.839 0.015  0.734     0.001   0.074
        comp7          V2 + RSD     1.256  0.000  1.439   0.867 0.016  0.746     0.000   0.074
        comp8 AUd + AUv/TeA-ECT     0.027  0.939 -0.048  -0.453 0.165 -0.538     0.939   0.331
        comp9               Cg2     0.283  0.501  0.053  -0.344 0.394 -0.576     0.601   0.635
       comp10          Cg1 + RS     0.041  0.916 -0.104  -0.453 0.227 -0.648     0.939   0.408
       comp11      Dorsal HP/SC     0.830  0.003  0.879  -0.058 0.821 -0.135     0.012   0.893
       comp12        Ventral HP     0.634  0.023  0.638  -0.437 0.097 -0.517     0.070   0.250
       comp13               CPu     0.722  0.060  0.565  -0.046 0.893 -0.139     0.134   0.893
       comp14          CPu + En    -0.587  0.057 -0.589  -1.086 0.000 -1.268     0.134   0.001
       comp15       Septum + VP     0.092  0.812 -0.040  -0.672 0.048 -0.809     0.913   0.172
       comp16          Amygdala     0.430  0.222  0.382  -0.346 0.151 -0.281     0.333   0.331
       comp17          Thalamus     1.283  0.000  1.610   0.142 0.639  0.222     0.000   0.766
       comp18           MO + GI     0.413  0.213  0.413  -0.558 0.068 -0.593     0.333   0.205
    SVM Raw: AUC = 0.99, permutation p = 0.005

    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.

    SVM Deviation (z): AUC = 0.93, permutation p = 0.005

    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.
    findfont: Font family 'Liberation Sans' not found.

![](Model_Alzheimer_WT_vs_3xTG_files/figure-commonmark/cell-10-output-6.png)
