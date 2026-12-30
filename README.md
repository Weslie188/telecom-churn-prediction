# Telecom Churn Prediction

Predicts which telecom customers are about to leave, and compares five tree-based models with stacked versions of them. The data is the public IBM Telco customer churn dataset (7,043 customers, 26.5% churned).

**Published paper:** F. J. Kaunang, B. Hendrylie, H. C. Wijaya, N. A. Valencia, E. Stephanie, W. Austin, Ranny, and B. Hakim, "Telecom churn prediction using tree-based algorithms: a comparative analysis," *International Journal of Advances in Applied Sciences*, vol. 15, no. 4, pp. 1621-1630, 2026. [doi.org/10.11591/ijaas.v15.i4.pp1621-1630](https://doi.org/10.11591/ijaas.v15.i4.pp1621-1630)

This repository holds a notebook from that team project at Universitas Bunda Mulia.

## Architecture

```mermaid
flowchart LR
  A[Customer table] --> B[Clean and label-encode]
  B --> C[Exploration]
  C --> D[Group charges, scale numbers]
  D --> E[Drop weak features: chi-square, ANOVA]
  E --> F[SMOTE]
  F --> G[XGBoost, LightGBM, CatBoost, AdaBoost, Random Forest]
  G --> H[Stacking, LightGBM as final model]
  H --> I[Accuracy, recall, F1, ROC-AUC]
```

## Results

As reported in the paper:

| Model | Accuracy | AUC | Recall | F1 |
|---|---|---|---|---|
| **XGBoost** | 85% | **85.46%** | 87% | 86% |
| CatBoost | 85% | 85.41% | 85% | 85% |
| Stack of AdaBoost, XGBoost, and LightGBM | 85% | 85.26% | 84% | 85% |
| LightGBM | 85% | 85.22% | 86% | 85% |
| Stack of XGBoost and LightGBM | 85% | 85.02% | 84% | 85% |
| AdaBoost | 84% | 84.02% | 85% | 84% |
| Random Forest | 79% | 79.30% | 85% | 80% |

Tenure, monthly charges, and contract type are the strongest predictors of churn.

**If you reuse this notebook:** it applies SMOTE before the train/test split, so its test set contains synthetic customers. The ROC-AUC from predicted probabilities then looks as high as 0.93. In a re-run with SMOTE on the training data only, it is 0.86 for XGBoost, LightGBM, and the stack of both.

## Run

```bash
pip install -r requirements.txt
jupyter lab churn_prediction.ipynb
```

Download the IBM Telco customer churn dataset from Kaggle and save it next to the notebook as `Churn.csv`. The full run is slow because every model is cross-validated 30 times. On macOS, XGBoost and LightGBM also need `brew install libomp`.

The notebook text is in Indonesian, and its outputs are cleared. The paper also uses extra engineered features that are not in this version of the notebook, so the scores will differ slightly.
