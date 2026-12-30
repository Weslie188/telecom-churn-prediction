# Telecom Churn Prediction

Predicts which telecom customers are about to leave, and compares five tree-based models with stacked versions of them. The data is the public Telco Customer Churn dataset (7,043 customers, 26.5% churned).

This was a team project at Universitas Bunda Mulia (2024) by Brilliant Hendrylie, Hans Christian Wijaya, Nikita Amelia Valencia, Edelin Stephanie, and Weslie Austin. The team described it in the paper *Telecom Churn Prediction Using Tree-Based Algorithms: A Comparative Analysis*.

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

The paper reports a ROC-AUC of about 0.93 for XGBoost and LightGBM, and 0.94 for the larger stacks.

Those scores are optimistic. The notebook applies SMOTE before the train/test split, so the test set is balanced and contains synthetic customers built from training rows. Applying SMOTE to the training data only gives a more realistic picture:

| ROC-AUC on the test set | SMOTE before the split (notebook) | SMOTE on training data only |
|---|---|---|
| XGBoost | 0.930 | 0.864 |
| LightGBM | 0.931 | 0.864 |
| CatBoost | 0.938 | 0.858 |
| Stack of XGBoost and LightGBM | 0.930 | 0.862 |
| Stack of four models | 0.939 | 0.862 |

Both columns come from a later re-run on the full dataset, using one 80/20 split. On realistic data, stacking does not beat a single boosted model.

## Run

```bash
pip install -r requirements.txt
jupyter lab churn_prediction.ipynb
```

Download the Telco Customer Churn dataset from Kaggle and save it next to the notebook as `Churn.csv`. The full run is slow because every model is cross-validated 30 times. On macOS, XGBoost and LightGBM also need `brew install libomp`.

The notebook text is in Indonesian, and its outputs are cleared. The paper also uses four extra features (tenure in years, charges ratio, and two level groups) that are not in this version of the notebook.
