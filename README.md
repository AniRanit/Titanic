# Titanic Survival Prediction (Upgraded ML Project)

Binary classification on the Titanic dataset (`seaborn.load_dataset("titanic")`).

## Improvements over a basic notebook
- Feature engineering: family_size, fare_per_person, age_group, deck_known, is_alone
- Leak-free preprocessing with Pipeline + ColumnTransformer
- Stratified split, fixed random_state
- 6 models compared with 5-fold cross-validation
- GridSearchCV tuning of Random Forest
- ROC-AUC, confusion matrix, feature importance
- Saved model (joblib) and `predict_passenger()` function

## Run
```
pip install numpy pandas seaborn matplotlib scikit-learn joblib
jupyter notebook Titanic_Survival_Upgraded.ipynb
```
(Needs internet once to load the dataset, or place a `titanic.csv` next to the notebook.)
