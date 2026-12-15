# Heart Disease Mortality Prediction

This project explores machine-learning models for predicting mortality among heart failure patients using clinical records. It is a self-guided learning project, with a planned follow-up that compares this baseline against models trained with synthetic data added by a data-augmentation platform.

**This is an educational project, not a medical tool.**

## Dataset

The dataset contains records for 299 heart failure patients: 11 predictors (age, clinical measurements, and comorbidities), a follow-up time column, and the target. The target, `DEATH_EVENT`, indicates whether a patient died during the follow-up period (96 of 299 patients, about 32%).

The follow-up `time` column is excluded from modeling. The original machine-learning study of this dataset (Chicco & Jurman, 2020) also excluded it from its main experiments, and then showed in a separate analysis that it is highly informative. Here it is excluded because it would not be known at the time a prediction is made.

The notebook also notes possible imputation in the source data: 25 `platelets` values equal the column mean, and some `age` values are fractional. The original imputation methods are unknown, so other imputed values may exist undetected.

- [UCI Machine Learning Repository dataset](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records)
- [Chicco & Jurman (2020), machine-learning study of this dataset](https://link.springer.com/article/10.1186/s12911-020-1023-5)

## Project workflow

The notebook, `heart-disease-pipeline.ipynb`, covers:

1. Data inspection and basic quality checks.
2. Exploratory analysis of the target, predictors, and relationships between features.
3. A stratified 80/20 train-test split (`random_state=42`) so that death events make up the same share of both sets.
4. Model training and hyperparameter search (grid search with stratified 5-fold cross-validation, optimizing F1, on the training data only) for:
   - Random Forest
   - Ridge Classifier
   - Support Vector Classifier (SVC)
   - XGBoost

   Class weighting (`class_weight="balanced"`, or `scale_pos_weight` for XGBoost) was included in the search to counter the class imbalance, and it substantially improved recall.
5. Model comparison using 5-fold cross-validation on the training data (mean and standard deviation of accuracy, precision, recall, F1, and ROC-AUC), followed by a single evaluation on the held-out test set with confusion matrices and ROC curves.
6. Permutation importance for the tuned Random Forest model.
7. A small PyTorch neural network using standardized inputs, early stopping on a validation split, and a 0.35 classification threshold.

## Model Performance

**Cross-validation results (stratified 5-fold, mean ± std, training data):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|----|
| SVC | 0.778 ± 0.025 | 0.634 ± 0.035 | 0.753 ± 0.105 | 0.684 ± 0.040 | 0.819 ± 0.050 |
| RF | 0.765 ± 0.068 | 0.651 ± 0.130 | 0.648 ± 0.104 | 0.641 ± 0.094 | 0.791 ± 0.051 |
| Ridge | 0.753 ± 0.051 | 0.600 ± 0.070 | 0.742 ± 0.106 | 0.659 ± 0.063 | 0.791 ± 0.062 |
| XGB | 0.749 ± 0.049 | 0.610 ± 0.093 | 0.688 ± 0.116 | 0.637 ± 0.064 | 0.753 ± 0.041 |

**Held-out test set results (60 records, 19 death events):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|----|
| XGB | 0.733 | 0.565 | 0.684 | 0.619 | 0.793 |
| RF | 0.700 | 0.520 | 0.684 | 0.591 | 0.792 |
| Ridge | 0.700 | 0.526 | 0.526 | 0.526 | 0.757 |
| SVC | 0.667 | 0.476 | 0.526 | 0.500 | 0.693 |
| PyTorch neural network | 0.733 | 0.571 | 0.632 | 0.600 | 0.730 |

The neural-network metrics are calculated from its confusion matrix (`[[32, 9], [7, 12]]`; rows are actual class 0/1 and columns predicted class 0/1). The confusion matrix and AUC score are calculated on the same original 60-record test set used for the classical models.

## Interpretation

### Model performance

None of the models demonstrates particularly strong performance in predicting death events. The four classical machine learning models achieved ROC-AUC scores of approximately 0.69–0.82 across cross-validation and held-out testing. Precision remained relatively modest (approximately 0.48–0.65), even after applying class weighting to improve the identification of death events.

These results are broadly comparable to the original study, in which a Random Forest trained on all clinical features (excluding follow-up time) achieved an average accuracy of approximately 0.74 and ROC-AUC of 0.80 across 100 random splits.

The models performed differently across the two evaluation methods. SVC achieved the highest cross-validation score but the lowest test ROC-AUC. However, the differences between models were relatively small, making it difficult to establish a clear best-performing model. Given the limited dataset size, these differences may partly reflect variation in the particular samples used for evaluation. The cross-validation results may also be somewhat optimistic because hyperparameter selection was performed using the same folds.

### Neural network comparison

The neural network achieved an accuracy of 0.733, precision of 0.571, recall of 0.632, F1-score of 0.600 and ROC-AUC of 0.73 on the 60-record evaluation set. Its performance is broadly comparable to the classical models, although its ROC-AUC was lower than most of the classical models' test scores.

The classification threshold was adjusted using validation data to improve the balance between identifying death events and avoiding false positives. A threshold of 0.35 provided the best balance among the thresholds investigated, achieving 0.80 validation accuracy and 0.78 recall for death events.

There is an important limitation when comparing the neural network with the classical models: although all models were evaluated on the same 60 records, half of these records were also used as the neural network's validation set for early stopping and threshold selection. Consequently, the neural network's evaluation is not entirely independent, and its performance may be somewhat optimistic. It was also not included in the classical models' cross-validation comparison.

### Feature importance

Permutation importance for the tuned Random Forest identified serum creatinine, age, ejection fraction and serum sodium as the most influential features. Binary features generally contributed much less to predictive performance.

This is consistent with the original study, which also identified serum creatinine, ejection fraction and age among its three most important features. However, the relative importance of the leading features varied between training and test evaluations, so their exact ranking should be interpreted cautiously.

### Limitations and overall conclusions

Overall, the results suggest that the available clinical features contain some predictive information, but that reliably identifying death events remains challenging. The relatively small dataset, limited predictive signal in several features and exclusion of follow-up time are important limitations.

The results should therefore be considered exploratory rather than evidence of a model ready for clinical application.

## Planned next step

Compare these baseline results against models trained with synthetic data added, evaluating only on real held-out records, and generating synthetic data from the training records only so no test information leaks in.