# Heart Disease Mortality Prediction

**Author:** Jett Guitteau  
**Last updated:** December 22, 2026  
**Project type:** Personal learning project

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
3. Preprocessing: `creatinine_phosphokinase` and `serum_creatinine` are strongly right-skewed, with a few extreme values, so both are log-transformed (`np.log1p`). The log transform has no fitted parameters, so applying it before the train-test split does not leak test information. Binary features are converted to integers before the split.
4. A stratified 80/20 train-test split (`random_state=42`) so that death events make up the same share of both sets.
5. Model training and hyperparameter search (grid search with stratified 5-fold cross-validation, optimizing F1, on the training data only) for:
   - Random Forest
   - Ridge Classifier
   - Support Vector Classifier (SVC)
   - XGBoost

   Class weighting (`class_weight="balanced"`, or `scale_pos_weight` for XGBoost) was included in the search to counter the class imbalance, and it substantially improved recall.
6. Model comparison using 5-fold cross-validation on the training data (mean and standard deviation of accuracy, precision, recall, F1, and ROC-AUC), followed by a single evaluation on the held-out test set with confusion matrices and ROC curves.
7. Permutation importance for the tuned Random Forest, computed on both the training set and the test set.
8. A small PyTorch neural network (one hidden layer of 16 units) trained on five standardized features, with AdamW weight decay, a group L1 penalty on the input layer, early stopping on a validation split, and a 0.35 classification threshold. See [Reducing overfitting in the neural network](#reducing-overfitting-in-the-neural-network).

## Model Performance

**Cross-validation results (stratified 5-fold, mean ± std, training data):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|----|
| SVC | 0.757 ± 0.025 | 0.603 ± 0.036 | 0.738 ± 0.119 | 0.659 ± 0.047 | 0.800 ± 0.042 |
| Ridge | 0.757 ± 0.024 | 0.609 ± 0.044 | 0.725 ± 0.110 | 0.655 ± 0.044 | 0.796 ± 0.045 |
| RF | 0.765 ± 0.068 | 0.651 ± 0.130 | 0.648 ± 0.104 | 0.641 ± 0.094 | 0.791 ± 0.051 |
| XGB | 0.749 ± 0.049 | 0.610 ± 0.093 | 0.688 ± 0.116 | 0.637 ± 0.064 | 0.753 ± 0.041 |

**Evaluation results (60 records, 19 death events):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|----|
| XGB | 0.733 | 0.565 | 0.684 | 0.619 | 0.793 |
| RF | 0.700 | 0.520 | 0.684 | 0.591 | 0.792 |
| Ridge | 0.683 | 0.500 | 0.526 | 0.513 | 0.738 |
| SVC | 0.667 | 0.476 | 0.526 | 0.500 | 0.688 |
| PyTorch neural network* | 0.733 | 0.560 | 0.737 | 0.636 | 0.798 |

\*The neural network's results are optimistic and not directly comparable with the other models. Half of these 60 records were also used to develop it, and its input features were chosen using the test set. See [Neural network comparison](#neural-network-comparison).

## Interpretation

### Model performance

None of the models demonstrates particularly strong performance in predicting death events. The four classical machine learning models achieved ROC-AUC scores of approximately 0.69–0.80 across cross-validation and held-out testing. Precision remained relatively modest (approximately 0.48–0.65), even after applying class weighting to improve the identification of death events.

These results are broadly comparable to the original study, in which a Random Forest trained on all clinical features (excluding follow-up time) achieved an average accuracy of approximately 0.74 and ROC-AUC of 0.80 across 100 random splits.

The models performed differently across the two evaluation methods. SVC achieved the highest cross-validated ROC-AUC, F1 and recall but the lowest test ROC-AUC, while Random Forest had the highest cross-validated accuracy and precision. However, the differences between models were within about one standard deviation, making it difficult to establish a clear best-performing model. Given the limited dataset size, these differences may partly reflect variation in the particular samples used for evaluation. The cross-validation results may also be somewhat optimistic because hyperparameter selection was performed using the same folds.

### Reducing overfitting in the neural network

The first version of the network used all 11 features and the Adam optimizer with a weight decay of 0.01. Dropout and weight decay did not stop it from overfitting: training loss kept falling while validation loss flattened after about 30 epochs, and early stopping was the only thing limiting the overfitting. Instead of relying only on stopping training at the right time, the following changes were made to reduce overfitting during training:

- **Log transform of skewed features.** Creatinine phosphokinase and serum creatinine were both left skewed in the initial model. The extreme values (the largest creatinine phosphokinase value was about 7.5 standard deviations above the mean) can allow a network to fit such outliers individually. The log transform pulls in the long tail.
- **AdamW instead of Adam.** AdamW was used to shrink every weight by the same fraction each step. The weight decay was raised from 0.01 to 0.5.
- **Group L1 penalty on the input layer** (λ = 0.01). This adds the summed norm of each input feature's weights to the training loss. It pushes all the weights of an unhelpful feature toward zero together, acting as a learned form of feature selection.
- **Fewer input features.** The network was trained on five features: serum creatinine, age, ejection fraction, serum sodium, and creatinine phosphokinase. With 11 inputs and 16 hidden units the network had about 210 parameters for 239 training records, and most of the dropped features had near-zero importance.

A smaller hidden layer was also tried but gave worse results, so 16 units were kept. A fixed random seed (`torch.manual_seed(42)`) makes runs reproducible.

| Version | Train ROC-AUC | Test ROC-AUC (60 records) | Gap |
|---------|---------------|---------------------------|-----|
| Original: 11 features, Adam, weight decay 0.01 | 0.840 | 0.751 | 0.089 |
| Log transform + AdamW (0.5) with 5 features | 0.802 | 0.798 | 0.004 |

Reducing the number of input features made the largest difference. In the final version, training and validation loss stay close for the whole run. Validation loss reached its minimum (0.517) at epoch 44, and training stopped at epoch 49 with training and validation loss at about 0.51 and 0.52. Each version was trained once, with one seed, and evaluated on small sets, so differences of a few hundredths may be noise.

### Neural network comparison

On the 60-record evaluation set, the final neural network achieved an accuracy of 0.733, precision of 0.560, recall of 0.737, F1-score of 0.636 and ROC-AUC of 0.798. It correctly identified 14 of the 19 death events, while incorrectly classifying 11 surviving patients as deaths. Its ROC-AUC was in line with XGBoost and Random Forest on this test set, and higher than Ridge and SVC.

The classification threshold of 0.35 was chosen using the validation set to improve the balance between identifying death events and avoiding false positives. On the 30 test records that were not used for validation, the network reached an accuracy of 0.733 and correctly identified 7 of the 9 death events, while incorrectly classifying 6 surviving patients as deaths.

There are important limitations when comparing the neural network with the classical models:

- **Validation records in the evaluation set.** The classical models used five-fold cross-validation on the training data for hyperparameter selection, followed by evaluation on the untouched 60-record test set. The neural network, however, used 30 records from the original test set as a validation set for early stopping and threshold selection. Its final evaluation included all 60 records to keep the final test set consistent with the traditional ML models, meaning half had already influenced NN development.
- **Feature selection on the test set.** The five input features are the top five from the Random Forest's permutation importance computed on the test set. The test set therefore influenced the network's design.
- **No cross-validation.** The neural network was not included in the classical models' cross-validation comparison.

Consequently, the neural network's results are likely somewhat optimistic. Two improvements would address this. First, reserve the original 60-record test set exclusively for final evaluation across all models, and take 30 records from the original training set as the neural network's validation set. This would leave 209 records for training, 30 for validation, and the same 60 held-out test records for evaluating all models. Second, choose the input features from importance computed with cross-validation on the training data only.

### Feature importance

Permutation importance for the tuned Random Forest on the test set identified serum creatinine, age, ejection fraction and, more weakly, serum sodium and creatinine phosphokinase as the most influential features. Binary features contributed little or nothing to predictive performance.

This is consistent with the original study, which also identified serum creatinine and ejection fraction as its most important features. However, the error bars of the leading features overlap, and their order changed between different train-test splits, so their exact ranking should be interpreted cautiously.

Importance computed on the training set gave a different ranking: serum creatinine and ejection fraction still led, but creatinine phosphokinase and platelets ranked above age.

### Limitations and overall conclusions

Overall, the results suggest that the available clinical features contain some predictive information, but that reliably identifying death events remains challenging. The relatively small dataset, limited predictive signal in several features, and exclusion of follow-up time are important limitations. Four very different algorithms, and a neural network, land in a similar range, which suggests the limit lies in the data rather than the choice of algorithm.

The results should therefore be considered exploratory rather than evidence of a model ready for clinical application. Again, this project was only meant as an educational exercise.

## Planned next steps

- Select the neural network's input features using cross-validated permutation importance on the training data, take its validation set from the training data, and repeat its training with several random seeds to measure how much the results vary.
- Compare these baseline results against models trained with synthetic data added, evaluating only on real held-out records, and generating synthetic data from the training records only so no test information leaks in.
