# Titanic Missing Data Imputation (Mean/Median)

This repository demonstrates practical feature engineering techniques for handling missing data using **Mean and Median Imputation**. The analysis is performed on a simplified version of the classic Titanic dataset (`titanic_toy.csv`).

## 📊 Dataset Overview
The dataset contains 891 rows and 4 columns with varying degrees of missing values:
*   **Age**: ~19.87% missing values (714 non-null, `float64`)
*   **Fare**: ~5.05% missing values (846 non-null, `float64`)
*   **Family**: 0% missing values (891 non-null, `int64`)
*   **Survived**: 0% missing values (Target variable, `int64`)

## 🛠️ Tech Stack & Libraries
*   **Python 3**
*   **Data Manipulation**: `pandas`, `numpy`
*   **Visualization**: `matplotlib`
*   **Machine Learning**: `scikit-learn` (`train_test_split`, `SimpleImputer`, `ColumnTransformer`)

## 🚀 Workflow Pipeline
1. **Data Exploration**: Loading the dataset and analyzing the percentage of missing values per column.
2. **Data Splitting**: Partitioning the data into train and test sets to prevent data leakage during imputation.
3. **Imputation Strategy**:
    * Applying **Median Imputation** for highly skewed distributions or variables with significant outliers (e.g., `Age`).
    * Applying **Mean Imputation** for normally distributed numerical variables.
4. **Scikit-Learn Implementation**: Utilizing `ColumnTransformer` and `SimpleImputer` to build a scalable and reproducible preprocessing pipeline.
   
## 💡 Key Insights from EDA

*   **Missingness Profile**: The dataset presents two distinct types of missingness. `Age` has a high missing rate (~19.87%), which requires careful handling as it represents nearly a fifth of the data. `Fare` has a low missing rate (~5.05%), making it less prone to massive distribution distortion during imputation.
*   **Imputation Strategy Selection**: 
    *   **Median Imputation** is ideal for `Age` because age distributions in historical datasets often skew younger, and the median is robust against any extreme outlier values.
    *   **Mean Imputation** can be safely used for `Fare` if the distribution is relatively symmetric, though `Fare` in Titanic datasets typically exhibits a right-skew (few high-paying passengers). *Note: If visualization shows heavy skewness for Fare, switching to median is recommended.*
*   **Data Leakage Prevention**: By utilizing `train_test_split` before applying `SimpleImputer`, we ensure that the mean and median values are calculated **only from the training set** and then propagated to the test set. This prevents information from the test set from leaking into the training phase.
*   **Pipeline Efficiency**: Bundling the imputers into a `ColumnTransformer` allows us to clean multiple columns with different strategies in a single, clean execution step, making the code production-ready.

##  Future Scope & Enhancements

*   **Advanced Imputation Techniques**: Grouping numerical imputation by categorical indicators (e.g., calculating the median age based on the passenger's class `Pclass` or title like Mr./Mrs./Miss) to yield much more accurate replacements.
*   **Multivariate Imputation**: Transitioning from univariate imputation (`SimpleImputer`) to multivariate methods like **KNNImputer** or **IterativeImputer** (MICE) to predict missing values using correlations across all features.
*   **Adding Missingness Indicators**: Implementing `add_indicator=True` inside `SimpleImputer` to automatically create binary flag columns (e.g., `Age_num_missing`). This preserves the information that a value was originally missing, which tree-based machine learning models can leverage.
*   **Downstream Model Evaluation**: Building a predictive classification pipeline (e.g., Logistic Regression or Random Forest) after the transformer to evaluate and compare how Mean vs. Median imputation directly impacts final model accuracy.
