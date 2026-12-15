# Module 1 – Data Audit Report

## 1. Dataset Overview

- **Dataset:** Kaggle House Prices – Advanced Regression Techniques
- **Total records:** 1,460
- **Total columns:** 81
- **Target variable:** SalePrice
- **Identifier:** Id
- **Input features:** 79

The dataset contains residential property information used to develop a machine learning model for predicting house sale prices.

The identifier column `Id` was excluded from the input features, and `SalePrice` was separated as the prediction target.

## 2. Missing Value Analysis

The dataset contains 19 columns with missing values.

Missing values were investigated to understand whether they represent structural absence or unknown/unrecorded information.

### 2.1 Missing Values That Mean Not Applicable

Based on the official dataset description, some missing values indicate that a property does not have a particular feature.

Examples include:

- **PoolQC:** No pool
- **MiscFeature:** No miscellaneous feature
- **Alley:** No alley access
- **Fence:** No fence
- **FireplaceQu:** No fireplace
- **GarageType:** No garage
- **GarageFinish:** No garage
- **GarageQual:** No garage
- **GarageCond:** No garage
- **BsmtQual:** No basement
- **BsmtCond:** No basement
- **BsmtExposure:** No basement
- **BsmtFinType1:** No basement
- **BsmtFinType2:** No basement

These missing values should be represented using an explicit category such as "None" rather than treated as ordinary unknown information.

### 2.2 Missing Values That Need Investigation

- **LotFrontage:** Missing street-frontage measurements. Median imputation was selected because it is less sensitive to extreme values than the mean.
- **Electrical:** One missing value. The missing categorical value is handled using an "Unknown" category.
- **MasVnrType:** Missing values were investigated by comparing them with MasVnrArea to understand whether masonry veneer was absent or its type was unknown.
- **MasVnrArea:** Missing numerical measurements are handled using median imputation.

### 2.3 Missing Value Handling Decisions

The following preprocessing decisions were selected:

- Structural absence in categorical features is represented as "None".
- Other missing categorical values are represented as "Unknown".
- Missing numerical values are filled using the median.
- Imputation is performed inside the machine learning preprocessing pipeline.

## 3. Outlier Investigation

The `GrLivArea` feature was investigated to identify unusually large houses.

### Dataset Statistics

- Mean living area: 1,515.46 sq ft
- Median living area: 1,464 sq ft
- Maximum living area: 5,642 sq ft

Two unusual observations were investigated:

| ID | GrLivArea | SalePrice | OverallQual |
|---|---:|---:|---:|
| 524 | 4,676 | 184,750 | 10 |
| 1299 | 5,642 | 160,000 | 10 |

Both properties have high living areas and excellent overall quality ratings, but comparatively low sale prices.

Their records also show recent construction and Partial sale conditions.

### Decision

These observations are potential outliers, but there is insufficient evidence to classify them as data errors.

Both records will be retained during initial preprocessing. Their influence will be evaluated during model development.

## 4. Categorical Feature Encoding

Categorical features were divided into ordinal and nominal groups.

### 4.1 Ordinal Features

Ten quality-related features were encoded using `OrdinalEncoder` because their categories have a meaningful order.

The selected category order is:

`None < Po < Fa < TA < Gd < Ex`

The ordinal features are:

- ExterQual
- ExterCond
- BsmtQual
- BsmtCond
- HeatingQC
- KitchenQual
- FireplaceQu
- GarageQual
- GarageCond
- PoolQC

### 4.2 Nominal Features

Features without a meaningful ranking were encoded using `OneHotEncoder`.

This converts categorical values into separate binary columns without introducing an artificial numerical order.

### 4.3 Special Feature Classification: MSSubClass

Although `MSSubClass` contains numeric codes, it represents different dwelling types rather than a continuous measurement.

Therefore, it was classified as a nominal categorical feature and processed using `OneHotEncoder`.

### 4.4 Missing Value Handling

- Structural absence is represented as "None".
- Other missing categorical values are represented as "Unknown".
- Numerical missing values are handled using median imputation.

## 5. Numerical Feature Transformation

Numerical features were divided into regular and highly skewed groups.

Highly skewed numerical features were identified using skewness analysis.

The `log1p` transformation was applied to selected non-negative skewed numerical features to reduce the influence of large values.

The transformation is:

`log1p(x) = log(1 + x)`

This transformation can also handle zero values safely.

`StandardScaler` was applied to numerical features to standardize their scales.

All transformations and imputations were implemented inside a Scikit-learn preprocessing pipeline.

## 6. MasVnrType and MasVnrArea Investigation

Investigation revealed 872 missing values in `MasVnrType`.

The relationship with `MasVnrArea` was examined:

- 859 records had `MasVnrArea = 0`.
- 5 records had positive `MasVnrArea` but missing `MasVnrType`.
- 8 records had both `MasVnrType` and `MasVnrArea` missing.

### Decision

Missing `MasVnrType` values will initially be represented as "Unknown" to avoid incorrectly assuming that all houses have no masonry veneer.

`MasVnrArea` will use median imputation within the preprocessing pipeline.

### Reason

Missing categorical information does not always indicate that the physical feature is absent. Additional investigation is necessary before assigning an absence category.

## 7. Data Dictionary

A data dictionary containing all 79 input features was created.

It includes:

- Feature name
- Data type
- Missing-value count
- Missing-value percentage
- Feature meaning

`MSSubClass` was classified as categorical based on its actual meaning rather than its numeric storage format.

**File:** `reports/data_dictionary.csv`

## 8. Leakage-Safe Preprocessing Pipeline

A Scikit-learn preprocessing pipeline was developed using `ColumnTransformer` and `Pipeline`.

The pipeline includes:

- Numerical median imputation
- Skewness correction using `log1p`
- Numerical feature scaling
- Ordinal encoding for quality-related features
- One-hot encoding for nominal categorical features
- Appropriate categorical missing-value handling

The dataset was split into training and testing sets before fitting the preprocessing pipeline.

- Training records: 1,168
- Testing records: 292

The preprocessing pipeline was fitted only on training data. The testing data was transformed using the already-fitted pipeline.

### Leakage Verification

Two automated tests were executed successfully using `pytest`.

The tests verify that:

- Preprocessing is fitted using training-fold data.
- Numerical imputation statistics are learned from the corresponding training folds.
- The project preprocessing pipeline can be cloned and fitted separately within each cross-validation fold.

**Test result: 2 passed.**

## 9. Preprocessing Results

After updating `MSSubClass` to categorical, the preprocessing pipeline successfully transformed the dataset.

| Dataset | Rows | Processed Features |
|---|---:|---:|
| Training | 1,168 | 275 |
| Testing | 292 | 275 |

Feature classification:

- Numerical features: 35
- Categorical features: 44
- Total input features: 79

The processed feature count is 275 after categorical encoding.

## 10. Final Conclusion

The dataset was examined to understand its structure, missing values, feature types, and unusual observations.

Missing values were investigated based on their meaning, and suitable preprocessing decisions were selected.

Numerical and categorical features were handled using appropriate transformations and encoders. A leakage-safe preprocessing pipeline was developed and verified using two automated tests.

Unusual observations were retained because there was insufficient evidence to classify them as incorrect data.

The prepared dataset and preprocessing pipeline provide a foundation for the next module, which focuses on feature engineering and linear regression models.