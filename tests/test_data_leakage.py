import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.base import clone


def test_preprocessing_uses_training_fold_only():

    data = np.array([
        [10], [20], [30], [40], [50], [1000]
    ])

    kf = KFold(n_splits=3, shuffle=False)

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    for train_index, validation_index in kf.split(data):

        X_train_fold = data[train_index]
        X_validation_fold = data[validation_index]

        fold_pipeline = clone(pipeline)

        fold_pipeline.fit(X_train_fold)

        learned_median = (
            fold_pipeline.named_steps["imputer"].statistics_[0]
        )

        expected_median = np.median(X_train_fold)

        assert learned_median == expected_median

        transformed_validation = fold_pipeline.transform(
            X_validation_fold
        )

        assert len(transformed_validation) == len(X_validation_fold)







import pandas as pd
from sklearn.model_selection import KFold
from sklearn.base import clone

from src.preprocessing import create_preprocessor


def test_project_preprocessor_uses_training_folds_only():

    df = pd.read_csv("data/train.csv")

    X = df.drop(columns=["SalePrice", "Id"])

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    preprocessor = create_preprocessor(
        numeric_features,
        categorical_features
    )

    for train_idx, val_idx in kf.split(X):

        X_fold_train = X.iloc[train_idx]
        X_fold_val = X.iloc[val_idx]

        fold_preprocessor = clone(preprocessor)
        fold_preprocessor.fit(X_fold_train)

        # Check regular numerical medians
        regular_medians = (
            fold_preprocessor
            .named_transformers_["regular_num"]
            .named_steps["imputer"]
            .statistics_
        )

        regular_columns = (
            fold_preprocessor
            .transformers_[0][2]
        )

        expected_regular = (
            X_fold_train[regular_columns].median().values
        )

        assert (regular_medians == expected_regular).all()

        # Check skewed numerical medians
        skewed_medians = (
            fold_preprocessor
            .named_transformers_["skewed_num"]
            .named_steps["imputer"]
            .statistics_
        )

        skewed_columns = (
            fold_preprocessor
            .transformers_[1][2]
        )

        expected_skewed = (
            X_fold_train[skewed_columns].median().values
        )

        assert (skewed_medians == expected_skewed).all()

        # Transform validation data
        transformed_val = fold_preprocessor.transform(
            X_fold_val
        )

        assert transformed_val.shape[0] == len(X_fold_val)
