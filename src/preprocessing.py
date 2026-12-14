
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder,
    FunctionTransformer
)
from sklearn.compose import ColumnTransformer


def create_preprocessor(numeric_features, categorical_features):

    # 1. Define skewed numerical features
    skewed_numeric_features = [
        "MiscVal", "PoolArea", "LotArea", "3SsnPorch",
        "LowQualFinSF", "BsmtFinSF2", "ScreenPorch",
        "BsmtHalfBath", "EnclosedPorch", "LotFrontage",
        "OpenPorchSF", "MasVnrArea", "BsmtFinSF1",
        "TotalBsmtSF", "WoodDeckSF", "GrLivArea", "1stFlrSF"
    ]

    skewed_numeric_features = [
        col for col in skewed_numeric_features
        if col in numeric_features
    ]

    regular_numeric_features = [
        col for col in numeric_features
        if col not in skewed_numeric_features
    ]

    # 2. Regular numerical pipeline
    regular_numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # 3. Skewed numerical pipeline
    skewed_numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("log_transform", FunctionTransformer(np.log1p)),
        ("scaler", StandardScaler())
    ])

    # 4. Ordinal features
    ordinal_features = [
        "ExterQual", "ExterCond", "BsmtQual",
        "BsmtCond", "HeatingQC", "KitchenQual",
        "FireplaceQu", "GarageQual", "GarageCond",
        "PoolQC"
    ]

    ordinal_features = [
        col for col in ordinal_features
        if col in categorical_features
    ]

    quality_order = ["None", "Po", "Fa", "TA", "Gd", "Ex"]

    ordinal_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(
            strategy="constant", fill_value="None"
        )),
        ("encoder", OrdinalEncoder(
            categories=[quality_order] * len(ordinal_features),
            handle_unknown="use_encoded_value",
            unknown_value=-1
        ))
    ])

    # 5. Structural absence features
    absence_features = [
        "PoolQC", "MiscFeature", "Alley", "Fence",
        "FireplaceQu", "GarageFinish", "GarageQual",
        "GarageType", "GarageCond", "BsmtExposure",
        "BsmtFinType2", "BsmtQual", "BsmtFinType1",
        "BsmtCond"
    ]

    absence_features = [
        col for col in absence_features
        if col in categorical_features
    ]

    absence_nominal_features = [
        col for col in absence_features
        if col not in ordinal_features
    ]

    # 6. Remaining nominal features
    nominal_features = [
        col for col in categorical_features
        if col not in absence_features
        and col not in ordinal_features
    ]

    absence_nominal_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(
            strategy="constant", fill_value="None"
        )),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    nominal_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(
            strategy="constant", fill_value="Unknown"
        )),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # 7. Combine all pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ("regular_num", regular_numeric_pipeline,
             regular_numeric_features),
            ("skewed_num", skewed_numeric_pipeline,
             skewed_numeric_features),
            ("ordinal", ordinal_pipeline, ordinal_features),
            ("absence_cat", absence_nominal_pipeline,
             absence_nominal_features),
            ("nominal", nominal_pipeline, nominal_features)
        ]
    )

    return preprocessor
