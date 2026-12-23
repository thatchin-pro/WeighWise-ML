from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler



def Preprocessing():
    # seperate cat and num
    numerical_columns = ['Age',  'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE','Height', 'Weight',]
    categorical_columns = ['Gender', 'family_history_with_overweight', 'FAVC', 'CAEC', 'SMOKE', 'SCC', 'CALC', 'MTRANS']

    # numerical preprocessing
    numerical_prepro = Pipeline(steps=[
        ("imputer",SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # categorical_preprocessing
    categorical_prepro = Pipeline(steps=[
        ("imputer",SimpleImputer(strategy="most_frequent")),
        ("encoder",OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        ))
    ])

    # combining both
    preprocessor = ColumnTransformer(transformers=[
        ("num",numerical_prepro,numerical_columns),
        ("cat",categorical_prepro,categorical_columns)
    ])

    return preprocessor
