from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline


# 8.model

def trainModel(X_train,y_train_enc,preprocessor):

    

    model = Pipeline(steps=[
        ("pre", preprocessor),
        ("xgb", XGBClassifier(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=3,
            subsample=1.0,
            colsample_bytree=1.0,
            min_child_weight=1,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train_enc)

    return model