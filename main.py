import os
import joblib

from src.load_data import loadDataset
from src.preprocessing import Preprocessing
from src.train import trainModel
from src.evaluate import evaluation

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

df, X, y = loadDataset()

# split train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

test_df = X_test.copy()
test_df["NObeyesdad"] = y_test
test_df.to_csv("data/test.csv", index=False)

preprocessor = Preprocessing()

# encode target
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)

# train
model = trainModel(X_train, y_train_enc, preprocessor)

# evaluate
evaluation(X_test, y_test_enc, model, le)

# ---------- NEW: save model and encoder ----------
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/model.pkl")
joblib.dump(le, "models/label_encoder.pkl")

print("Saved: models/model.pkl and models/label_encoder.pkl")