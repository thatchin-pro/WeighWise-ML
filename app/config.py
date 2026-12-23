from pathlib import Path

# Paths (work no matter where you run from)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
ENCODER_PATH = BASE_DIR / "models" / "label_encoder.pkl"
DATA_PATH = BASE_DIR / "data" / "ObesityDataSet.csv"
TEST_PATH = BASE_DIR / "data" / "test.csv"

# Dropdown options (spelling must match the dataset)
GENDER_OPTIONS = ["Male", "Female"]
YES_NO = ["yes", "no"]
NO_YES = ["no", "yes"]
FREQ_OPTIONS = ["no", "Sometimes", "Frequently", "Always"]
TRANSPORT_OPTIONS = ["Public_Transportation", "Walking", "Automobile",
                     "Motorbike", "Bike"]

# 7 classes -> 4 groups (group name, box color)
GROUPS = {
    "Insufficient_Weight": ("Underweight", "info"),
    "Normal_Weight": ("Normal", "success"),
    "Overweight_Level_I": ("Overweight", "warning"),
    "Overweight_Level_II": ("Overweight", "warning"),
    "Obesity_Type_I": ("Obese", "error"),
    "Obesity_Type_II": ("Obese", "error"),
    "Obesity_Type_III": ("Obese", "error"),
}
