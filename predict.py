import joblib
import pandas as pd

# 1. Load saved model and label encoder
model = joblib.load("models/model.pkl")
le = joblib.load("models/label_encoder.pkl")


# 2. Helper functions that keep asking until the answer is valid
def ask_choice(question, options):
    while True:
        answer = input(f"{question} {options}: ").strip()
        for option in options:
            if answer.lower() == option.lower():
                return option          # return with the exact spelling from training
        print("Invalid choice. Please type one of:", options)


def ask_number(question, low, high):
    while True:
        try:
            value = float(input(f"{question} ({low} to {high}): "))
            if low <= value <= high:
                return value
            print(f"Please enter a value between {low} and {high}.")
        except ValueError:
            print("Please enter a number.")


# 3. Ask the user for the 16 inputs
print("\n--- Obesity Level Predictor ---\n")

data = {
    "Gender": ask_choice("Gender", ["Male", "Female"]),
    "Age": ask_number("Age in years", 10, 100),
    "Height": ask_number("Height in meters, e.g. 1.70", 1.0, 2.5),
    "Weight": ask_number("Weight in kg", 20, 300),
    "family_history_with_overweight": ask_choice("Family history of overweight", ["yes", "no"]),
    "FAVC": ask_choice("Do you eat high-calorie food often", ["yes", "no"]),
    "FCVC": ask_number("Vegetables in meals (1=never, 2=sometimes, 3=always)", 1, 3),
    "NCP": ask_number("Main meals per day", 1, 4),
    "CAEC": ask_choice("Eating between meals", ["no", "Sometimes", "Frequently", "Always"]),
    "SMOKE": ask_choice("Do you smoke", ["yes", "no"]),
    "CH2O": ask_number("Daily water (1=under 1L, 2=1-2L, 3=over 2L)", 1, 3),
    "SCC": ask_choice("Do you monitor your calories", ["yes", "no"]),
    "FAF": ask_number("Physical activity (0=none, 1=1-2 days, 2=2-4 days, 3=4-5 days)", 0, 3),
    "TUE": ask_number("Time on devices (0=0-2 hrs, 1=3-5 hrs, 2=over 5 hrs)", 0, 2),
    "CALC": ask_choice("Alcohol", ["no", "Sometimes", "Frequently", "Always"]),
    "MTRANS": ask_choice("Main transport",
                         ["Public_Transportation", "Walking", "Automobile", "Motorbike", "Bike"]),
}

# 4. One-row table with the same column names as training
input_df = pd.DataFrame([data])

# 5. Predict
pred_number = model.predict(input_df)[0]
pred_class = le.inverse_transform([pred_number])[0]
probabilities = model.predict_proba(input_df)[0]

# 6. Show results
print("\n--- Result ---")
print("Predicted class:", pred_class)

print("\nProbability of each class:")
for name, prob in zip(le.classes_, probabilities):
    print(f"  {name:<22} {prob * 100:5.1f}%")