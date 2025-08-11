import pandas as pd
from sklearn.preprocessing import LabelEncoder
import pickle

# Load original data
df = pd.read_csv('data/heart.csv')
encoders = {}

# Only encode categorical columns
categorical_cols = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = dict(zip(le.classes_, le.transform(le.classes_)))
    print(f"Column: {col}")
    for k, v in encoders[col].items():
        print(f"  {k} -> {v}")
    print()

# Save preprocessed data
df.to_csv('data/heart_preprocessed.csv', index=False)
print('Preprocessed dataset saved as heart_preprocessed.csv')

# Save encoders for later use
with open('utils/encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)
print('Encoders saved as encoders.pkl')
