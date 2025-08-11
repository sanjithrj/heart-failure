import pickle
import pandas as pd

# Load encoders saved during preprocessing
with open('utils/encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)

# Print mapping for each column
for col, mapping in encoders.items():
    print(f"Column: {col}")
    for k, v in mapping.items():
        print(f"  {k} -> {v}")
    print()

def convert_to_numerical(input_dict):
    """
    Convert input dictionary with categorical values to numerical using encoders.
    """
    output = input_dict.copy()
    for col, mapping in encoders.items():
        if col in output:
            output[col] = mapping.get(output[col], None)
    return output

# Example usage:
# user_input = {'Age': 40, 'Sex': 'M', 'ChestPainType': 'ATA', ...}
# print(convert_to_numerical(user_input))
