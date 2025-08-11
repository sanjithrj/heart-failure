import sys
sys.path.append('utils')
sys.path.append('models')
import torch
import pandas as pd
from models.model import HeartNet
from utils.encode_tool import convert_to_numerical

# Example categorical input (replace with your own values)
input_data = {
    'Age': 50,  # Age is not encoded
    'Sex': 'F',   # Use string value
    'ChestPainType': 'ATA',
    'RestingBP': 120,
    'Cholesterol': 200,
    'FastingBS': 0,
    'RestingECG': 'Normal',
    'MaxHR': 150,
    'ExerciseAngina': 'N',
    'Oldpeak': 1.0,
    'ST_Slope': 'Up'
}

# Convert categorical values to numerical using encoders
data_numerical = convert_to_numerical(input_data)
input_df = pd.DataFrame([data_numerical])
input_tensor = torch.tensor(input_df.values, dtype=torch.float32)

model = HeartNet(input_tensor.shape[1])
model.load_state_dict(torch.load('models/heart_model.pth'))
model.eval()

with torch.no_grad():
    output = model(input_tensor)
    prediction = (output > 0.5).int().item()
    print(f'Predicted Heart Disease: {prediction} (1=Yes, 0=No)')
