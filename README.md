# Heart Disease Prediction Project

This project predicts the likelihood of heart disease in a person using a neural network built with PyTorch. The codebase is modular, well-structured, and designed for easy extension and experimentation. This README provides a detailed technical overview, including data flow, preprocessing, model architecture, and usage instructions.

## Project Structure

```
heart-failure/
│
├── data/
│   ├── heart.csv                # Original dataset
│   └── heart_preprocessed.csv   # Preprocessed dataset (generated)
│
├── models/
│   ├── model.py                 # Neural network model definition
│   └── heart_model.pth          # Trained model weights (generated)
│
├── utils/
│   ├── encode_tool.py           # Tools for encoding categorical data
│   ├── encoders.pkl             # Saved encoders (generated)
│   └── preprocess.py            # Preprocessing script
│
├── main.py                      # Script to train the model
├── test_model.py                # Script to test the model with new data
└── README.md                    # This file
```

## Data Description

The dataset (`data/heart.csv`) contains the following columns:
- **Age**: Age of the patient (numeric)
- **Sex**: Gender (categorical: 'M', 'F')
- **ChestPainType**: Type of chest pain (categorical: 'ATA', 'NAP', 'ASY', etc.)
- **RestingBP**: Resting blood pressure (numeric)
- **Cholesterol**: Serum cholesterol in mg/dl (numeric)
- **FastingBS**: Fasting blood sugar > 120 mg/dl (binary: 0, 1)
- **RestingECG**: Resting electrocardiographic results (categorical)
- **MaxHR**: Maximum heart rate achieved (numeric)
- **ExerciseAngina**: Exercise-induced angina (categorical: 'Y', 'N')
- **Oldpeak**: ST depression induced by exercise (numeric)
- **ST_Slope**: Slope of the peak exercise ST segment (categorical)
- **HeartDisease**: Target variable (binary: 0 = No, 1 = Yes)

## Data Preprocessing

- **Script:** `utils/preprocess.py`
- Reads `data/heart.csv` using pandas.
- Identifies categorical columns: `Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`.
- Uses `sklearn.preprocessing.LabelEncoder` to convert each categorical column to integer codes.
- Prints the mapping for each categorical column (e.g., 'M' → 1, 'F' → 0).
- Saves the processed data as `data/heart_preprocessed.csv`.
- Saves the encoders as `utils/encoders.pkl` (a dictionary of mappings) for use during inference.

**Technical Note:**
- The label encoders are stored as dictionaries, not as sklearn objects, for easy serialization and portability.
- The preprocessing script is idempotent: you can run it multiple times without side effects.

## Model Architecture

- **Script:** `models/model.py`
- Defines a PyTorch neural network class `HeartNet`.
- The architecture is a simple feedforward network:
  - Input layer: matches the number of features after preprocessing
  - One or more hidden layers (e.g., Linear + ReLU)
  - Output layer: single neuron with sigmoid activation for binary classification
- The model is designed for tabular data and can be easily modified (e.g., add more layers, change activation functions).

**Example Architecture:**
```python
class HeartNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)
```

## Model Training

- **Script:** `main.py`
- Loads `data/heart_preprocessed.csv`.
- Splits data into features (X) and target (y).
- Performs train/test split (default: 80/20) using scikit-learn.
- Converts data to PyTorch tensors.
- Instantiates the `HeartNet` model.
- Uses binary cross-entropy loss (`nn.BCELoss`) and Adam optimizer.
- Trains for a configurable number of epochs (default: 100).
- Prints training loss every 10 epochs.
- Evaluates accuracy on the test set after training.
- Saves the trained model weights to `models/heart_model.pth`.

**Technical Note:**
- The model expects all features to be numeric. Categorical features must be encoded before training or inference.
- The training script can be easily modified to add callbacks, early stopping, or other metrics.

## Encoding New Data for Inference

- **Script:** `utils/encode_tool.py`
- Loads the saved encoders from `utils/encoders.pkl`.
- Provides a function `convert_to_numerical(input_dict)` that takes a dictionary of user input (with string values for categorical fields) and returns a dictionary with all values numeric.
- Prints the mapping for each categorical column for transparency.
- This ensures that new data is encoded in the same way as the training data.

## Model Inference (Testing)

- **Script:** `test_model.py`
- Example input is provided as a Python dictionary (e.g., `{'Sex': 'M', 'ChestPainType': 'ATA', ...}`).
- The script uses `convert_to_numerical` to encode the input.
- The input is converted to a pandas DataFrame, then to a PyTorch tensor.
- Loads the trained model weights from `models/heart_model.pth`.
- Runs the model in evaluation mode and prints the prediction (1 = Heart Disease, 0 = No Heart Disease).

## How to Run the Project

1. **Preprocess the Data:**
   ```bash
   python utils/preprocess.py
   ```
2. **Train the Model:**
   ```bash
   python main.py
   ```
3. **Test the Model:**
   ```bash
   python test_model.py
   ```

## How to Modify or Extend the Project

- **Change the Model:** Edit `models/model.py` to change the neural network architecture.
- **Add Features:** Add new columns to your CSV, update preprocessing and model input dimensions.
- **Use a Different Dataset:** Replace `data/heart.csv` and rerun preprocessing and training.
- **Change Preprocessing:** Edit `utils/preprocess.py` and `utils/encode_tool.py` for new encoding logic.
- **Experiment with Training:** Modify `main.py` to change optimizer, loss, batch size, or add new metrics.

## Requirements

- Python 3.x
- pandas
- scikit-learn
- torch (PyTorch)

Install requirements with:
```bash
pip install pandas scikit-learn torch
```

## Troubleshooting

- If you add new categorical values, rerun `utils/preprocess.py` to update encoders.
- If you change the model architecture, retrain and save new weights.
- If you get shape errors, check that your input data matches the model's expected input size.

## Summary

This project provides a full pipeline for heart disease prediction using tabular data and deep learning. The code is modular, well-commented, and designed for both beginners and advanced users. You can easily swap in new data, change the model, or adjust preprocessing as needed.

For any questions or contributions, please open an issue or pull request.
