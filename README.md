# Heart Disease Prediction Project

This project predicts the likelihood of heart disease using a neural network built with PyTorch. The model is trained on heart disease data with various medical indicators to predict whether a patient has heart disease.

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
│   └── encoders.pkl             # Saved encoders (generated)
│
├── preprocess.py                # Preprocessing script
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

The preprocessing script (`preprocess.py`) handles the conversion of categorical data to numerical format:
- Reads `data/heart.csv` using pandas
- Encodes categorical columns: `Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`
- Uses `sklearn.preprocessing.LabelEncoder` to convert each categorical column to integer codes
- Saves the processed data as `data/heart_preprocessed.csv`
- Saves the encoders as `utils/encoders.pkl` for use during inference

## Model Architecture

The neural network is defined in `models/model.py` as a simple feedforward network:
- Input layer: matches the number of features (11 features after preprocessing)
- Hidden layer 1: 16 neurons with ReLU activation
- Hidden layer 2: 8 neurons with ReLU activation  
- Output layer: 1 neuron with Sigmoid activation for binary classification

```python
class HeartNet(nn.Module):
    def __init__(self, input_dim):
        super(HeartNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)
```

## Model Training

The training script (`main.py`) performs the following:
- Loads `data/heart_preprocessed.csv`
- Splits data into features (X) and target (y) 
- Performs 80/20 train/test split
- Converts data to PyTorch tensors
- Trains for 100 epochs using binary cross-entropy loss and Adam optimizer
- Prints training loss every 10 epochs
- Evaluates accuracy on the test set
- Saves the trained model weights to `models/heart_model.pth`

## Encoding New Data for Inference

The `utils/encode_tool.py` script:
- Loads the saved encoders from `utils/encoders.pkl`
- Provides a `convert_to_numerical(input_dict)` function that converts categorical values to numeric codes
- Ensures new data is encoded consistently with the training data

## Model Inference (Testing)

The `test_model.py` script demonstrates how to make predictions:
- Provides example input as a Python dictionary with patient data
- Uses `convert_to_numerical` to encode categorical values
- Converts input to a PyTorch tensor
- Loads the trained model weights from `models/heart_model.pth`
- Outputs prediction: 1 = Heart Disease, 0 = No Heart Disease

## How to Run the Project

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   Or manually install:
   ```bash
   pip install pandas scikit-learn torch
   ```

2. **Preprocess the Data:**
   ```bash
   python preprocess.py
   ```

3. **Train the Model:**
   ```bash
   python main.py
   ```

4. **Test the Model:**
   ```bash
   python test_model.py
   ```

## Customization

- **Model Architecture:** Edit `models/model.py` to change the neural network layers
- **Training Parameters:** Modify `main.py` to adjust learning rate, epochs, or optimizer
- **New Features:** Add columns to `data/heart.csv` and update preprocessing accordingly
- **Different Dataset:** Replace `data/heart.csv` with your own heart disease dataset

## Requirements

- Python 3.x
- pandas
- scikit-learn  
- torch (PyTorch)

## Notes

- The model expects all categorical features to be encoded before prediction
- If you modify the model architecture, you'll need to retrain and save new weights
- The dataset includes 11 features: Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, and ST_Slope

## License

This project is open source. Feel free to use and modify it for your own purposes.
