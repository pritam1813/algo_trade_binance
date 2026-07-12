import pickle
import pandas as pd


class SignalEngine:
    def __init__(self, model_path='xgb_trading_model.pkl'):
        # Load the pre-trained model
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)

    def get_signal(self, current_features: dict) -> int:
        """
        Receives live features, returns 1 for Long, 0 for Short/Hold.
        """
        # Convert dictionary to DataFrame for the model
        df = pd.DataFrame([current_features])
        prediction = self.model.predict(df)
        return int(prediction[0])