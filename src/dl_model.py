import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import os
import joblib

class LSTMModel:
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        self.model = None

    def build_model(self, input_shape):
        """
        Builds the LSTM model.
        input_shape: (time_steps, features)
        """
        model = Sequential()
        # 1st LSTM Layer
        model.add(Input(shape=input_shape))
        model.add(LSTM(units=50, return_sequences=True))
        model.add(Dropout(0.2))
        
        # 2nd LSTM Layer
        model.add(LSTM(units=50, return_sequences=False))
        model.add(Dropout(0.2))
        
        # Dense Layers
        model.add(Dense(25))
        model.add(Dense(1)) # Output layer (Regressing Price)
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
        self.model = model
        return model

    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=20, batch_size=32):
        """
        Trains the model.
        """
        if self.model is None:
            self.build_model((X_train.shape[1], X_train.shape[2]))
            
        callbacks = []
        if X_val is not None:
            callbacks.append(EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True))
            
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val) if X_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        return history

    def predict(self, X):
        return self.model.predict(X)

    def save_model(self, version='v1'):
        path = os.path.join(self.model_dir, f'lstm_model_{version}.keras')
        self.model.save(path)
        print(f"LSTM Model saved to {path}")

    def load_model(self, version='v1'):
        path = os.path.join(self.model_dir, f'lstm_model_{version}.keras')
        from tensorflow.keras.models import load_model
        self.model = load_model(path)
        print(f"LSTM Model loaded from {path}")
