# Import os module for file system operations
import os
# Import argparse for command-line argument parsing (available but not currently used)
import argparse
# Import json for loading configuration files
import json
# Import NumPy for numerical operations
import numpy as np
# Import TensorFlow for deep learning
import tensorflow as tf
# Import Sequential model class for building linear stack of layers
from tensorflow.keras.models import Sequential
# Import necessary layer types for the LSTM model
# Embedding: Converts integer indices to dense vectors
# LSTM: Long Short-Term Memory recurrent layer
# Dense: Fully connected layer for output
# Dropout: Regularization layer that randomly drops connections
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
# Import callbacks for training control
# ModelCheckpoint: Saves model during training
# EarlyStopping: Stops training when validation loss stops improving
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
# Import joblib for loading saved objects (tokenizer)
import joblib
# Import matplotlib for creating plots and visualizations
import matplotlib.pyplot as plt # Added for plotting

def create_model(vocab_size, seq_length, embedding_dim=128, lstm_units=128, dropout_rate=0.3, recurrent_dropout_rate=0.3):
    """
    Creates a regularized LSTM model for next-word prediction.
    Architecture: Embedding -> Dropout -> LSTM -> Dense (softmax)
    Args:
        vocab_size: Size of vocabulary (number of unique words)
        seq_length: Total sequence length (input will be seq_length-1)
        embedding_dim: Dimensionality of word embeddings
        lstm_units: Number of units in LSTM layer
        dropout_rate: Dropout rate for embedding and LSTM output
        recurrent_dropout_rate: Dropout rate for LSTM recurrent connections
    Returns:
        Compiled Keras model
    """
    # Create Sequential model (layers are added in sequence)
    model = Sequential()
    # 1. Embedding Layer
    # Converts integer word indices to dense vectors of fixed size
    # vocab_size: size of vocabulary (number of possible input tokens)
    # embedding_dim: dimension of embedding vector for each word
    # input_length: length of input sequences (seq_length-1 because we predict the next word)
    model.add(Embedding(vocab_size, embedding_dim, input_length=seq_length-1))
    
    # 2. Dropout on Embeddings
    # Randomly sets a fraction of input units to 0 during training
    # Helps prevent overfitting by adding regularization
    model.add(Dropout(dropout_rate))
    
    # 3. LSTM Layer
    # Long Short-Term Memory layer processes sequential data
    # lstm_units: number of LSTM cells/units (determines model capacity)
    # dropout: dropout rate applied to inputs of LSTM
    # recurrent_dropout: dropout rate applied to recurrent connections within LSTM
    model.add(LSTM(lstm_units, 
                   dropout=dropout_rate, 
                   recurrent_dropout=recurrent_dropout_rate))
    
    # 4. Final Output Layer
    # Dense layer with softmax activation for multi-class classification
    # vocab_size: number of output classes (one for each possible next word)
    # softmax: converts raw scores to probability distribution over all words
    model.add(Dense(vocab_size, activation='softmax'))
    
    # Compile the model with loss function, optimizer, and metrics
    # sparse_categorical_crossentropy: loss for integer-encoded labels (not one-hot)
    # adam: adaptive learning rate optimization algorithm
    # accuracy: metric to track during training
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    # Return the compiled model ready for training
    return model

def plot_history(history, out_dir):
    """
    Plots and saves training history for loss and accuracy.
    Creates two separate plots showing training progress over epochs.
    Args:
        history: History object returned by model.fit() containing training metrics
        out_dir: Directory where plots will be saved
    """
    # Print status message for plot generation
    print("Generating training plots...")
    
    # --- Plot Loss ---
    # Create a new figure with specified size (width=10, height=5 inches)
    plt.figure(figsize=(10, 5))
    # Plot training loss over epochs (from history object)
    plt.plot(history.history['loss'], label='Training Loss')
    # Plot validation loss over epochs on same axes
    plt.plot(history.history['val_loss'], label='Validation Loss')
    # Set plot title
    plt.title('Model Loss per Epoch')
    # Label x-axis
    plt.xlabel('Epoch')
    # Label y-axis
    plt.ylabel('Loss')
    # Display legend to distinguish between lines
    plt.legend()
    # Add grid for easier reading of values
    plt.grid(True)
    # Construct full path for saving loss plot
    loss_plot_path = os.path.join(out_dir, 'model_loss_plot.png')
    # Save the figure to file
    plt.savefig(loss_plot_path)
    # Print confirmation message with file path
    print(f"Loss plot saved to {loss_plot_path}")

    # --- Plot Accuracy ---
    # Create a new figure for accuracy plot
    plt.figure(figsize=(10, 5))
    # Plot training accuracy over epochs
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    # Plot validation accuracy over epochs
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    # Set plot title
    plt.title('Model Accuracy per Epoch')
    # Label x-axis
    plt.xlabel('Epoch')
    # Label y-axis
    plt.ylabel('Accuracy')
    # Display legend
    plt.legend()
    # Add grid
    plt.grid(True)
    # Construct full path for saving accuracy plot
    acc_plot_path = os.path.join(out_dir, 'model_accuracy_plot.png')
    # Save the figure to file
    plt.savefig(acc_plot_path)
    # Print confirmation message with file path
    print(f"Accuracy plot saved to {acc_plot_path}")


def main(model_dir, epochs, batch_size, embedding_dim, lstm_units, dropout, recurrent_dropout, patience):
    """
    Main training function.
    Loads data, builds model, trains, and saves results.
    Args:
        model_dir: Directory containing preprocessed data
        epochs: Maximum number of training epochs
        batch_size: Number of samples per training batch
        embedding_dim: Dimension of word embeddings
        lstm_units: Number of LSTM units
        dropout: Dropout rate for regularization
        recurrent_dropout: Recurrent dropout rate for LSTM
        patience: Number of epochs to wait before early stopping
    """
    # --- Load Config and Data ---
    # Print status message for data loading
    print("Loading config and pre-processed data...")
    # Try block to handle potential file not found errors
    try:
        # Open and read configuration file
        with open(os.path.join(model_dir, 'config.json'), 'r') as f:
            # Parse JSON configuration
            config = json.load(f)
        
        # Extract vocabulary size from configuration
        vocab_size = config['vocab_size']
        # Extract sequence length from configuration
        seq_length = config['seq_length']
        
        # Load training input data from numpy file
        X_train = np.load(os.path.join(model_dir, 'X_train.npy'))
        # Load training target data from numpy file
        y_train = np.load(os.path.join(model_dir, 'y_train.npy'))
        # Load validation input data from numpy file
        X_val = np.load(os.path.join(model_dir, 'X_val.npy'))
        # Load validation target data from numpy file
        y_val = np.load(os.path.join(model_dir, 'y_val.npy'))
    
    # Catch file not found exception
    except FileNotFoundError:
        # Print error message if preprocessed data is missing
        print(f"Error: Could not find pre-processed data in '{model_dir}'.")
        # Provide instruction to run preprocessing first
        print("Please run the 'preprocess.py' script first.")
        # Exit function early
        return

    # Print loaded configuration values
    print(f"Loaded vocab size: {vocab_size}, seq_length: {seq_length}")
    # Print shapes of loaded data arrays to verify dimensions
    print(f"Training data shape: {X_train.shape}, Validation data shape: {X_val.shape}")

    # --- Build Model ---
    # Create LSTM model with specified hyperparameters
    model = create_model(
        vocab_size,  # Size of vocabulary for embedding layer
        seq_length,  # Length of input sequences
        embedding_dim=embedding_dim,  # Dimension of word embeddings
        lstm_units=lstm_units,  # Number of LSTM units
        dropout_rate=dropout,  # Dropout rate for regularization
        recurrent_dropout_rate=recurrent_dropout  # Recurrent dropout rate
    )
    # Print model architecture summary (layers, parameters, shapes)
    print(model.summary())

    # --- Define Callbacks ---
    
    # 1. ModelCheckpoint: Save the *best* model based on validation loss
    # Construct path for saving the model file
    checkpoint_path = os.path.join(model_dir, 'final_model.h5')
    # Create ModelCheckpoint callback
    checkpoint = ModelCheckpoint(
        checkpoint_path,  # Where to save the model
        monitor='val_loss',  # Monitor validation loss to determine "best"
        save_best_only=True, # Only save when validation loss improves
        verbose=1  # Print message when saving
    )
    
    # 2. EarlyStopping: Stop training when validation loss stops improving
    # Prevents overfitting by stopping when model stops improving
    early_stopping = EarlyStopping(
        monitor='val_loss', # Monitor validation loss for improvement
        patience=patience,  # Number of epochs with no improvement before stopping
        restore_best_weights=True, # Restore model weights from best epoch
        verbose=1  # Print message when stopping early
    )
    
    # Create list of all callbacks to pass to fit()
    callbacks_list = [checkpoint, early_stopping]

    # --- Train Model ---
    # Print status message for training start
    print("Starting model training...")
    # Train the model and store training history
    # fit() returns a History object containing loss and metric values
    history = model.fit(
        X_train, y_train,  # Training data (input and target)
        epochs=epochs,  # Maximum number of epochs to train
        batch_size=batch_size,  # Number of samples per gradient update
        validation_data=(X_val, y_val), # Validation data for monitoring performance
        callbacks=callbacks_list  # List of callbacks to apply during training
    )

    # Print completion message with saved model path
    print(f"Training complete. Best model saved to {checkpoint_path}")
    
    # --- Plot and Save History ---
    # Generate and save plots of training history
    plot_history(history, model_dir)


# Configuration constants for training
# MODEL_DIR: Directory containing preprocessed data and where model will be saved
MODEL_DIR = 'model_store'
# EPOCHS: Maximum number of training epochs
# Training may stop earlier if EarlyStopping triggers
EPOCHS = 50                 # Max epochs (EarlyStopping will stop it sooner)
# BATCH_SIZE: Number of training samples to process before updating weights
# Larger batches = faster training but more memory usage
BATCH_SIZE = 128
# EMBEDDING_DIM: Dimensionality of word embedding vectors
# Higher dimensions can capture more semantic information but increase model size
EMBEDDING_DIM = 128
# LSTM_UNITS: Number of units/cells in the LSTM layer
# More units = more model capacity but higher risk of overfitting
LSTM_UNITS = 128
# DROPOUT_RATE: Fraction of units to drop for regularization
# Helps prevent overfitting by randomly dropping connections during training
DROPOUT_RATE = 0.3          # Regularization
# RECURRENT_DROPOUT_RATE: Dropout rate for recurrent connections in LSTM
# Applied to connections between LSTM time steps
RECURRENT_DROPOUT_RATE = 0.3  # Regularization
# PATIENCE_EPOCHS: Number of epochs to wait for improvement before early stopping
# If validation loss doesn't improve for this many epochs, training stops
PATIENCE_EPOCHS = 3           # How many epochs to wait before stopping

# Execute the main training function with all specified parameters
main(
    model_dir=MODEL_DIR,  # Directory for data and model
    epochs=EPOCHS,  # Maximum training epochs
    batch_size=BATCH_SIZE,  # Batch size for training
    embedding_dim=EMBEDDING_DIM,  # Embedding dimension
    lstm_units=LSTM_UNITS,  # Number of LSTM units
    dropout=DROPOUT_RATE,  # Dropout rate
    recurrent_dropout=RECURRENT_DROPOUT_RATE,  # Recurrent dropout rate
    patience=PATIENCE_EPOCHS  # Early stopping patience
)