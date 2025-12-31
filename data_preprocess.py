# Import os module for file system operations
import os
# Import argparse for command-line argument parsing (not currently used but available)
import argparse
# Import NumPy for numerical operations and array handling
import numpy as np
# Import pandas for data manipulation and CSV file reading
import pandas as pd
# Import joblib for serializing Python objects (saving tokenizer)
import joblib
# Import json for saving/loading configuration in JSON format
import json
# Import Tokenizer for converting text to sequences of integers
from tensorflow.keras.preprocessing.text import Tokenizer
# Import pad_sequences for padding sequences to uniform length
from tensorflow.keras.preprocessing.sequence import pad_sequences
# Import train_test_split for splitting data into train/validation/test sets
from sklearn.model_selection import train_test_split

def load_lines(path):
    """
    Loads text lines from a CSV or text file.
    Handles both CSV files with 'PlayerLine' column and plain text files.
    Args:
        path: File path to load data from
    Returns:
        List of text lines (strings)
    """
    # Check if file exists and has .csv extension
    if os.path.exists(path) and path.endswith('.csv'):
        # Try to load the specific dataset structure
        try:
            # Read CSV file into pandas DataFrame
            df = pd.read_csv(path)
            # Check if expected 'PlayerLine' column exists
            if 'PlayerLine' in df.columns:
                # Extract PlayerLine column, remove NaN values, convert to string, and convert to list
                # dropna() removes missing values
                # astype(str) ensures all values are strings
                # tolist() converts pandas Series to Python list
                return df['PlayerLine'].dropna().astype(str).tolist()
        # Catch any exception during CSV reading
        except Exception as e:
            # Print error message and fall back to plain text reading
            print(f"Could not read CSV {path}: {e}. Trying as plain text.")
            
    # Fallback for plain text file or CSVs without the expected column
    try:
        # Open file with UTF-8 encoding, ignoring decode errors
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            # Read all lines, strip whitespace, and keep only non-empty lines
            # l.strip() removes leading/trailing whitespace
            # if l.strip() filters out empty lines
            return [l.strip() for l in f if l.strip()]
    # Catch any exception during file reading
    except Exception as e:
        # Print error message and return empty list
        print(f"Error: Could not read file {path}.")
        return []


def build_and_save(data_path, out_dir='model_store', seq_length=6, vocab_size=None, test_split=0.1, val_split=0.1):
    """
    Loads data, tokenizes, creates splits, and saves all artifacts.
    This is the main preprocessing function that prepares data for LSTM training.
    Args:
        data_path: Path to the input text file
        out_dir: Output directory for saving processed data
        seq_length: Total sequence length (context + target word)
        vocab_size: Maximum vocabulary size (None for unlimited)
        test_split: Fraction of data for testing
        val_split: Fraction of data for validation
    """
    # Print status message indicating data loading
    print(f"Loading data from {data_path}...")
    # Load all text lines from the file
    texts = load_lines(data_path)
    # Check if any text was loaded
    if not texts:
        # Print error and exit if no data found
        print("No text data found. Please check the --data path.")
        return
    
    # Print number of lines successfully loaded
    print(f"Loaded {len(texts)} lines.")
    # Create output directory if it doesn't exist
    # exist_ok=True prevents error if directory already exists
    os.makedirs(out_dir, exist_ok=True)
    
    # Fit tokenizer
    # Print status message for tokenizer fitting
    print("Fitting tokenizer...")
    # Use 0 or None to signify no limit on vocabulary size
    if vocab_size == 0: # Use 0 or None to signify no limit
        vocab_size = None
    
    # Create Tokenizer object
    # oov_token='<OOV>' specifies token for out-of-vocabulary words
    # num_words=vocab_size limits vocabulary to most frequent words
    tokenizer = Tokenizer(oov_token='<OOV>', num_words=vocab_size)
    # Fit tokenizer on lowercase text to build vocabulary
    # t.lower() converts each text to lowercase for case-insensitive tokenization
    tokenizer.fit_on_texts([t.lower() for t in texts])
    
    # Adjust vocab_size to the actual number of words found if it's less than the limit
    # word_index is a dictionary mapping words to indices
    # Add 1 because indices start at 1 (0 is reserved for padding)
    actual_vocab_size = len(tokenizer.word_index) + 1
    # If vocab_size limit was specified, use the minimum of limit and actual size
    if vocab_size is not None:
         actual_vocab_size = min(vocab_size, actual_vocab_size)
    # Print the final vocabulary size that will be used
    print(f"Actual vocabulary size: {actual_vocab_size}")

    # Build sequences
    # Print status message for sequence building
    print("Building sequences...")
    # Initialize empty list to store all sequences
    sequences = []
    # Iterate through each line of text
    for line in texts:
        # Convert text line to sequence of token indices
        # texts_to_sequences returns list of sequences, [0] gets the first one
        tokens = tokenizer.texts_to_sequences([line.lower()])[0]
        # Create n-gram sequences
        # Generate all possible subsequences from this line
        for i in range(1, len(tokens)):
            # Extract subsequence from start to current position (inclusive)
            seq = tokens[:i+1]
            # Check if sequence length is within our limit
            if len(seq) <= seq_length:
                # Add sequence as-is if it's not too long
                sequences.append(seq)
            else:
                # Sliding window approach
                # If sequence exceeds limit, take only the last seq_length tokens
                sequences.append(seq[-seq_length:])

    # Print total number of sequences generated
    print(f"Total raw sequences generated: {len(sequences)}")

    # Set maximum sequence length
    max_len = seq_length
    # Initialize lists for input (X) and target (y) data
    X = []
    y = []
    # Process each sequence to create input-output pairs
    for seq in sequences:
        # Pre-pad sequences shorter than max_len
        # If sequence is already max_len, use as-is
        # Otherwise, pad with zeros at the beginning
        # [0] * (max_len - len(seq)) creates padding, + seq appends the sequence
        padded_seq = seq if len(seq) == max_len else ([0] * (max_len - len(seq)) + seq)
        # Input X is all tokens except the last one (context)
        X.append(padded_seq[:-1]) # All but the last token
        # Target y is the last token (word to predict)
        y.append(padded_seq[-1])  # The last token

    # Convert lists to numpy arrays for efficient computation
    X = np.array(X)
    y = np.array(y)
    
    # Check if any sequences were created
    if len(X) == 0:
        # Print error and exit if no sequences generated
        print("Error: No sequences were created. Check seq_length and data file.")
        return

    # --- Data Splitting ---
    # Print status message for data splitting
    print("Splitting data...")
    # First, split into (train + val) and (test)
    # Separate out test set first for final evaluation
    # test_size=test_split determines fraction for testing
    # random_state=42 ensures reproducible splits
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_split, random_state=42
        # --- FIX: Removed stratify=y ---
        # Stratification removed because it's not suitable for next-word prediction task
    )
    
    # Calculate adjusted validation split size
    # Need to adjust validation split because we already removed test set
    # Check for edge case where test_split is 1.0 (would cause division by zero)
    if (1.0 - test_split) == 0:
         # Print error and exit if invalid split ratio
         print("Error: test_split cannot be 1.0")
         return
    # Adjust validation size relative to remaining data after test split
    # Example: if test=0.1 and val=0.1, then val_adjusted = 0.1/(1-0.1) = 0.111
    val_size_adjusted = val_split / (1.0 - test_split)
    
    # Second, split (train + val) into (train) and (val)
    # Split the remaining data into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_size_adjusted, random_state=42
        # --- FIX: Removed stratify=y ---
        # Stratification removed for consistency
    )
    
    # Print summary of data split sizes
    print(f"Total sequences: {len(X)}")
    print(f"Training sequences: {len(X_train)}")
    print(f"Validation sequences: {len(X_val)}")
    print(f"Test sequences: {len(X_test)}")

    # --- Save Data ---
    # Print status message for saving
    print(f"Saving artifacts to {out_dir}...")
    # Save tokenizer object using joblib for later use during inference
    joblib.dump(tokenizer, os.path.join(out_dir, 'tokenizer.joblib'))
    # Save training input data as numpy array
    np.save(os.path.join(out_dir, 'X_train.npy'), X_train)
    # Save training target data as numpy array
    np.save(os.path.join(out_dir, 'y_train.npy'), y_train)
    # Save validation input data as numpy array
    np.save(os.path.join(out_dir, 'X_val.npy'), X_val)
    # Save validation target data as numpy array
    np.save(os.path.join(out_dir, 'y_val.npy'), y_val)
    # Save test input data as numpy array
    np.save(os.path.join(out_dir, 'X_test.npy'), X_test)
    # Save test target data as numpy array
    np.save(os.path.join(out_dir, 'y_test.npy'), y_test)
    
    # --- Save Config ---
    # Create configuration dictionary with important parameters
    config = {
        'seq_length': seq_length,  # Store sequence length for model building
        'vocab_size': actual_vocab_size  # Store vocabulary size for model building
    }
    # Open config file for writing
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        # Save configuration as JSON with indentation for readability
        json.dump(config, f)
        
    # Print completion message
    print("--- Preprocessing Complete ---")


# Configuration constants for preprocessing
# DATA_FILE_PATH: Path to the Shakespeare text data CSV file
DATA_FILE_PATH = 'Shakespeare_data.csv'
# OUTPUT_DIRECTORY: Directory where processed data will be saved
OUTPUT_DIRECTORY = 'model_store'
# SEQUENCE_LENGTH: Total length of sequences including target word
# Example: 6 means 5 words of context + 1 target word to predict
SEQUENCE_LENGTH = 6    # The *total* length (5 words context + 1 word target)
# VOCABULARY_SIZE: Maximum number of unique words to include in vocabulary
# 10000 means only the 10000 most frequent words will be used
# Use 0 or None for no limit (include all words)
VOCABULARY_SIZE = 10000  # Use 0 for no limit
# TEST_SPLIT_RATIO: Fraction of data to reserve for final testing
TEST_SPLIT_RATIO = 0.1   # 10% for testing
# VAL_SPLIT_RATIO: Fraction of data to use for validation during training
VAL_SPLIT_RATIO = 0.1    # 10% for validation (of the original 100%)
# -------------------------------------------

# Execute the preprocessing pipeline with specified parameters
# This function call processes the raw data and saves all necessary files
build_and_save(
    data_path=DATA_FILE_PATH,  # Input data file
    out_dir=OUTPUT_DIRECTORY,  # Output directory
    seq_length=SEQUENCE_LENGTH,  # Sequence length parameter
    vocab_size=VOCABULARY_SIZE,  # Vocabulary size limit
    test_split=TEST_SPLIT_RATIO,  # Test set proportion
    val_split=VAL_SPLIT_RATIO  # Validation set proportion
)