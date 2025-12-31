# Import Streamlit library for creating web application interface
import streamlit as st
# Import joblib for loading serialized Python objects (tokenizer)
import joblib
# Import NumPy for numerical operations and array manipulations
import numpy as np
# Import TensorFlow for deep learning model operations
import tensorflow as tf
# Import pad_sequences for padding input sequences to uniform length
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Decorator to cache the loaded resources (model and tokenizer)
# This prevents reloading on every interaction, improving performance
@st.cache_resource
def load_model_and_tokenizer(model_dir='model_store'):
    """
    Load the trained LSTM model and tokenizer from disk.
    Args:
        model_dir: Directory path where model and tokenizer are stored
    Returns:
        Tuple of (model, tokenizer)
    """
    # Load the tokenizer object from joblib file
    # Tokenizer converts text words to numerical indices
    tokenizer = joblib.load(f'{model_dir}/tokenizer.joblib')
    # Load the trained Keras model from HDF5 file
    model = tf.keras.models.load_model(f'{model_dir}/final_model.h5')
    # Return both objects as a tuple
    return model, tokenizer


def suggest_next_words(model, tokenizer, text, top_k=5, seq_length=6, temperature=1.0, sample=False):
    """
    Generate next-word suggestions based on input text.
    Args:
        model: Trained LSTM model
        tokenizer: Fitted tokenizer for text-to-sequence conversion
        text: Input text string from user
        top_k: Number of top suggestions to return
        seq_length: Total sequence length (including target word)
        temperature: Controls randomness (lower = more conservative, higher = more random)
        sample: If True, sample stochastically; if False, return deterministic top-k
    Returns:
        List of tuples (word, probability)
    """
    # Convert input text to lowercase and split into individual words
    words = text.lower().split()
    # Convert words to numerical sequence using tokenizer
    # texts_to_sequences returns list of sequences, we take the first [0]
    sequence = tokenizer.texts_to_sequences([' '.join(words)])[0]
    # pad to seq_length-1
    # Take only the last (seq_length-1) tokens to match model's expected input length
    # This handles cases where input is longer than expected
    input_seq = sequence[-(seq_length-1):]
    # Pad sequence to ensure it has exactly (seq_length-1) length
    # Shorter sequences are padded with zeros at the beginning
    input_seq = pad_sequences([input_seq], maxlen=seq_length-1)
    # Get model predictions - returns probability distribution over all vocabulary
    # verbose=0 suppresses progress output
    # [0] extracts the first (and only) prediction from the batch
    preds = model.predict(input_seq, verbose=0)[0]

    # apply temperature
    # Temperature scaling adjusts the probability distribution
    if temperature != 1.0:
        # Take log of predictions (with small epsilon to avoid log(0))
        # Divide by temperature to scale the distribution
        preds = np.log(np.maximum(preds, 1e-20)) / float(temperature)
        # Convert back from log-space using exponential
        exp_preds = np.exp(preds)
        # Normalize to get valid probability distribution (sum to 1)
        preds = exp_preds / np.sum(exp_preds)

    # Create inverse mapping from token indices back to words
    # word_index maps word -> index, we invert to get index -> word
    inv_map = {v: k for k, v in tokenizer.word_index.items()}

    # Choose suggestion method based on sample parameter
    if sample:
        # sample top_k candidates according to probability distribution
        # Create array of all possible token indices
        choices = np.arange(len(preds))
        # Randomly sample indices according to probability distribution
        # replace=False ensures no duplicates
        # p=preds uses prediction probabilities for sampling
        chosen = np.random.choice(choices, size=min(top_k, len(choices)), replace=False, p=preds)
        # Convert indices to words and pair with their probabilities
        # Use .get() with '<OOV>' default for out-of-vocabulary words
        suggestions = [(inv_map.get(i, '<OOV>'), float(preds[i])) for i in chosen]
        # sort by probability descending for display
        # Sort suggestions by probability (highest first) for better user experience
        suggestions = sorted(suggestions, key=lambda x: x[1], reverse=True)
        return suggestions
    else:
        # Deterministic mode: return top_k highest probability words
        # argsort returns indices that would sort the array
        # [-top_k:] takes the last k indices (highest values)
        # [::-1] reverses to get descending order
        top_idx = np.argsort(preds)[-top_k:][::-1]
        # Convert indices to words and pair with probabilities
        suggestions = [(inv_map.get(i, '<OOV>'), float(preds[i])) for i in top_idx]
        return suggestions


def main():
    """
    Main function that runs the Streamlit application.
    Sets up UI and handles user interactions.
    """
    # Display the main title of the application
    st.title('Shakespeare Next-Word Suggestion (LSTM)')
    # Display descriptive text explaining the application's purpose
    st.write('Type a partial sentence and get next-word suggestions in real-time.')

    # Load the trained model and tokenizer using the cached function
    model, tokenizer = load_model_and_tokenizer()

    # Create sidebar controls for adjusting model parameters
    # Slider for sequence length - determines how much context the model considers
    # min_value=3: Minimum 3 words of context
    # max_value=12: Maximum 12 words of context
    # value=6: Default value of 6 words
    seq_length = st.sidebar.slider('Sequence length (including target)', min_value=3, max_value=12, value=6)
    # Slider for number of suggestions to show
    # User can choose between 1 and 10 suggestions
    top_k = st.sidebar.slider('Top K suggestions', min_value=1, max_value=10, value=5)
    # Slider for temperature parameter controlling randomness
    # Lower values (0.1) make output more focused and deterministic
    # Higher values (2.0) make output more random and creative
    # step=0.1 allows fine-grained control
    temperature = st.sidebar.slider('Temperature (controls randomness)', min_value=0.1, max_value=2.0, value=1.0, step=0.1)
    # Checkbox to toggle between stochastic sampling and deterministic top-k selection
    sample = st.sidebar.checkbox('Sample suggestions stochastically (vs deterministic top-k)')

    # Create text input field for user to enter partial sentence
    # empty string '' is the default/placeholder value
    user_input = st.text_input('Partial sentence', '')
    # Check if user has entered any non-whitespace text
    if user_input.strip():
        # Generate next-word suggestions based on user input and selected parameters
        suggestions = suggest_next_words(model, tokenizer, user_input, top_k=top_k, seq_length=seq_length, temperature=temperature, sample=sample)
        # Display header for suggestions section
        st.write('Suggestions:')
        # Iterate through each suggestion (word, probability pair)
        for w, p in suggestions:
            # Display word and its probability formatted to 4 decimal places
            st.write(f'{w} — {p:.4f}')


# Standard Python idiom to check if script is being run directly (not imported)
if __name__ == '__main__':
    # Call main function to start the application
    main()