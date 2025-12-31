# Shakespeare Next-Word Suggestion (LSTM)

A Deep Learning application that predicts the next word in a sequence using an LSTM (Long Short-Term Memory) neural network trained on Shakespeare's works. This project features a complete pipeline from data preprocessing and model training to an interactive web interface built with Streamlit.

## 🚀 Features

-   **Next-Word Prediction**: Suggests the most likely next words based on your input.
-   **Interactive Web UI**: Built with Streamlit for real-time interaction.
-   **Customizable Parameters**: Adjust sequence length, temperature (randomness), and top-k suggestions on the fly.
-   **LSTM Architecture**: Uses a robust LSTM model with Embeddings and Dropout for regularization.
-   **Training Visualizations**: Automatically generates plots for loss and accuracy during training.

## 🛠️ Tech Stack

-   **Python 3.x**
-   **TensorFlow / Keras**: For building and training the LSTM model.
-   **Streamlit**: For the web application interface.
-   **NumPy & Pandas**: For efficient data manipulation.
-   **Scikit-learn**: For splitting data into training, validation, and testing sets.
-   **Matplotlib**: For plotting training history.
-   **Joblib**: For object serialization (saving/loading tokenizers).

## 📂 Project Structure

```
.
├── app.py                  # Streamlit web application entry point
├── Train_LSTM.py           # Script to build and train the LSTM model
├── data_preprocess.py      # Script to clean, tokenize, and split the data
├── Shakespeare_data.csv    # Input dataset (required)
├── model_store/            # Directory for processed data and model artifacts
│   ├── final_model.h5      # The best saved Keras model
│   ├── tokenizer.joblib    # Saved tokenizer object
│   ├── config.json         # Model configuration parameters
│   ├── model_loss_plot.png # Training loss visualization
│   └── ...                 # Processed NumPy arrays (.npy)
└── README.md               # Project documentation
```

## ⚙️ Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Install dependencies**:
    You can install the required packages using pip:
    ```bash
    pip install tensorflow streamlit pandas numpy scikit-learn matplotlib joblib
    ```

3.  **Prepare the Dataset**:
    Ensure you have the `Shakespeare_data.csv` file in the root directory. If you are using a different dataset, ensure it follows the expected format or modify `data_preprocess.py` accordingly.

## 🏃‍♂️ Usage Guide

The project is designed to be run in a specific order: Preprocess -> Train -> Run App.

### 1. Data Preprocessing

First, process the raw text data into sequences suitable for the LSTM model.

```bash
python data_preprocess.py
```
*   This reads `Shakespeare_data.csv`.
*   Tokenizes the text and builds sequences.
*   Splits data into Training, Validation, and Test sets.
*   Saves all artifacts to the `model_store/` directory.

### 2. Model Training

Train the LSTM model on the processed data.

```bash
python Train_LSTM.py
```
*   Loads data from `model_store/`.
*   Builds and compiles the LSTM model.
*   Trains the model (default: 50 epochs, with Early Stopping).
*   Saves the best model to `model_store/final_model.h5`.
*   Saves training plots (Loss & Accuracy) to `model_store/`.

### 3. Running the Application

Launch the Streamlit web interface to interact with your trained model.

```bash
streamlit run app.py
```
*   This will open a new tab in your web browser.
*   Type a phrase in the input box.
*   The model will predict the next likely words.
*   Use the sidebar to adjust:
    *   **Sequence Length**: How much context the model looks at.
    *   **Top K**: Number of suggestions to display.
    *   **Temperature**: Controls the "creativity" of the model (higher = more random).

## 🧠 Model details

The model architecture consists of:
1.  **Embedding Layer**: Converts word indices into dense vectors.
2.  **Dropout**: Prevents overfitting.
3.  **LSTM Layer**: Captures temporal dependencies in the text.
4.  **Dense Layer**: Output layer with Softmax activation to predict the probability of the next word.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1.  Fork the project
2.  Create your feature branch (`git checkout -b feature/AmazingFeature`)
3.  Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4.  Push to the branch (`git push origin feature/AmazingFeature`)
5.  Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
