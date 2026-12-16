# Email Spam Detection using Machine Learning

## About the Project
This project is a Machine Learning-based Email and SMS Spam Detection system. It identifies whether a given message is Spam or Not Spam.

The model is trained using the SMS Spam Collection dataset and uses Natural Language Processing (NLP) techniques for text classification.

## Features
- Detects spam and genuine messages.
- Simple and user-friendly web interface.
- Displays prediction confidence.
- Uses a trained Machine Learning model.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib
- NLP

## Machine Learning Model
The project uses a text classification pipeline to process messages and predict whether they are spam or not spam.

**Model Accuracy: 97.04%**

## Project Structure
- `app.py` – Streamlit web application
- `train_model.py` – Model training code
- `data/` – Dataset files
- `model/` – Saved trained model
- `requirements.txt` – Project dependencies

## How to Run the Project

1. Install the required libraries:

   `pip install -r requirements.txt`

2. Run the application:

   `streamlit run app.py`

3. Enter a message and click Check Message.

## GitHub Repository
https://github.com/gauri-dwivedi/email-spam-detection

## Note
This project is developed for educational purposes. Predictions are based on machine learning and may not always be correct.