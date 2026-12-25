# 📩 Spam Message Classifier

A full-stack machine learning web app that predicts whether a text message is **spam** or **ham** (not spam).

**🔗 Live demo:** https://spam-classifier-klmy.onrender.com/
*(Free hosting, so the first load can take about a minute.)*

## Features
- Paste any message and get an instant prediction
- REST API built with FastAPI
- Simple web interface
- Deployed online on Render

## Tech Stack
| Layer | Tools |
|---|---|
| Data | Python, pandas |
| Machine learning | scikit-learn, joblib |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Render |

## Dataset
[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection): 5,574 messages (4,827 ham and 747 spam). Only about 13% are spam, so the classes are imbalanced.

## How It Works
1. The data is split into 80% training and 20% testing, keeping the same share of spam in both
2. TF-IDF converts each message into numbers
3. Logistic Regression with balanced class weights predicts the label
4. The trained pipeline is saved as `model.joblib`
5. FastAPI loads the model and serves predictions to the web page

## Results
Measured on 1,115 test messages:

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Ham | 0.99 | 0.99 | 0.99 |
| Spam | 0.93 | 0.94 | 0.94 |

**Overall accuracy: 0.98**

Switching from Naive Bayes to class-weighted Logistic Regression raised spam recall from about 0.72 to 0.94, at the cost of some precision.

## API
**POST** `/predict`

Request:
```json
{ "text": "Congratulations! You won a free prize. Call now to claim." }
```
Response:
```json
{ "label": "spam" }
```
Interactive documentation is available at `/docs`.

## Project Structure
```
spam-classifier/
├── app.py             # FastAPI backend
├── index.html         # Web page
├── train.py           # Trains and saves the model
├── explore.py         # First look at the data
├── model.joblib       # Trained model
└── requirements.txt   # Libraries needed to run the app
```

## Run Locally
```bash
git clone https://github.com/ksh-0037/spam-classifier.git
cd spam-classifier
pip install -r requirements.txt
uvicorn app:app --reload
```
Then open http://127.0.0.1:8000

### Retrain the model (optional)
1. Download the dataset and place `SMSSpamCollection` in a `data/` folder
2. Run:
```bash
pip install pandas
python train.py
```

## Limitations
- Trained on an older SMS dataset, so it may miss newer kinds of scams
- The training data is mainly English, so other languages and Hinglish may be misclassified
- It looks only at the message text, not the sender or link safety

## Future Improvements
- Show a confidence score with each prediction
- Add more recent and multilingual data
- Compare more models using cross-validation

## Author
**Kshitija Raskar**, [@ksh-0037](https://github.com/ksh-0037)
