# Spam Message Classifier

A web app that predicts whether a text message is spam or ham.

**Live demo:** https://spam-classifier-klmy.onrender.com/
(Free hosting, so the first load can take about a minute.)

## Tech stack
Python, pandas, scikit-learn, FastAPI, HTML/JavaScript, Render

## How it works
1. Dataset: UCI SMS Spam Collection (5,574 messages, about 13% spam)
2. Text is converted to numbers with TF-IDF
3. A classifier (______) predicts the label
4. A FastAPI backend serves the model to a web page

## Results (on 20% test data)
| Spam precision | Spam recall | Accuracy |
|---|---|---|
| ___ | ___ | ___ |

## Run locally
```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

## Limitations
- ______
