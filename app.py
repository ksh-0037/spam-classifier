from fastapi.responses import FileResponse
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
model = joblib.load("model.joblib")


class Message(BaseModel):
    text: str


@app.post("/predict")
def predict(message: Message):
    label = model.predict([message.text])[0]
    return {"label": str(label)}

@app.get("/")
def home():
    return FileResponse("index.html")