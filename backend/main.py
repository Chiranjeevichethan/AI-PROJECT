from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .db import DB, sessionmaker, sa
from .nlp import ChatEngine
from .recommender import Recommender
import os

app = FastAPI()

# Database setup
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./test.db")
engine = sa.create_engine(DATABASE_URL)
UserMessage.metadata.create_all(bind=engine)
BotMessage.metadata.create_all(bind=engine)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Initialize components
db_session = SessionLocal()
db = DB(db_session)
chat_engine = ChatEngine(db, openai_key=os.getenv("OPENAI_API_KEY"))
recommender = Recommender(db)

class ChatRequest(BaseModel):
    user_id: str
    message: str

class RecommendRequest(BaseModel):
    user_id: str
    preferences: dict

@app.post("/chat")
def chat(request: ChatRequest):
    try:
        response = chat_engine.chat(request.user_id, request.message)
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/recommend")
def recommend(request: RecommendRequest):
    try:
        recs = recommender.suggest(request.user_id, request.preferences)
        return {"recommendations": recs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/feedback")
def feedback(user_id: str, rating: int):
    try:
        recommender.update_from_feedback(user_id, rating)
        return {"status": "updated"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))