# backend/db.py
import sqlalchemy as sa
from sqlalchemy.orm import sessionmaker, declarative_base
import datetime
import json
import os

Base = declarative_base()

class DB:
    def __init__(self, session):
        self.session = session

    def get_recent_conversation(self, user_id, limit=10):
        # Get recent messages for user
        user_msgs = self.session.query(UserMessage).filter(UserMessage.user_id == user_id).order_by(UserMessage.ts.desc()).limit(limit).all()
        bot_msgs = self.session.query(BotMessage).filter(BotMessage.user_id == user_id).order_by(BotMessage.ts.desc()).limit(limit).all()
        # Combine and sort by ts
        all_msgs = []
        for m in user_msgs:
            all_msgs.append({"from": "user", "text": m.text, "ts": m.ts})
        for m in bot_msgs:
            all_msgs.append({"from": "bot", "text": m.text, "ts": m.ts})
        all_msgs.sort(key=lambda x: x["ts"], reverse=True)
        return all_msgs[:limit]

    def save_message(self, user_id, text, from_user=True):
        if from_user:
            msg = UserMessage(user_id=user_id, text=text)
        else:
            msg = BotMessage(user_id=user_id, text=text)
        self.session.add(msg)
        self.session.commit()

    def get_profile(self, user_id):
        # Mock profile, in real app store in DB
        return {"user_id": user_id, "feedback_scores": []}

    def save_profile(self, user_id, profile):
        # Mock save
        pass

class UserMessage(Base):
    __tablename__ = "user_messages"
    id = sa.Column(sa.Integer, primary_key=True)
    user_id = sa.Column(sa.String, index=True)
    text = sa.Column(sa.Text)
    ts = sa.Column(sa.DateTime, default=datetime.datetime.utcnow)

class BotMessage(Base):
    __tablename__ = "bot_messages"
    id = sa.Column(sa.Integer, primary_key=True)
    user_id = sa.Column(sa.String, index=True)
    text = sa.Column(sa.Text)
    ts = sa.Column(sa.DateTime, default=datetime.datetime.utcnow)

class UserProfile(Base):
    _tablename_ = "profiles"
    user_id = sa.Column(sa.String, primary_key=True)
    data = sa.Column(sa.Text)  # store json

class Feedback(Base):
    _tablename_ = "feedback"
    id = sa.Column(sa.Integer, primary_key=True)
    user_id = sa.Column(sa.String)
    rating = sa.Column(sa.Integer)
    comment = sa.Column(sa.Text)

class DB:
    def __init__(self, url="sqlite:///./chatbot.db"):
        self.engine = sa.create_engine(url, connect_args={"check_same_thread": False})
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def log_user_message(self, user_id, text):
        s = self.Session()
        msg = UserMessage(user_id=user_id, text=text)
        s.add(msg)
        s.commit()
        s.close()

    def log_bot_message(self, user_id, text):
        s = self.Session()
        msg = BotMessage(user_id=user_id, text=text)
        s.add(msg)
        s.commit()
        s.close()

    def save_profile(self, user_id, data: dict):
        s = self.Session()
        p = s.query(UserProfile).get(user_id)
        if not p:
            p = UserProfile(user_id=user_id, data=json.dumps(data))
            s.add(p)
        else:
            p.data = json.dumps(data)
        s.commit()
        s.close()

    def get_profile(self, user_id):
        s = self.Session()
        p = s.query(UserProfile).get(user_id)
        s.close()
        if p: return json.loads(p.data)
        return {}

    def save_feedback(self, user_id, rating, comment=None):
        s = self.Session()
        f = Feedback(user_id=user_id, rating=rating, comment=comment)
        s.add(f)
        s.commit()
        s.close()

    # quick method to fetch last messages for context
    def get_recent_conversation(self, user_id, limit=6):
        s = self.Session()
        msgs = s.query(UserMessage).filter_by(user_id=user_id).order_by(UserMessage.ts.desc()).limit(limit).all()
        bots = s.query(BotMessage).filter_by(user_id=user_id).order_by(BotMessage.ts.desc()).limit(limit).all()
        s.close()
        # return as alternating simple combined list (most recent last)
        combined = []
        for m in reversed(msgs):
            combined.append({"from":"user","text":m.text,"ts":m.ts.isoformat()})
        for b in reversed(bots):
            combined.append({"from":"bot","text":b.text,"ts":b.ts.isoformat()})
        return combined