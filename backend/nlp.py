# backend/nlp.py
import os
import asyncio
import datetime
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from openai import OpenAI
from typing import List

class ChatEngine:
    def __init__(self, db, openai_key=None, model="openai"):
        self.db = db
        self.model_type = model
        self.openai_key = openai_key
        self.client = OpenAI(api_key=self.openai_key) if self.openai_key else None
        # small embedding model for RAG
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        # in-memory FAISS index (for demo). In prod persist this.
        self.dim = 384
        self.index = faiss.IndexFlatL2(self.dim)
        self.kb_texts = []
        # seed knowledge base with some sample travel tips
        self._seed_kb()

    def _seed_kb(self):
        examples = [
            "When visiting coastal cities, check tide times and local weather.",
            "Budget travel: use local buses, book hostels, try street food.",
            "Safety: keep digital copies of passports and use official taxis.",
            "Best time to visit hill stations is during shoulder seasons to avoid crowds."
        ]
        vecs = self.embedder.encode(examples)
        self.index.add(np.array(vecs).astype("float32"))
        self.kb_texts.extend(examples)

    async def generate_response(self, user_id: str, user_text: str, context_recs: List[dict], locale="en"):
        # 1) retrieve short context from DB
        convo = self.db.get_recent_conversation(user_id, limit=6)
        # 2) retrieval augmentation: find top-K KB notes
        qv = self.embedder.encode([user_text]).astype("float32")
        D, I = self.index.search(qv, k=3)
        retrieved = [self.kb_texts[i] for i in I[0] if i < len(self.kb_texts)]

        # 3) build prompt (prompt engineering)
        system_prompt = (
            "You are a helpful travel assistant. Provide personalized, concise suggestions. "
            "When giving recommendations include budget, transport options, rough durations, and a short reason. "
            "Adapt to user's preferences. If user asks for live info, mention possible delay or uncertainty."
        )
        # include recommendations in prompt as context
        rec_text = "\n".join([f"- {r.get('title')} ({r.get('type')}) budget:{r.get('budget', 'mid')}" for r in (context_recs or [])]) or "No recommendations available."

        user_history = "\n".join([f"[{m['from']}] {m['text']}" for m in convo]) + f"\n[user] {user_text}"

        prompt = f"{system_prompt}\n\nLive-recommendations:\n{rec_text}\n\nRetrieved-knowledge:\n" + "\n".join(retrieved) + "\n\nConversation:\n" + user_history + "\n\nProvide a short reply and 3 bullet suggestions."

        # 4) call LLM (OpenAI or local)
        if self.model_type == "openai" and self.client:
            resp = self.client.chat.completions.create(
                model="gpt-4o-mini" if False else "gpt-3.5-turbo",
                messages=[
                    {"role":"system","content":system_prompt},
                    {"role":"user","content":prompt}
                ],
                max_tokens=400
            )
            reply = resp.choices[0].message.content.strip()
        else:
            # fallback simple deterministic response (demo)
            reply = self.simple_reply(user_text, retrieved, context_recs)
        return reply

    def simple_reply(self, user_text, retrieved, recs):
        r = "Here are suggestions based on your message:\n"
        for i, rec in enumerate(recs[:3]):
            r += f"{i+1}. {rec.get('title')} — budget {rec.get('budget','mid')}, reason: {rec.get('reason','good match')}\n"
        if not recs:
            r += "I can suggest cities, hotels, or itineraries. Tell me your budget and interests."
        return r

    def chat(self, user_id, user_text):
        # Save user message
        self.db.save_message(user_id, user_text, from_user=True)
        # Get recommendations (mock for now)
        recs = []  # In real, get from recommender
        # Generate response
        reply = asyncio.run(self.generate_response(user_id, user_text, recs))
        # Save bot message
        self.db.save_message(user_id, reply, from_user=False)
        return reply

    # live updates e.g., weather alerts — here we mock or call a weather API
    async def fetch_live_updates_for_user(self, user_id):
        profile = self.db.get_profile(user_id)
        # get location from profile
        loc = profile.get("location", {"city":"San Francisco","lat":37.7749,"lon":-122.4194})
        # in prod, call OpenWeatherMap or other APIs
        # For demo return a sample structure
        return {"type":"weather","location": loc, "message":"No severe warnings. Temperature 18°C", "ts":datetime.datetime.utcnow().isoformat()}