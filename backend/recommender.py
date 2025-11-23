# backend/recommender.py
from sentence_transformers import SentenceTransformer
import numpy as np
import random

class Recommender:
    def __init__(self, db):
        self.db = db
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        # sample catalog
        self.catalog = [
            {"id":"c1","title":"Budget Hostel in Lisbon","type":"accommodation","budget":"low","tags":["heritage","food"], "reason":"cheap central location"},
            {"id":"c2","title":"City Museum Tour","type":"activity","budget":"mid","tags":["heritage"], "reason":"guided tours available"},
            {"id":"c3","title":"Sunset Boat Ride","type":"activity","budget":"high","tags":["relaxation","adventure"], "reason":"popular scenic activity"},
            {"id":"c4","title":"Local Food Walking Tour","type":"activity","budget":"low","tags":["food","heritage"], "reason":"best way to try street foods"}
        ]
        self.embeds = self.model.encode([c["title"] + " " + " ".join(c["tags"]) for c in self.catalog])

    def suggest(self, user_id, preferences: dict):
        # simple filter by budget & interests, and return similarity
        budget = preferences.get("budget")
        interests = preferences.get("interests", [])
        # filter
        results = []
        for i, c in enumerate(self.catalog):
            score = 0
            if not budget or c["budget"] == budget:
                score += 1
            # tag match
            tag_matches = len(set(interests).intersection(set(c["tags"])))
            score += tag_matches
            # random small score for variety
            score += random.random()*0.5
            results.append((score, c))
        results.sort(key=lambda x: -x[0])
        recs = [r[1] for r in results[:5]]
        # add a 'reason' field if not present
        for r in recs:
            r.setdefault("reason", "Good fit for your interests")
        return recs

    def update_from_feedback(self, user_id, rating):
        # placeholder: you would update user profile or catalog weights here
        profile = self.db.get_profile(user_id)
        profile.setdefault("feedback_scores", []).append(rating)
        self.db.save_profile(user_id, profile)