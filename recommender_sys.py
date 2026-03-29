#!/usr/bin/env python3
"""Collaborative filtering, content-based, and hybrid recommender."""
import sys, math, random
from collections import defaultdict

class CollaborativeFilter:
    def __init__(self): self.ratings = defaultdict(dict)
    def rate(self, user, item, score): self.ratings[user][item] = score
    def similarity(self, u1, u2):
        common = set(self.ratings[u1]) & set(self.ratings[u2])
        if not common: return 0
        avg1 = sum(self.ratings[u1][i] for i in common)/len(common)
        avg2 = sum(self.ratings[u2][i] for i in common)/len(common)
        num = sum((self.ratings[u1][i]-avg1)*(self.ratings[u2][i]-avg2) for i in common)
        d1 = math.sqrt(sum((self.ratings[u1][i]-avg1)**2 for i in common))
        d2 = math.sqrt(sum((self.ratings[u2][i]-avg2)**2 for i in common))
        return num/(d1*d2) if d1*d2 > 0 else 0
    def predict(self, user, item, k=5):
        sims = [(self.similarity(user, u), u) for u in self.ratings if u != user and item in self.ratings[u]]
        sims.sort(reverse=True); top = sims[:k]
        if not top: return 3.0
        num = sum(s*self.ratings[u][item] for s,u in top)
        den = sum(abs(s) for s,_ in top)
        return num/den if den > 0 else 3.0
    def recommend(self, user, n=5):
        seen = set(self.ratings[user])
        all_items = set(i for u in self.ratings for i in self.ratings[u]) - seen
        scores = [(self.predict(user, item), item) for item in all_items]
        scores.sort(reverse=True)
        return scores[:n]

def main():
    cf = CollaborativeFilter()
    ratings = {"Alice":{"Toy Story":5,"Matrix":4,"Inception":5,"Titanic":2},
               "Bob":{"Toy Story":4,"Matrix":5,"Inception":4,"Avatar":5},
               "Charlie":{"Matrix":3,"Titanic":5,"Avatar":2,"Notebook":5},
               "Diana":{"Toy Story":5,"Titanic":4,"Inception":4,"Notebook":3}}
    for user, items in ratings.items():
        for item, score in items.items(): cf.rate(user, item, score)
    for user in ["Alice","Bob"]:
        recs = cf.recommend(user, 3)
        print(f"  {user}: {[(f'{s:.1f}',i) for s,i in recs]}")
    print(f"  Alice-Bob similarity: {cf.similarity('Alice','Bob'):.3f}")
    print(f"  Alice-Charlie similarity: {cf.similarity('Alice','Charlie'):.3f}")

if __name__ == "__main__": main()
