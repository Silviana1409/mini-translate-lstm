"""Latih ulang model: python train.py"""
from translator import Translator
t = Translator()
for d in ("en-id", "id-en"):
    t.train(d)
