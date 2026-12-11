"""Mesin terjemah Seq2Seq LSTM (Encoder-Decoder) EN<->ID."""
import os, re, json
import numpy as np
import tensorflow as tf
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from tensorflow.keras import layers, models
from dataset import PAIRS

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
EMB, UNITS, MAXLEN = 128, 256, 30
PAD, UNK, SOS, EOS = 0, 1, 2, 3


def tokenize(text):
    return re.findall(r"[\w']+", text.lower())


def make_vocab(sentences, special):
    words = sorted({w for s in sentences for w in tokenize(s)})
    w2i = {t: i for i, t in enumerate(special)}
    for w in words:
        w2i[w] = len(w2i)
    return w2i


def build(src_v, tgt_v):
    enc_in = layers.Input((None,))
    _, h, c = layers.LSTM(UNITS, return_state=True)(layers.Embedding(src_v, EMB, mask_zero=True)(enc_in))
    dec_in = layers.Input((None,))
    d_emb = layers.Embedding(tgt_v, EMB, mask_zero=True)
    d_lstm = layers.LSTM(UNITS, return_sequences=True, return_state=True)
    dense = layers.Dense(tgt_v, activation="softmax")
    seq, _, _ = d_lstm(d_emb(dec_in), initial_state=[h, c])
    train = models.Model([enc_in, dec_in], dense(seq))
    enc = models.Model(enc_in, [h, c])
    sh, sc, t_in = layers.Input((UNITS,)), layers.Input((UNITS,)), layers.Input((None,))
    o, h2, c2 = d_lstm(d_emb(t_in), initial_state=[sh, sc])
    dec = models.Model([t_in, sh, sc], [dense(o), h2, c2])
    return train, enc, dec


class Translator:
    def __init__(self):
        self.cache = {}

    @staticmethod
    def path(d):
        return os.path.join(DIR, d)

    def ready(self, d):
        return os.path.exists(self.path(d) + ".weights.h5")

    def train(self, d, epochs=150, log=print):
        src_i, tgt_i = (0, 1) if d == "en-id" else (1, 0)
        src = [p[src_i] for p in PAIRS]; tgt = [p[tgt_i] for p in PAIRS]
        sv = make_vocab(src, ["<pad>", "<unk>"]); tv = make_vocab(tgt, ["<pad>", "<unk>", "<s>", "</s>"])
        X = np.zeros((len(src), MAXLEN)); Din = np.zeros((len(src), MAXLEN)); Y = np.zeros((len(src), MAXLEN))
        for n, (s, t) in enumerate(zip(src, tgt)):
            a = [sv[w] for w in tokenize(s)][:MAXLEN]; b = [tv[w] for w in tokenize(t)][:MAXLEN - 1]
            X[n, :len(a)] = a
            Din[n, :len(b) + 1] = [SOS] + b
            Y[n, :len(b) + 1] = b + [EOS]
        train, _, _ = build(len(sv), len(tv))
        train.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
        h = train.fit([X, Din], Y, batch_size=16, epochs=epochs, verbose=0)
        os.makedirs(DIR, exist_ok=True)
        train.save_weights(self.path(d) + ".weights.h5")
        json.dump({"sv": sv, "tv": tv}, open(self.path(d) + ".json", "w"))
        log(f"{d}: loss={h.history['loss'][-1]:.4f} acc={h.history['accuracy'][-1]:.3f}")
        return h.history

    def load(self, d):
        if d not in self.cache:
            v = json.load(open(self.path(d) + ".json"))
            train, enc, dec = build(len(v["sv"]), len(v["tv"]))
            train.load_weights(self.path(d) + ".weights.h5")
            self.cache[d] = (enc, dec, v["sv"], {i: w for w, i in v["tv"].items()})
        return self.cache[d]

    def translate(self, text, d):
        enc, dec, sv, i2w = self.load(d)
        toks = tokenize(text)[:MAXLEN]
        if not toks:
            return ""
        ids = [sv.get(w, UNK) for w in toks]
        oov = [w for w, i in zip(toks, ids) if i == UNK]
        h, c = enc(np.array([ids]), training=False)
        cur, out = SOS, []
        for _ in range(MAXLEN):
            p, h, c = dec([tf.constant([[cur]]), h, c], training=False)
            cur = int(np.argmax(p[0, -1]))
            if cur == EOS:
                break
            out.append((oov.pop(0) if oov else "") if cur == UNK else i2w.get(cur, ""))
        res = " ".join(w for w in out if w)
        res = res[:1].upper() + res[1:]
        end = text.strip()[-1:]
        return res + (end if end in ".?!" else "")
