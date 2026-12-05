
import math, pickle, numpy as np
from collections import defaultdict, Counter

class WBNgram:
    """N-gramme caractere, lissage Witten-Bell recursif."""
    def __init__(self, n, V):
        self.n, self.V = n, V
    def fit(self, t):
        self.c = defaultdict(Counter)
        self.tot = Counter()
        for i in range(len(t)):
            for k in range(self.n):
                if i - k < 0: break
                self.c[t[i-k:i]][t[i]] += 1
                self.tot[t[i-k:i]] += 1
    def prob(self, h, ch):
        h = h[-(self.n-1):] if self.n > 1 else ''
        p = 1 / self.V
        for k in range(len(h) + 1):
            ctx = h[len(h)-k:] if k else ''
            cnt = self.c.get(ctx)
            if not cnt: break
            T = len(cnt)
            p = (cnt[ch] + T * p) / (self.tot[ctx] + T)
        return p
    def loss(self, t):
        s = 0.0
        for i in range(len(t)):
            s -= math.log(self.prob(t[max(0, i-self.n+1):i], t[i]))
        return s / len(t)

def load_text(split, D='data/processed'):
    meta = pickle.load(open(f'{D}/meta.pkl', 'rb'))
    ids = np.fromfile(f'{D}/{split}.bin', dtype=np.uint16)
    return ''.join(meta['itos'][int(i)] for i in ids), meta['vocab_size']

if __name__ == '__main__':
    import csv
    train, V = load_text('train')
    test, _ = load_text('test')
    rows = []
    for n in [2, 3, 4]:
        m = WBNgram(n, V); m.fit(train)
        L = m.loss(test)
        rows.append((n, L, math.exp(L), L / math.log(2)))
        print(f'n={n}  loss={L:.4f}  ppl={math.exp(L):.3f}  bpc={L/math.log(2):.3f}')
    with open('outputs/logs/baseline_ngram.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['n', 'loss', 'ppl', 'bpc']); w.writerows(rows)
