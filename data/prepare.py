
import sysconfig, glob, hashlib, random, os, pickle
import numpy as np

random.seed(0)
OUT = 'data/processed'
os.makedirs(OUT, exist_ok=True)
MAX_BYTES = 5_000_000

root = sysconfig.get_paths()['stdlib']
paths = [p for p in glob.glob(root + '/**/*.py', recursive=True)
         if not any(x in p.lower() for x in ['test', 'site-packages', 'lib2to3', 'idle'])]

seen, files = set(), []
for p in sorted(paths):
    try:
        t = open(p, encoding='utf-8').read()
    except Exception:
        continue
    if not (500 <= len(t) <= 100_000): continue
    if not all(c == '\n' or c == '\t' or 32 <= ord(c) < 127 for c in t): continue
    h = hashlib.md5(t.encode()).hexdigest()
    if h in seen: continue
    seen.add(h); files.append((p, t))

random.shuffle(files)  # split PAR FICHIER
total, kept = 0, []
for p, t in files:
    if total + len(t) > MAX_BYTES: break
    kept.append((p, t)); total += len(t)

n = len(kept); a, b = int(.90 * n), int(.95 * n)
splits = {'train': kept[:a], 'val': kept[a:b], 'test': kept[b:]}

chars = sorted(set(''.join(t for _, t in kept)))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
pickle.dump({'vocab_size': len(chars), 'stoi': stoi, 'itos': itos},
            open(f'{OUT}/meta.pkl', 'wb'))

for name, fl in splits.items():
    text = '\n'.join(t for _, t in fl)
    np.array([stoi[c] for c in text], dtype=np.uint16).tofile(f'{OUT}/{name}.bin')
    open(f'{OUT}/{name}_files.txt', 'w').write('\n'.join(p for p, _ in fl))
    print(name, len(fl), 'fichiers', len(text), 'caracteres')
print('vocab', len(chars))
