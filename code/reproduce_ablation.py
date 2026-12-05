"""
Recomputes the attention-ablation results of the paper from the stored per-image predictions.

    python3 code/reproduce_ablation.py          (run from the repository root; needs only numpy)

For every run in results/predictions/ it prints accuracy and macro-averaged precision, recall and
F1-score on the full test set (20,118 images) and on the test set without the images that have an
exact or a zero-Hamming-distance duplicate in the training or validation set
(data/duplicates/). It then compares pairs of runs with McNemar's exact test and with paired
bootstrap 95% confidence intervals (1,000 resamples, seed 12345).
"""
import csv, glob, math, os
import numpy as np

PRED = sorted(glob.glob('results/predictions/*_test_predictions.csv'))
runs = {os.path.basename(f).replace('_test_predictions.csv', ''): f for f in PRED}

def load(f):
    rows = list(csv.DictReader(open(f, encoding='utf-8')))
    return [r['image'] for r in rows], [r['true'] for r in rows], [r['pred'] for r in rows]

images, y_true, _ = load(next(iter(runs.values())))
classes = sorted(set(y_true)); idx = {c: i for i, c in enumerate(classes)}
YT = np.array([idx[c] for c in y_true])
P = {}
for name, f in runs.items():
    im, yt, yp = load(f)
    assert im == images and yt == y_true, name
    P[name] = np.array([idx.get(c, -1) for c in yp])

def macro(t, p):
    pr, rc, f1 = [], [], []
    for c in np.unique(t):
        tp = np.sum((t == c) & (p == c)); fp = np.sum((t != c) & (p == c)); fn = np.sum((t == c) & (p != c))
        a = tp / (tp + fp) if tp + fp else 0.0; b = tp / (tp + fn)
        pr.append(a); rc.append(b); f1.append(2 * a * b / (a + b) if a + b else 0.0)
    return 100 * np.mean(pr), 100 * np.mean(rc), 100 * np.mean(f1)

def row(t, p): return (100 * np.mean(t == p),) + macro(t, p)

def read_list(f): return {l.strip() for l in open(f, encoding='utf-8') if l.strip()}
dup = {'exact': read_list('data/duplicates/test_exact_duplicates.txt'),
       'phash0': read_list('data/duplicates/test_phash0_duplicates.txt')}
masks = {k: np.array([im not in v for im in images]) for k, v in dup.items()}

print('Test images: %d | exact duplicates removed: %d | zero-distance duplicates removed: %d'
      % (len(images), len(dup['exact']), len(dup['phash0'])))
print('\n%-20s %7s %7s %7s %7s | %9s %9s | %9s %9s' % ('run', 'acc', 'P', 'R', 'F1', 'acc_ex', 'F1_ex', 'acc_ph0', 'F1_ph0'))
for name in runs:
    a, p, r, f = row(YT, P[name])
    ae, _, _, fe = row(YT[masks['exact']], P[name][masks['exact']])
    ah, _, _, fh = row(YT[masks['phash0']], P[name][masks['phash0']])
    print('%-20s %7.2f %7.2f %7.2f %7.2f | %9.2f %9.2f | %9.2f %9.2f' % (name, a, p, r, f, ae, fe, ah, fh))

def mcnemar(a, b):
    ca, cb = P[a] == YT, P[b] == YT
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb)); n = n01 + n10; k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return n01, n10, p

def bootstrap(a, b, B=1000, seed=12345):
    rng = np.random.default_rng(seed); N = len(YT); da, df = [], []
    for _ in range(B):
        i = rng.integers(0, N, N); t = YT[i]
        da.append(100 * (np.mean(P[a][i] == t) - np.mean(P[b][i] == t)))
        df.append(macro(t, P[a][i])[2] - macro(t, P[b][i])[2])
    q = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
    return q(da), q(df)

import re
def parts(n):                      # 'convnext_eca_s1' -> ('eca', '1'); 'convnext_se' -> ('se', '42')
    m = re.match(r'convnext_([a-z]+)(?:_s(\d+))?$', n); return m.group(1), m.group(2) or '42'
pairs = [(a, b) for a in runs for b in runs
         if parts(b)[0] == 'none' and parts(a)[0] != 'none' and parts(a)[1] == parts(b)[1]]
print('\nPaired comparisons with the no-attention model of the same seed')
for a, b in pairs:
    n01, n10, p = mcnemar(a, b); (al, ah), (fl, fh) = bootstrap(a, b)
    da = row(YT, P[a])[0] - row(YT, P[b])[0]; df = row(YT, P[a])[3] - row(YT, P[b])[3]
    print(f'{a} vs {b}: dAcc {da:+.2f} [{al:+.2f}, {ah:+.2f}]  dF1 {df:+.2f} [{fl:+.2f}, {fh:+.2f}]  '
          f'McNemar {n01}/{n10}, p = {p:.3f}')
