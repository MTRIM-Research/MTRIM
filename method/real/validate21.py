import sys, os, time
from collections import Counter
from pathlib import Path
import cv2, torch, numpy as np
from vision21 import BASE, Extended, ORIG, save, sha, rd, raw, describe, box_region
from fit21 import data, provenance, boundary

def overlap(a, b):
    u = int(np.count_nonzero(a | b))
    k = int(np.count_nonzero(a & b))
    return k / u if u else None

def compare_mask(m, y, kept):
    assert m.shape == y.shape and kept in [1, 2]
    a = y == kept
    b = y == 3 - kept
    protect = int(np.count_nonzero(a & m))
    remove = int(np.count_nonzero(b & m))
    fra = protect / max(1, int(a.sum()))
    frb = remove / max(1, int(b.sum()))
    return dict(target_pixels=int(a.sum()), discard_pixels=int(b.sum()), retained_hidden=protect, discard_hidden=remove, target_ratio=fra, discard_ratio=frb, qualified=bool(a.any() and b.any() and (fra <= 0.02) and (frb >= 0.85)))

def classification(prob, m):
    (marks, meta) = describe(prob)
    masks = {}
    scores = {}
    for c in [1, 2]:
        test = marks.get(c, np.zeros((128, 128), np.uint8))
        mask = cv2.resize(test, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        masks[c] = mask
        iou = overlap(mask, m == c)
        scores[c] = dict(visible=bool((m == c).any()), detected=bool(mask.any()), iou=iou, matched=bool(iou is not None and iou >= 0.5), meta=meta[c])
    return (masks, scores)

def assess(p, y, name):
    (masks, parts) = classification(p, y)
    both = all((q['visible'] for q in parts.values()))
    detected = all((q['matched'] for q in parts.values()))
    checks = []
    for keep in (1, 2):
        (arr, meta) = box_region(p, (keep + 19, 22 - keep), y.shape)
        mask = np.zeros_like(y, dtype=bool) if arr is None else arr > 0
        checks.append(dict(keep=keep, reason=meta['reason'], **compare_mask(mask, y, keep)))
    return dict(name=str(name), both=both, detected=detected, classes=parts, check=checks)

def stats(rows):
    ious = [q['iou'] for r in rows for q in r['classes'].values() if q['visible']]
    valid = [r for r in rows if r['both']]
    invalid = [r for r in rows if not r['both']]
    actions = [q for r in valid for q in r['check']]
    return dict(n=len(rows), pairs=len(valid), localized=sum((r['detected'] for r in valid)), iou=np.mean(ious).item() if ious else None, negate=len(invalid), false_calls=sum((q['reason'] == 'active' for r in invalid for q in r['check'])), active=sum((q['reason'] == 'active' for q in actions)), qualified=sum((q['qualified'] for q in actions)), damage=sum((q['target_ratio'] > 0.02 for q in actions)), n_actions=len(actions))

def key(info):
    (r, s) = (info['real'], info['synth'])
    return (-r['damage'] - r['false_calls'] - s['false_calls'], r['qualified'], -s['damage'], s['qualified'], r['iou'], -info['epoch'])

def main():
    assert __debug__
    boundary('val')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    recipe = rd(BASE / 'recipe.json')
    fit = rd(BASE / 'fit.json')
    assert recipe['programs'] == provenance() and sha(BASE / 'recipe.json') == fit['config']
    obj = dict(fit=sha(BASE / 'fit.json'), script=sha(__file__), sources=sha(BASE / 'val_sources.json'), entries={}, start=time.time())
    picks = {}
    for c in ['front', 'wrist']:
        (x, y, names) = data('val', c)
        net = Extended(c)
        results = []
        for spec in fit['history'][c]['saved']:
            net.restore(BASE / spec['file'], spec['sha'])
            entries = [assess(net.classify_boxes(i), m, s) for (i, m, s) in zip(x, y, names)]
            r = stats([v for v in entries if v['name'].startswith('real-')])
            s = stats([v for v in entries if not v['name'].startswith('real-')])
            print(c, spec['epoch'], 'real', r['localized'], r['pairs'], round(r['iou'], 3), 'claims', r['qualified'], r['damage'], r['false_calls'], 'composite', s['qualified'], s['damage'], s['false_calls'], flush=True)
            results.append(dict(**spec, real=r, synth=s, measurements=entries))
        obj['entries'][c] = results
        pick = max(results, key=key)
        picks[c] = {k: v for (k, v) in pick.items() if k != 'measurements'}
    obj['finish'] = time.time()
    save(BASE / 'validation.json', obj)
    save(BASE / 'choice.json', dict(programs=provenance(), validator=sha(__file__), scores=sha(BASE / 'validation.json'), source=obj['sources'], baseline=ORIG, selection=picks, hardware_commands=0, action_intervention=False, classes=recipe['objects'], phrases=recipe['phrases']))
    print('selected', {c: p['epoch'] for (c, p) in picks.items()}, sha(BASE / 'choice.json'))
if __name__ == '__main__':
    main()
