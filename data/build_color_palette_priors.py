#!/usr/bin/env python3
import argparse, json, glob, os, math
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

BINS = 8
EPS = 1e-8

def bin_to_rgb(idx, bins=BINS):
    r = idx // (bins*bins)
    g = (idx % (bins*bins)) // bins
    b = idx % bins
    return (np.array([r, g, b], dtype=np.float64) + 0.5) / bins

BIN_RGB = np.stack([bin_to_rgb(i) for i in range(BINS**3)], axis=0)

def normalize_hist(h):
    h = np.asarray(h, dtype=np.float64).clip(min=0)
    s = h.sum()
    return h / (s + EPS)

def hist_mean_cov(hist):
    hist = normalize_hist(hist)
    mean = (BIN_RGB * hist[:, None]).sum(axis=0)
    diff = BIN_RGB - mean[None, :]
    cov = (diff[:, :, None] * diff[:, None, :] * hist[:, None, None]).sum(axis=0)
    # Keep covariance usable for rendering even for near-delta colors.
    cov = cov + np.eye(3) * 1e-4
    return mean, cov

def render_gaussian(mean, cov, bins=BINS):
    mean = np.asarray(mean, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    cov = cov + np.eye(3) * 1e-5
    try:
        inv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(cov)
    diff = BIN_RGB - mean[None, :]
    md2 = np.einsum('bi,ij,bj->b', diff, inv, diff)
    vals = np.exp(-0.5 * np.clip(md2, 0, 80))
    return normalize_hist(vals)

def top_bins(hist, k=8):
    hist = normalize_hist(hist)
    ids = np.argsort(hist)[::-1][:k]
    out = []
    for i in ids:
        if hist[i] <= 0:
            continue
        out.append({"bin": int(i), "weight": float(hist[i]), "rgb_center": [round(float(x), 4) for x in BIN_RGB[i]]})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.labels, '*.npz')))
    sums = defaultdict(lambda: np.zeros(BINS**3, dtype=np.float64))
    counts = Counter()
    sample_values = defaultdict(list)
    for p in paths:
        d = np.load(p, allow_pickle=True)
        hists = d['color_labels'].astype(np.float64)
        descs = d['color_descs'].astype(str)
        for h, desc in zip(hists, descs):
            h = normalize_hist(h)
            sums[desc] += h
            counts[desc] += 1
            if len(sample_values[desc]) < 8:
                sample_values[desc].append(Path(p).name)
    labels = sorted(counts.keys(), key=lambda x: (-counts[x], x))
    proto = {}
    gauss = {}
    stats = {}
    for lab in labels:
        h = normalize_hist(sums[lab] / max(1, counts[lab]))
        mean, cov = hist_mean_cov(h)
        gh = render_gaussian(mean, cov)
        proto[lab] = h.astype(np.float32)
        gauss[lab] = gh.astype(np.float32)
        stats[lab] = {
            'count': int(counts[lab]),
            'mean_rgb': [round(float(x), 6) for x in mean],
            'covariance': [[round(float(x), 8) for x in row] for row in cov],
            'effective_bins': float(1.0 / max(EPS, float((h*h).sum()))),
            'top_bins': top_bins(h, 8),
            'sample_label_files': sample_values[lab],
        }
    vocab = {
        'histogram_spec': {'bins_per_channel': BINS, 'num_bins': BINS**3, 'bin_order': 'r*64+g*8+b', 'rgb_range': [0.0, 1.0]},
        'num_labels': len(labels),
        'total_instances': int(sum(counts.values())),
        'labels': [{'label': lab, 'count': int(counts[lab])} for lab in labels],
    }
    with open(out/'color_desc_vocab.json', 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    with open(out/'color_palette_stats.json', 'w', encoding='utf-8') as f:
        json.dump({'labels': stats}, f, ensure_ascii=False, indent=2)
    np.savez_compressed(out/'color_palette_prototypes.npz', labels=np.array(labels), empirical=np.stack([proto[l] for l in labels]), gaussian=np.stack([gauss[l] for l in labels]))
    print(json.dumps({'out': str(out), 'num_labels': len(labels), 'total_instances': int(sum(counts.values())), 'top10': vocab['labels'][:10]}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
