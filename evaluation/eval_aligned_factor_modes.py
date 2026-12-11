from __future__ import annotations
# v5.5 nomask eval variant: spatial zero/null uses type_id=2 (none), not 0 (absolute).
import argparse, csv, json, os, random, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

ROOT = Path(os.environ.get('WORDPART_ROOT', Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from wordpart_paths import D3COMPAT_ROOT, ensure_project_paths
ensure_project_paths()
from app.segment._data import prep_points_val3d
from model.network import PromptPart3DNetwork

def norm_state(s):
    if isinstance(s, dict):
        s = s.get('model_state_dict', s.get('state_dict', s))
    if all(k.startswith('module.') for k in s):
        s = {k[7:]: v for k, v in s.items()}
    return s

def load_model(ckpt, fusion_mode, device):
    m = PromptPart3DNetwork(args=SimpleNamespace(fusion_mode=fusion_mode))
    missing, unexpected = m.load_state_dict(norm_state(torch.load(ckpt, map_location='cpu', weights_only=False)), strict=False)
    print('loaded', ckpt, 'missing', len(missing), 'unexpected', len(unexpected), flush=True)
    if missing: print('missing_head', missing[:20], flush=True)
    if unexpected: print('unexpected_head', unexpected[:20], flush=True)
    return m.to(device).eval()

def masks_to_gt(mask):
    mb = mask.astype(bool)
    active = mb.sum(axis=0)
    gt = np.zeros(mask.shape[1], dtype=np.int64)
    for i in range(mask.shape[0]):
        gt[np.logical_and(mb[i], active == 1)] = i + 1
    return gt

def sample_path(sample):
    for cat in sorted(os.listdir(D3COMPAT_ROOT)):
        p = Path(D3COMPAT_ROOT) / cat / sample
        if p.exists():
            return cat, p
    raise FileNotFoundError(sample)

def load_sample(sample, feat_root):
    cat, base = sample_path(sample)
    pts = torch.load(base/'points.pt', map_location='cpu', weights_only=False).numpy()
    rgb = torch.load(base/'rgb.pt', map_location='cpu', weights_only=False).numpy()
    normal = torch.load(base/'normals.pt', map_location='cpu', weights_only=False).numpy()
    mask = torch.load(base/'mask2points.pt', map_location='cpu', weights_only=False).numpy()
    with open(base/'mask_labels.txt') as f:
        parts = [x.strip() for x in f if x.strip()]
    prompt = torch.load(Path(feat_root)/sample/'prompt_feat.pt', map_location='cpu', weights_only=False)
    gt = masks_to_gt(mask)
    data = prep_points_val3d(pts, rgb * 255.0, normal, gt.copy(), pts, torch.from_numpy(gt).long())
    data['xyz_visualization'] = torch.from_numpy(pts).float()
    return {'sample': sample, 'category': cat, 'parts': parts, 'gt_full': gt, 'point_data': data, 'prompt_feat': prompt}

def move_data(d, device):
    out = {}
    for k, v in d.items():
        if isinstance(v, torch.Tensor) and 'full' not in k and k != 'xyz_visualization':
            out[k] = v.to(device)
        else:
            out[k] = v
    return out

def zeros_like_slot(pf, key):
    return torch.zeros_like(pf[key][:, 0, :])

def build_data(obj, device, mode):
    d = move_data(dict(obj['point_data']), device)
    pf = obj['prompt_feat']
    n = pf['label_embeds'].shape[0]
    label = pf['label_embeds'][:, 0, :]
    color = pf['color_labels'][:, 0, :]
    desc = pf['desc_feats'][:, 0, :]
    pos = pf['pos_labels'][:, 0, :]
    if not all(k in pf for k in ('spatial_text_feats', 'spatial_has_mask', 'spatial_type_ids')):
        raise KeyError('v5 eval requires spatial_text_feats/spatial_has_mask/spatial_type_ids in prompt_feat.pt')
    spatial = pf['spatial_text_feats'][:, 0, :]
    spatial_mask = pf['spatial_has_mask'][:, 0]
    spatial_type = pf['spatial_type_ids'][:, 0]
    z_label = torch.zeros_like(label)
    z_color = torch.zeros_like(color)
    z_desc = torch.zeros_like(desc)
    z_pos = torch.zeros_like(pos)
    z_spatial = torch.zeros_like(spatial)
    z_mask = torch.zeros_like(spatial_mask)
    z_type = torch.full_like(spatial_type, 2)
    if mode in ('parser_chain', 'structured_desc_spatial'):
        use_label, use_color, use_desc = label, color, desc
        use_spatial, use_mask, use_type = spatial, spatial_mask, spatial_type
    elif mode == 'spatial_zero':
        use_label, use_color, use_desc = label, color, desc
        use_spatial, use_mask, use_type = z_spatial, z_mask, z_type
    elif mode == 'desc_zero':
        use_label, use_color, use_desc = label, color, z_desc
        use_spatial, use_mask, use_type = spatial, spatial_mask, spatial_type
    elif mode == 'desc_only':
        use_label, use_color, use_desc = z_label, z_color, desc
        use_spatial, use_mask, use_type = spatial, spatial_mask, spatial_type
    elif mode == 'desc_only_spatial_zero':
        use_label, use_color, use_desc = z_label, z_color, desc
        use_spatial, use_mask, use_type = z_spatial, z_mask, z_type
    elif mode == 'part_color_only':
        use_label, use_color, use_desc = label, color, z_desc
        use_spatial, use_mask, use_type = z_spatial, z_mask, z_type
    elif mode == 'part_only':
        use_label, use_color, use_desc = label, z_color, z_desc
        use_spatial, use_mask, use_type = z_spatial, z_mask, z_type
    elif mode == 'color_only':
        use_label, use_color, use_desc = z_label, color, z_desc
        use_spatial, use_mask, use_type = z_spatial, z_mask, z_type
    elif mode == 'spatial_only':
        use_label, use_color, use_desc = z_label, z_color, z_desc
        use_spatial, use_mask, use_type = spatial, spatial_mask, spatial_type
    elif mode == 'part_spatial':
        use_label, use_color, use_desc = label, z_color, z_desc
        use_spatial, use_mask, use_type = spatial, spatial_mask, spatial_type
    elif mode == 'color_spatial':
        use_label, use_color, use_desc = z_label, color, z_desc
        use_spatial, use_mask, use_type = spatial, spatial_mask, spatial_type
    else:
        raise ValueError(mode)
    d['label_embeds'] = use_label.to(device)
    d['pos_labels'] = z_pos.to(device)
    d['color_labels'] = use_color.to(device)
    d['desc_embeds'] = use_desc.to(device)
    d['spatial_text_feats'] = use_spatial.to(device)
    d['spatial_has_mask'] = use_mask.to(device)
    d['spatial_type_ids'] = use_type.to(device)
    d['mask_offset'] = torch.tensor([n], device=device, dtype=torch.long)
    if 'offset' not in d:
        d['offset'] = torch.tensor([d['coord'].shape[0]], device=device, dtype=torch.long)
    d['class_name'] = [obj['category']]
    return d

def predict(point_feat, query_feat, temp, xyz_sub, xyz_full, n_chunks):
    logits = point_feat @ query_feat.T
    zeros = torch.zeros(logits.shape[0], 1, device=logits.device, dtype=logits.dtype)
    prob = torch.softmax(torch.cat([zeros, logits], dim=1) * temp, dim=1)
    xyz_full = xyz_full.squeeze()
    chunk = xyz_full.shape[0] // n_chunks + 1
    idx = []
    for i in range(n_chunks):
        cur = xyz_full[chunk*i:chunk*(i+1)]
        if cur.numel() == 0:
            continue
        dist = torch.cdist(cur.to(logits.device), xyz_sub.to(logits.device))
        idx.append(torch.argmin(dist, dim=1))
    return prob[torch.cat(idx, dim=0)].argmax(dim=1).detach().cpu().numpy()

def ious(pred, gt, n):
    vals = []
    for pid in range(1, n+1):
        pm = pred == pid
        gm = gt == pid
        u = np.logical_or(pm, gm).sum()
        vals.append(float(np.logical_and(pm, gm).sum() / u) if u else float('nan'))
    return vals

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--fusion_mode', default='residual_color_desc_spatial')
    ap.add_argument('--feat_root', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--modes', default='parser_chain,spatial_zero,desc_only,desc_only_spatial_zero,desc_zero,part_color_only')
    ap.add_argument('--sample_shard', type=int, default=0)
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--max_samples', type=int, default=0)
    ap.add_argument('--seed', type=int, default=20260624)
    ap.add_argument('--n_chunks', type=int, default=10)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    samples = sorted([p.parent.name for p in Path(args.feat_root).glob('*/prompt_feat.pt')])
    if args.max_samples and args.max_samples > 0:
        rng = random.Random(args.seed)
        rng.shuffle(samples)
        samples = samples[:args.max_samples]
        samples = sorted(samples)
    samples = [s for i, s in enumerate(samples) if i % args.num_shards == args.sample_shard]
    (out/f'sample_list_shard{args.sample_shard}.txt').write_text('\n'.join(samples)+'\n', encoding='utf-8')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device', device, 'samples', len(samples), 'modes', modes, 'shard', args.sample_shard, '/', args.num_shards, flush=True)
    model = load_model(args.ckpt, args.fusion_mode, device)
    temp = float(torch.exp(model.ln_logit_scale.detach()).item())
    rows = []
    start = time.time()
    with torch.no_grad():
        for si, sample in enumerate(samples, 1):
            obj = load_sample(sample, args.feat_root)
            n = len(obj['parts'])
            for mode in modes:
                data = build_data(obj, device, mode)
                outm = model(data, use_fusion=True)
                pf, qf = outm[0], outm[1]
                pred = predict(pf, qf, temp, data['coord'], data['xyz_full'], args.n_chunks)
                vals = ious(pred, obj['gt_full'], n)
                for i, val in enumerate(vals):
                    meta = obj['prompt_feat']['meta'][i]
                    rows.append({
                        'mode': mode, 'sample': sample, 'category': obj['category'], 'part_idx': i,
                        'part': obj['parts'][i], 'combo': meta.get('combo'), 'slot_type': meta.get('slot_type'),
                        'spatial_text': meta.get('spatial_text', ''), 'spatial_type': meta.get('spatial_type', ''),
                        'iou': val,
                    })
            if si % 20 == 0:
                print('processed', si, '/', len(samples), 'rows', len(rows), 'elapsed', round(time.time()-start, 1), flush=True)
    if not rows:
        raise RuntimeError('no rows evaluated')
    with open(out/f'per_part_rows_shard{args.sample_shard}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    def mean(xs):
        xs = [x for x in xs if not np.isnan(x)]
        return float(np.mean(xs)) if xs else float('nan')
    summary = []
    for key in sorted(set((r['mode'], r['combo']) for r in rows)):
        group = [r for r in rows if (r['mode'], r['combo']) == key]
        vals = [float(r['iou']) for r in group]
        summary.append({'mode': key[0], 'combo': key[1], 'count': len(group), 'mean_iou': mean(vals), 'median_iou': float(np.nanmedian(vals))})
    for mode in sorted(set(r['mode'] for r in rows)):
        group = [r for r in rows if r['mode'] == mode]
        vals = [float(r['iou']) for r in group]
        summary.append({'mode': mode, 'combo': 'ALL', 'count': len(group), 'mean_iou': mean(vals), 'median_iou': float(np.nanmedian(vals))})
    with open(out/f'summary_shard{args.sample_shard}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    payload = {'elapsed_sec': round(time.time()-start, 2), 'summary': summary}
    (out/f'summary_shard{args.sample_shard}.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
