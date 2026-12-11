import argparse, csv, glob, json, math, os, statistics
ap=argparse.ArgumentParser(); ap.add_argument('--full_dir',required=True); args=ap.parse_args()
rows=[]
for p in sorted(glob.glob(os.path.join(args.full_dir,'per_part_rows_shard*.csv'))):
    with open(p,newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            try: r['iou']=float(r['iou'])
            except Exception: r['iou']=float('nan')
            rows.append(r)
if not rows: raise SystemExit('no rows')
def valid(v): return [x for x in v if not math.isnan(x)]
def mean(v):
    vv=valid(v); return sum(vv)/len(vv) if vv else float('nan')
def med(v):
    vv=valid(v); return statistics.median(vv) if vv else float('nan')
def has_spatial(r):
    s=(r.get('spatial_text') or '').strip().lower()
    return bool(s) and s not in ('null','none','nan')
def is_null(r): return not has_spatial(r)
def is_abs(r): return (r.get('spatial_type') or '').strip().lower()=='absolute'
def is_rel(r): return (r.get('spatial_type') or '').strip().lower()=='relative'
def combo100null(r): return (r.get('combo') or '').strip()=='1_0_0' and is_null(r)
def summarize(fn=lambda r: True):
    out=[]
    for mode in sorted(set(r['mode'] for r in rows)):
        vals=[r['iou'] for r in rows if r['mode']==mode and fn(r)]
        vv=valid(vals)
        out.append({'mode':mode,'n':len(vv),'mean_iou':mean(vals),'median_iou':med(vals)})
    return out
summary=summarize()
with open(os.path.join(args.full_dir,'merged_summary.csv'),'w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=['mode','n','mean_iou','median_iou']); w.writeheader(); w.writerows(summary)
with open(os.path.join(args.full_dir,'merged_summary.json'),'w',encoding='utf-8') as f: json.dump(summary,f,ensure_ascii=False,indent=2)
groups=[]
for gname,fn in [('spatial_present',has_spatial),('spatial_null',is_null),('absolute',is_abs),('relative',is_rel),('combo_1_0_0_null',combo100null)]:
    for item in summarize(fn): groups.append({'group':gname,**item})
with open(os.path.join(args.full_dir,'group_diagnostics.csv'),'w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=['group','mode','n','mean_iou','median_iou']); w.writeheader(); w.writerows(groups)
with open(os.path.join(args.full_dir,'group_diagnostics.json'),'w',encoding='utf-8') as f: json.dump(groups,f,ensure_ascii=False,indent=2)
print('summary')
for x in summary:
    if x['mode'] in ('parser_chain','spatial_zero','spatial_only','part_spatial','color_spatial','part_color_only','color_only','desc_only','desc_zero'):
        print(f"{x['mode']}={x['mean_iou']:.6f}")
