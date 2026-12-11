#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import aiohttp
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from wordpart_paths import (
    COSMO3D_TRAIN_ROOT as TRAIN_ROOT,
    WORDPART_LABELS_ROOT as LABELS_ROOT,
    WORDPART_DESCRIPTIONS_FILE as DESC_FILE,
    WORDPART_RELATIVE_DESCRIPTIONS_FILE as REL_FILE,
    WORDPART_TRAIN_DATA_ROOT as TRAIN_DATA_ROOT,
    ensure_project_paths,
)
ensure_project_paths()

REQUIRED = ['points.pt', 'rgb.pt', 'normals.pt', 'mask2points.pt', 'mask_labels.txt']
DIM = 768
NUM_DESC = 6
SYSTEM = 'You extract explicit spatial words or phrases from English 3D part-segmentation sentences. Return only valid JSON. Do not explain.'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def load_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open(encoding='utf-8', errors='replace') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def clean_text(x):
    return re.sub(r'\s+', ' ', str(x or '').strip()).strip(' .,:;"\'')


def clean_lower(x):
    return re.sub(r'\s+', ' ', str(x or '').lower().replace('_', ' ')).strip(' .,:;"\'')



COLOR_WORDS = {
    'black','white','gray','grey','red','blue','green','yellow','orange','brown','pink','purple','olive','silver','gold','golden','dark','light','colored','colour','color','with'
}
BAD_SPATIAL_ONLY = {'in','on','at','of','the','a','an','part','component','section','portion','object','model'}


def parse_line_outputs(raw):
    body = re.sub(r'<think>.*?</think>', '', raw or '', flags=re.S).replace('<TAB>', '\t').replace('&lt;TAB&gt;', '\t').strip()
    body = re.sub(r'^```(?:text|tsv|json)?', '', body, flags=re.I).strip()
    body = re.sub(r'```$', '', body).strip()
    out = {}
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r'^(\d+)\s*(?:\t|:|\.|\)|-)\s*(.*)$', line)
        if not m:
            continue
        value = clean_text(m.group(2))
        if value.lower() in {'null','none','n/a','na',''}:
            value = ''
        out[int(m.group(1))] = value
    return out


def sanitize_spatial_text(text, task):
    """Normalize Qwen TSV spatial output.

    Be conservative: if Qwen outputs explanations, candidate-word lists, or
    incomplete relative phrases, return empty so the spatial branch is masked.
    """
    text = clean_text(text)
    if not text:
        return ''
    low = clean_lower(text)
    if low in {'null', 'none', 'n/a', 'na', 'nullptr', 'nil'}:
        return ''
    meta_bad = (
        'no explicit', 'not explicit', 'not a valid', 'valid spatial',
        'has no', 'does not contain', 'cannot determine', 'i cannot',
        'output', 'sentence', 'target part', 'spatial word', 'spatial phrase',
        'direction/location/size', 'direction location size', 'generic preposition',
    )
    if any(x in low for x in meta_bad):
        return ''

    expected = task.get('expected_type')
    # Normalize common variants while keeping natural language spatial text.
    low = low.replace('backward-facing', 'back')
    low = low.replace('back-facing', 'back')
    low = low.replace('rear-facing', 'rear')
    low = low.replace('front-facing', 'front')
    low = low.replace('rearward', 'rear')
    low = low.replace('rear-mounted', 'rear')
    low = low.replace('back-mounted', 'back')
    low = low.replace('front-mounted', 'front')
    low = low.replace('top-mounted', 'top')
    low = low.replace('bottom-mounted', 'bottom')
    low = low.replace('center-mounted', 'central')
    low = low.replace('centre-mounted', 'central')
    low = low.replace('upper-positioned', 'upper')
    low = low.replace('lower-positioned', 'lower')
    low = low.replace('right-side', 'right')
    low = low.replace('left-side', 'left')
    low = low.replace('right sided', 'right')
    low = low.replace('left sided', 'left')
    low = low.replace('underside', 'bottom')
    low = low.replace('under-side', 'bottom')
    low = low.replace('elevated', 'upper')
    low = low.replace('compact', 'small')
    low = low.replace('centrally', 'central')
    low = low.replace('centre', 'center')
    low = low.replace('center-positioned', 'central')
    low = low.replace('centre-positioned', 'central')
    low = low.replace('left-positioned', 'left')
    low = low.replace('right-positioned', 'right')
    low = low.replace('front-positioned', 'front')
    low = low.replace('back-positioned', 'back')
    low = low.replace('topmost', 'top')
    low = low.replace('bottommost', 'bottom')
    low = low.replace('uppermost', 'upper')
    low = low.replace('lowermost', 'lower')
    low = low.replace('large-sized', 'large').replace('small-sized', 'small')
    phrase_replacements = {
        'upper-left-back': 'upper left back', 'upper-right-back': 'upper right back',
        'lower-left-back': 'lower left back', 'lower-right-back': 'lower right back',
        'upper-left-front': 'upper left front', 'upper-right-front': 'upper right front',
        'lower-left-front': 'lower left front', 'lower-right-front': 'lower right front',
        'upper-left': 'upper left', 'upper-right': 'upper right',
        'lower-left': 'lower left', 'lower-right': 'lower right',
        'front-left': 'front left', 'front-right': 'front right',
        'right-front': 'right front', 'left-front': 'left front',
        'back-left': 'back left', 'back-right': 'back right',
        'left-back': 'left back', 'right-back': 'right back',
        'rear-left': 'rear left', 'rear-right': 'rear right',
        'upper-back': 'upper back', 'lower-back': 'lower back',
        'upper-front': 'upper front', 'lower-front': 'lower front',
        'back-side': 'back', 'backside': 'back', 'rear-positioned': 'rear',
        'center-aligned': 'central', 'center-positioned': 'central',
        'bottom-most': 'bottom', 'top-level': 'top', 'top-side': 'top',
        'bottom-facing': 'bottom', 'high-back': 'upper back',
        'posterior': 'back', 'mid-section': 'middle', 'mid section': 'middle',
        'centered': 'central', 'centred': 'central', 'centermost': 'central',
        'frontal': 'front', 'frontmost': 'front', 'backward': 'back',
        'underbody': 'bottom', 'understructure': 'bottom',
        'bottom-level': 'bottom', 'bottom-positioned': 'bottom',
        'top-positioned': 'top', 'high-positioned': 'upper',
        'base-mounted': 'base', 'base-level': 'base', 'base-adjacent': 'base',
        'inner': 'inside', 'interior': 'inside', 'outer': 'outside',
        'middle-sized': 'middle',
        'front-lower': 'front lower', 'rear-lower': 'rear lower',
        'top-back': 'top back', 'front-side': 'front', 'back-located': 'back',
        'back-adjacent': 'back', 'trunk-side': 'back',
        'upper-mounted': 'upper', 'lower-sized': 'lower',
        'leftward': 'left', 'leftward minor': 'left small',
        'rightward': 'right', 'downward': 'lower',
        'undermost': 'bottom', 'bottomed': 'bottom', 'gold-bottomed': 'bottom',
        'atop': 'top', 'apartop': 'top',
        'wall-mounted': 'wall', 'wall-secured': 'wall', 'fixed to the wall': 'wall',
        'near ground level': 'near ground', 'near the ground level': 'near ground',
        'near the ground': 'near ground', 'near the floor': 'near floor',
        'closest to the floor': 'near floor', 'at the floor': 'floor',
        'at the end': 'end', 'writing end': 'end', 'head end': 'end',
        'near the end': 'near end', 'at the neck': 'near neck',
        'near the neck': 'near neck', 'near the tip': 'near tip',
        'near the blade': 'near blade', 'near the hilt': 'near hilt',
        'near the eraser': 'near eraser', 'near the rim': 'near rim',
        'near the foundation': 'near foundation', 'near the socket area': 'near socket',
        'below the output jack': 'below output jack',
        'inner': 'inside', 'interior': 'inside', 'outer': 'outside',
        'miniature': 'small', 'smallest': 'small', 'larger': 'large',
        'largest': 'large', 'extended': 'large', 'narrow': 'small',
    }
    for k, v in phrase_replacements.items():
        low = low.replace(k, v)

    color_words = COLOR_WORDS | {'colored', 'colour', 'color'}
    part_terms = set(clean_lower(task.get('part', '')).replace('_', ' ').split())
    cat_terms = set(clean_lower(task.get('category', '')).replace('_', ' ').split())

    abs_map = {
        'upper': 'upper', 'top': 'top', 'high': 'upper', 'higher': 'upper', 'upward': 'upper',
        'lower': 'lower', 'bottom': 'bottom', 'low': 'lower', 'lowest': 'lower',
        'left': 'left', 'right': 'right',
        'front': 'front', 'forward': 'front',
        'back': 'back', 'rear': 'rear', 'behind': 'back',
        'center': 'central', 'central': 'central', 'middle': 'middle',
        'small': 'small', 'tiny': 'small', 'little': 'small',
        'large': 'large', 'big': 'large', 'huge': 'large',
        'underneath': 'bottom', 'under': 'bottom', 'beneath': 'bottom',
        'below': 'bottom', 'above': 'top', 'inside': 'inside', 'outside': 'outside',
        'near': 'near', 'ground': 'ground', 'floor': 'floor', 'wall': 'wall',
        'end': 'end', 'tip': 'tip', 'neck': 'neck', 'blade': 'blade', 'hilt': 'hilt',
        'rim': 'rim', 'socket': 'socket', 'foundation': 'foundation', 'base': 'base',
    }
    abs_token_set = set(abs_map.values()) | set(abs_map.keys())
    rel_re = re.compile(r'\b(above|below|beneath|under|over|behind|between|near|beside|next to|in front of|adjacent to|around|inside|outside|attached to|connected to|connecting|along|on top of)\b')

    def strip_noise_tokens(tokens, remove_part_cat):
        out = []
        for w in tokens:
            lw = clean_lower(w)
            if not lw or lw in color_words or lw.endswith('colored') or lw.endswith('coloured'):
                continue
            # Keep spatial cue words even if they also appear in the target part
            # name, e.g. vertical_back_panel -> Qwen output 'back'.
            is_spatial_cue = lw in abs_map or lw in {'above','below','beneath','under','over','behind','between','near','beside','next','adjacent','around','inside','outside','attached','connected','connecting','along'}
            if remove_part_cat and (lw in part_terms or lw in cat_terms):
                if not is_spatial_cue:
                    continue
            if lw in {'the', 'a', 'an', 'of'}:
                continue
            out.append(lw)
        return out

    if expected == 'relative':
        # Keep reference nouns for relative phrases; only reject malformed/meta text.
        rel = re.sub(r'[,;]+', ' ', low)
        rel = re.sub(r'\s+', ' ', rel).strip(' .,:;"\'')
        tokens = strip_noise_tokens(re.findall(r"[A-Za-z0-9_'-]+", rel), remove_part_cat=False)
        rel = clean_text(' '.join(tokens))
        if not rel or clean_lower(rel) in BAD_SPATIAL_ONLY:
            return ''
        if rel.split()[-1] in {'the', 'a', 'an', 'of', 'to'}:
            return ''
        has_relation = bool(rel_re.search(rel))
        has_abs_cue = any(t in abs_token_set for t in rel.split())
        if not has_relation and not has_abs_cue:
            return ''
        # If Qwen emitted a very long phrase, keep only the first relation window.
        toks = rel.split()
        if len(toks) > 9:
            m = rel_re.search(rel)
            if not m:
                return ''
            toks = rel[m.start():].split()[:8]
            rel = clean_text(' '.join(toks))
            if not rel or rel.split()[-1] in {'the', 'a', 'an', 'of', 'to'}:
                return ''
        return rel

    # Absolute: reduce to compact spatial/size cues only.
    # If comma-separated, use all compact cue tokens; reject candidate-list dumps.
    raw_tokens = re.findall(r"[A-Za-z0-9_'-]+", low)
    compact = []
    for w in strip_noise_tokens(raw_tokens, remove_part_cat=True):
        if w in abs_map:
            compact.append(abs_map[w])
    # de-duplicate while preserving order
    dedup = []
    for w in compact:
        if w not in dedup:
            dedup.append(w)
    if not dedup:
        return ''
    dedup_set = set(dedup)
    conflicting = 0
    if {'upper', 'lower'} <= dedup_set or {'top', 'bottom'} <= dedup_set:
        conflicting += 1
    if {'left', 'right'} <= dedup_set:
        conflicting += 1
    if ('front' in dedup_set and ('back' in dedup_set or 'rear' in dedup_set)):
        conflicting += 1
    if len(dedup) > 6 or conflicting >= 2:
        return ''
    # Avoid accepting pure part names that merely contain base-like terms.
    if clean_lower(' '.join(dedup)) in BAD_SPATIAL_ONLY:
        return ''
    return clean_text(' '.join(dedup))

def has_pos(combo):
    return str(combo).split('_')[1] == '1'


def parse_combo(combo_str):
    hp, hpos, hc = combo_str.split('_')
    return bool(int(hp)), bool(int(hpos)), bool(int(hc))


def get_valid_samples(limit=0):
    samples = []
    for sample in sorted(os.listdir(TRAIN_ROOT)):
        path = os.path.join(TRAIN_ROOT, sample)
        if not os.path.isdir(path):
            continue
        if os.path.exists(os.path.join(path, 'MISSING_FILES.txt')):
            continue
        if all(os.path.exists(os.path.join(path, r)) for r in REQUIRED):
            samples.append(sample)
    return samples[:limit] if limit else samples


def sample_six_descs(cat, part, pos_abs, color, desc_pool, rel_pool, sample_name, part_idx):
    slots = []
    for slot_type, sent in [('fixed_part', part), ('fixed_part_of_obj', f'{part} of {cat}')]:
        slots.append({'sent': sent, 'combo': '1_0_0', 'slot_type': slot_type, 'source': 'fixed'})
    key = f'{cat}|{part}|{pos_abs}|{color}'
    pool = desc_pool.get(key, [])
    chosen = random.choices(pool, k=4) if pool else [{'sent': f'the {part} of the {cat}', 'combo': '1_0_0'}] * 4
    for entry in chosen:
        slots.append({'sent': entry['sent'], 'combo': entry['combo'], 'slot_type': 'generated', 'source': key})
    rel_key = f'{sample_name}|{part_idx}'
    if rel_key in rel_pool and random.random() < 0.5:
        replace_idx = random.randint(2, 5)
        rel_entry = rel_pool[rel_key]
        slots[replace_idx] = {'sent': rel_entry['sent'], 'combo': rel_entry['combo'], 'slot_type': 'relative', 'source': rel_key}
    return slots


def extract_json_array(text):
    text = (text or '').strip()
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    text = re.sub(r'^```(?:json)?', '', text, flags=re.I).strip()
    text = re.sub(r'```$', '', text).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj
    except Exception:
        pass
    start = text.find('[')
    end = text.rfind(']')
    if start >= 0 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError('no JSON array found')


def normalize_direct_exact(pos_label, sentence):
    pos = clean_lower(pos_label)
    sent = clean_lower(sentence)
    if pos and pos in sent:
        return pos
    return ''


def build_pool_tasks(limit=0):
    desc_pool = read_json(DESC_FILE)
    rel_pool = read_json(REL_FILE)
    qwen_tasks = []
    direct_records = []
    null_records = []
    seen_qwen = set()
    seen_direct = set()
    seen_null = set()

    for key, arr in desc_pool.items():
        cat, part, pos_abs, color = key.split('|')
        for idx, entry in enumerate(arr):
            combo = entry['combo']
            sent = entry['sent']
            base = {'pool': 'descriptions', 'pool_key': key, 'entry_idx': idx, 'category': cat, 'part': part, 'sent': sent, 'combo': combo, 'expected_type': None}
            if not has_pos(combo):
                ck = f'null|abs|{cat}|{part}|{sent}'
                if ck not in seen_null:
                    seen_null.add(ck)
                    null_records.append({**base, 'cache_key': ck, 'spatial_normalized': {'ok': True, 'has_spatial': False, 'spatial_type': None, 'spatial_text': '', 'type_id': 0}, 'source': 'combo_pos0_null', 'parser_error': None})
                continue
            exact = normalize_direct_exact(pos_abs, sent)
            if exact:
                ck = f'direct|abs|{cat}|{part}|{pos_abs}|{sent}'
                if ck not in seen_direct:
                    seen_direct.add(ck)
                    direct_records.append({**base, 'cache_key': ck, 'expected_type': 'absolute', 'spatial_normalized': {'ok': True, 'has_spatial': True, 'spatial_type': 'absolute', 'spatial_text': exact, 'type_id': 0}, 'source': 'exact_phrase_direct', 'parser_error': None})
                continue
            ck = f'qwen|abs|{cat}|{part}|{sent}'
            if ck not in seen_qwen:
                seen_qwen.add(ck)
                qwen_tasks.append({**base, 'cache_key': ck, 'expected_type': 'absolute'})

    for key, entry in rel_pool.items():
        sample, part_idx = key.rsplit('|', 1)
        label_path = Path(LABELS_ROOT) / f'{sample}.npz'
        if not label_path.exists():
            continue
        data = np.load(label_path, allow_pickle=True)
        cat = str(data['category'][0])
        part = data['parts'].tolist()[int(part_idx)]
        sent = entry['sent']
        ck = f'qwen|rel|{cat}|{part}|{sent}'
        if ck not in seen_qwen:
            seen_qwen.add(ck)
            qwen_tasks.append({'pool': 'relative', 'pool_key': key, 'entry_idx': 0, 'cache_key': ck, 'category': cat, 'part': part, 'sent': sent, 'combo': entry['combo'], 'expected_type': 'relative'})

    return qwen_tasks, direct_records, null_records



def prompt_absolute_single(task):
    item = {'sentence': task['sent'], 'target_part': task['part'], 'object_category': task['category']}
    return (
        'Extract only explicit spatial direction/location/size words for the TARGET PART.\n'
        'Use only words from the sentence. Do not infer.\n'
        'Allowed meaning examples: upper, lower, left, right, front, back, rear, top, bottom, center, central, middle, small, large, at the base, near the bottom.\n'
        'Do NOT output color/material words, object names, part names, shape words, or generic prepositions alone.\n'
        'If the sentence only names the part/object without explicit spatial words, output null.\n'
        'Output exactly one line: 0<TAB>spatial_text\n'
        'Do not output JSON. Do not explain.\n\n'
        'Item:\n' + json.dumps(item, ensure_ascii=False, indent=2)
    )


def prompt_absolute(batch):
    lines = [
        'For each sentence, extract only explicit spatial direction/location/size words for the target part.',
        'Use only words from the sentence. Do not infer.',
        'Allowed meaning examples: upper, lower, left, right, front, back, rear, top, bottom, center, central, middle, small, large, at the base, near the bottom.',
        'Do NOT output color/material words, object names, part names, shape words, or generic prepositions alone.',
        'If the sentence only names the part/object without explicit spatial words, output null.',
        'Output exactly one line per item: id<TAB>spatial_text',
        'Do not output JSON. Do not explain.',
        '',
    ]
    for i, t in enumerate(batch):
        lines.append(f'{i}\t{t["sent"]}')
    return '\n'.join(lines)


def prompt_relative_single(task):
    item = {
        'sentence': task['sent'],
        'target_part': task['part'],
        'object_category': task['category'],
    }
    return (
        'Extract the exact relative spatial phrase locating the TARGET PART relative to a reference part/object.\n'
        'Distinguish target part from reference part. Keep the reference phrase if needed, e.g. below the wheel.\n'
        'Only use words from the sentence. Do not infer.\n'
        'If no explicit relative spatial relation for the target part is written, output null.\n'
        'Output exactly one line: 0<TAB>spatial_text\n'
        'Do not output JSON. Do not explain.\n\n'
        'Item:\n' + json.dumps(item, ensure_ascii=False, indent=2)
    )


async def post_json(session, url, payload, timeout):
    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
        text = await resp.text()
        if resp.status >= 400:
            raise RuntimeError(f'HTTP {resp.status}: {text[:500]}')
        return json.loads(text)['choices'][0]['message']['content']


async def call_batch(session, args, batch, sem, errors_path):
    expected = batch[0]['expected_type']
    prompt = prompt_absolute(batch)
    url = args.base_url.rstrip('/') + '/chat/completions'
    async with sem:
        raw = None
        last = None
        for attempt in range(args.retry + 1):
            try:
                raw = await post_json(session, url, {
                    'model': args.model,
                    'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}],
                    'temperature': 0.0,
                    'max_tokens': max(args.max_tokens, 40 * len(batch)),
                    'chat_template_kwargs': {'enable_thinking': False},
                }, args.timeout)
                parsed = parse_line_outputs(raw)
                out = []
                for i, task in enumerate(batch):
                    text = sanitize_spatial_text(parsed.get(i, ''), task)
                    if text:
                        norm = {'ok': True, 'has_spatial': True, 'spatial_type': expected, 'spatial_text': text, 'type_id': 0 if expected == 'absolute' else 1}
                    else:
                        norm = {'ok': True, 'has_spatial': False, 'spatial_type': None, 'spatial_text': '', 'type_id': 0}
                    out.append({**task, 'spatial_parse': {'spatial_text': text}, 'spatial_raw': raw, 'spatial_normalized': norm, 'parser_error': None, 'source': f'qwen_{expected}_tsv_batch{len(batch)}'})
                return out
            except Exception as exc:
                last = repr(exc)
                append_jsonl(errors_path, {'batch_size': len(batch), 'expected_type': expected, 'attempt': attempt, 'error': last, 'raw': raw, 'keys': [t['cache_key'] for t in batch[:5]]})
                await asyncio.sleep(min(5.0, 0.5 * (attempt + 1)))
        return [{**task, 'spatial_parse': None, 'spatial_raw': raw, 'spatial_normalized': {'ok': False, 'has_spatial': False, 'spatial_type': None, 'spatial_text': '', 'type_id': 0}, 'parser_error': last, 'source': f'qwen_{expected}_tsv_batch{len(batch)}'} for task in batch]


async def call_absolute_single(session, args, task, sem, errors_path):
    url = args.base_url.rstrip('/') + '/chat/completions'
    async with sem:
        raw = None
        last = None
        for attempt in range(args.retry + 1):
            try:
                raw = await post_json(session, url, {
                    'model': args.model,
                    'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt_absolute_single(task)}],
                    'temperature': 0.0,
                    'max_tokens': args.max_tokens,
                    'chat_template_kwargs': {'enable_thinking': False},
                }, args.timeout)
                parsed = parse_line_outputs(raw)
                text = sanitize_spatial_text(parsed.get(0, ''), task)
                if text:
                    norm = {'ok': True, 'has_spatial': True, 'spatial_type': 'absolute', 'spatial_text': text, 'type_id': 0}
                else:
                    norm = {'ok': True, 'has_spatial': False, 'spatial_type': None, 'spatial_text': '', 'type_id': 0}
                return {**task, 'spatial_parse': {'spatial_text': text}, 'spatial_raw': raw, 'spatial_normalized': norm, 'parser_error': None, 'source': 'qwen_absolute_tsv_single'}
            except Exception as exc:
                last = repr(exc)
                append_jsonl(errors_path, {'cache_key': task.get('cache_key'), 'expected_type': 'absolute', 'attempt': attempt, 'error': last, 'raw': raw})
                await asyncio.sleep(min(5.0, 0.5 * (attempt + 1)))
        return {**task, 'spatial_parse': None, 'spatial_raw': raw, 'spatial_normalized': {'ok': False, 'has_spatial': False, 'spatial_type': None, 'spatial_text': '', 'type_id': 0}, 'parser_error': last, 'source': 'qwen_absolute_tsv_single'}


async def call_relative_single(session, args, task, sem, errors_path):
    url = args.base_url.rstrip('/') + '/chat/completions'
    async with sem:
        raw = None
        last = None
        for attempt in range(args.retry + 1):
            try:
                raw = await post_json(session, url, {
                    'model': args.model,
                    'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt_relative_single(task)}],
                    'temperature': 0.0,
                    'max_tokens': args.max_tokens,
                    'chat_template_kwargs': {'enable_thinking': False},
                }, args.timeout)
                parsed = parse_line_outputs(raw)
                text = sanitize_spatial_text(parsed.get(0, ''), task)
                if text:
                    norm = {'ok': True, 'has_spatial': True, 'spatial_type': 'relative', 'spatial_text': text, 'type_id': 1}
                else:
                    norm = {'ok': True, 'has_spatial': False, 'spatial_type': None, 'spatial_text': '', 'type_id': 0}
                return {**task, 'spatial_parse': {'spatial_text': text}, 'spatial_raw': raw, 'spatial_normalized': norm, 'parser_error': None, 'source': 'qwen_relative_tsv_single'}
            except Exception as exc:
                last = repr(exc)
                append_jsonl(errors_path, {'cache_key': task.get('cache_key'), 'expected_type': 'relative', 'attempt': attempt, 'error': last, 'raw': raw})
                await asyncio.sleep(min(5.0, 0.5 * (attempt + 1)))
        return {**task, 'spatial_parse': None, 'spatial_raw': raw, 'spatial_normalized': {'ok': False, 'has_spatial': False, 'spatial_type': None, 'spatial_text': '', 'type_id': 0}, 'parser_error': last, 'source': 'qwen_relative_tsv_single'}


def absolute_batches(tasks, batch_size):
    arr = [t for t in tasks if t['expected_type'] == 'absolute']
    return [arr[i:i + batch_size] for i in range(0, len(arr), batch_size)]


def relative_tasks(tasks):
    return [t for t in tasks if t['expected_type'] == 'relative']


async def run_qwen(args, tasks, out):
    output_path = out / 'qwen_spatial_pool_outputs.jsonl'
    errors_path = out / 'parser_errors.jsonl'
    done = {r.get('cache_key') for r in load_jsonl(output_path) if r.get('cache_key')}
    todo = [t for t in tasks if t['cache_key'] not in done]
    abs_todo = [t for t in todo if t['expected_type'] == 'absolute']
    rel_todo = [t for t in todo if t['expected_type'] == 'relative']
    print(json.dumps({'event': 'qwen_start', 'total_qwen': len(tasks), 'done': len(done), 'remaining': len(todo), 'absolute_remaining': len(abs_todo), 'relative_remaining': len(rel_todo), 'mode': 'single_request_concurrent', 'concurrency': args.concurrency}, ensure_ascii=False), flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    connector = aiohttp.TCPConnector(limit=args.concurrency, limit_per_host=args.concurrency, ttl_dns_cache=300)
    start = time.time()
    complete = 0
    async with aiohttp.ClientSession(connector=connector) as session:
        futs = []
        for t in abs_todo:
            futs.append(asyncio.create_task(call_absolute_single(session, args, t, sem, errors_path)))
        for t in rel_todo:
            futs.append(asyncio.create_task(call_relative_single(session, args, t, sem, errors_path)))
        random.shuffle(futs)
        for fut in asyncio.as_completed(futs):
            rec = await fut
            append_jsonl(output_path, rec)
            complete += 1
            if complete % args.log_every == 0 or complete == len(todo):
                print(json.dumps({'done_new': complete, 'remaining_total': len(todo), 'rate_rec_s': complete / max(1e-6, time.time() - start), 'last_source': rec.get('source'), 'last_error': rec.get('parser_error')}, ensure_ascii=False), flush=True)


def merge_records(out, direct_records, null_records):
    output_path = out / 'qwen_spatial_pool_outputs.jsonl'
    records = {}
    for r in direct_records + null_records:
        records[r['cache_key']] = r
    for r in load_jsonl(output_path):
        if r.get('cache_key'):
            records[r['cache_key']] = r
    return records


def summarize(out, qwen_tasks, direct_records, null_records, records):
    c = Counter(); typ = Counter(); source = Counter(); fail = Counter()
    for r in records.values():
        c['records'] += 1
        n = r.get('spatial_normalized') or {}
        source[r.get('source', 'unknown')] += 1
        typ[str(n.get('spatial_type'))] += 1
        if n.get('ok', True): c['ok'] += 1
        else: fail[n.get('fail_type') or r.get('parser_error') or 'unknown'] += 1
        if n.get('has_spatial'): c['has_spatial'] += 1
    summary = {
        'qwen_tasks': len(qwen_tasks),
        'direct_records': len(direct_records),
        'null_records': len(null_records),
        'records': dict(c),
        'by_type': dict(typ),
        'by_source': dict(source),
        'failures': dict(fail),
    }
    write_json(out / 'summary.json', summary)
    return summary


def encode_texts(texts, model, tokenizer, device, batch_size=512):
    if not texts:
        return torch.empty(0, DIM)
    outs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(batch, padding='max_length', truncation=True, return_tensors='pt').to(device)
        with torch.no_grad():
            feat = model.get_text_features(**inputs)
        feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-12)
        outs.append(feat.cpu())
    return torch.cat(outs, dim=0)


def pool_lookup_key(pool, cat, part, pos_abs, color, sent, combo, rel_key=None):
    if pool == 'relative':
        return f'qwen|rel|{cat}|{part}|{sent}'
    if not has_pos(combo):
        return f'null|abs|{cat}|{part}|{sent}'
    exact = normalize_direct_exact(pos_abs, sent)
    if exact:
        return f'direct|abs|{cat}|{part}|{pos_abs}|{sent}'
    return f'qwen|abs|{cat}|{part}|{sent}'


def build_slots_for_samples(args):
    random.seed(args.seed)
    desc_pool = read_json(DESC_FILE)
    rel_pool = read_json(REL_FILE)
    samples = get_valid_samples(args.limit_samples)
    slots_path = Path(args.out) / 'slots6_train.jsonl'
    if slots_path.exists() and not args.rebuild_slots:
        return load_jsonl(slots_path)
    rows = []
    with slots_path.open('w', encoding='utf-8') as f:
        for sample in tqdm(samples, desc='sample slots'):
            label_path = Path(LABELS_ROOT) / f'{sample}.npz'
            if not label_path.exists():
                continue
            data = np.load(label_path, allow_pickle=True)
            cat = str(data['category'][0])
            parts = data['parts'].tolist()
            pos_descs = data['pos_descs'].tolist()
            color_descs = data['color_descs'].tolist()
            for part_idx, (part, pos_abs, color) in enumerate(zip(parts, pos_descs, color_descs)):
                slots = sample_six_descs(cat, part, pos_abs, color, desc_pool, rel_pool, sample, part_idx)
                for slot_idx, slot in enumerate(slots):
                    rel_key = slot['source'] if slot['slot_type'] == 'relative' else None
                    ck = pool_lookup_key('relative' if slot['slot_type'] == 'relative' else 'descriptions', cat, part, pos_abs, color, slot['sent'], slot['combo'], rel_key)
                    rec = {'run_key': f'{sample}|{part_idx}|slot{slot_idx}', 'sample': sample, 'part_idx': part_idx, 'slot_idx': slot_idx, 'category': cat, 'part': part, 'position': pos_abs, 'color': color, 'pool_cache_key': ck, **slot}
                    rows.append(rec)
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    return rows


def build_train_data(args, records):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'SigLIP device: {device}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained('google/siglip-base-patch16-224', local_files_only=True)
    siglip = AutoModel.from_pretrained('google/siglip-base-patch16-224', local_files_only=True).eval().to(device)
    out_root = Path(args.train_data_out)
    out_root.mkdir(parents=True, exist_ok=True)
    slot_rows = build_slots_for_samples(args)
    grouped = defaultdict(list)
    for r in slot_rows:
        grouped[r['sample']].append(r)
    failed = []
    for sample, sample_jobs in tqdm(sorted(grouped.items()), desc='write train_data'):
        out_path = out_root / sample / 'prompt_feat.pt'
        if out_path.exists() and not args.overwrite_prompt:
            continue
        try:
            label_data = np.load(Path(LABELS_ROOT) / f'{sample}.npz', allow_pickle=True)
            parts = label_data['parts'].tolist()
            pos_labels = label_data['pos_labels'].astype(np.float32)
            color_labels = label_data['color_labels'].astype(np.float32)
            num_parts = len(parts)
            by_part_slot = {(int(j['part_idx']), int(j['slot_idx'])): j for j in sample_jobs}
            all_sentences = []
            all_part_zeros = []
            all_pos_zeros = []
            all_color_zeros = []
            spatial_texts = []
            spatial_indices = []
            spatial_mask = torch.zeros(num_parts, NUM_DESC, dtype=torch.float32)
            spatial_type = torch.zeros(num_parts, NUM_DESC, dtype=torch.long)
            spatial_meta = [[None for _ in range(NUM_DESC)] for _ in range(num_parts)]
            for i, part in enumerate(parts):
                part_sents = []
                pz = []
                poz = []
                cz = []
                for slot_idx in range(NUM_DESC):
                    j = by_part_slot[(i, slot_idx)]
                    part_sents.append(j['sent'])
                    hp, hpos, hc = parse_combo(j['combo'])
                    pz.append(not hp); poz.append(not hpos); cz.append(not hc)
                    rec = records.get(j['pool_cache_key'])
                    norm = (rec or {}).get('spatial_normalized') or {}
                    if norm.get('has_spatial') and norm.get('spatial_text'):
                        stype = norm.get('spatial_type')
                        stext = norm.get('spatial_text')
                        prefix = 'absolute spatial position' if stype == 'absolute' else 'relative spatial relation'
                        etext = f'{prefix}: {stext}'
                        spatial_texts.append(etext)
                        spatial_indices.append((i, slot_idx))
                        spatial_mask[i, slot_idx] = 1.0
                        spatial_type[i, slot_idx] = 0 if stype == 'absolute' else 1
                        spatial_meta[i][slot_idx] = {'spatial_type': stype, 'spatial_text': stext, 'encoded_text': etext, 'source': (rec or {}).get('source')}
                    else:
                        spatial_meta[i][slot_idx] = {'spatial_type': None, 'spatial_text': '', 'encoded_text': '', 'source': (rec or {}).get('source') if rec else 'missing_record'}
                all_sentences.append(part_sents)
                all_part_zeros.append(pz); all_pos_zeros.append(poz); all_color_zeros.append(cz)
            flat_sents = [s for ss in all_sentences for s in ss]
            desc_feats = encode_texts(flat_sents, siglip, tokenizer, device).view(num_parts, NUM_DESC, DIM)
            part_feats = encode_texts(parts, siglip, tokenizer, device)
            label_embeds = part_feats.unsqueeze(1).expand(-1, NUM_DESC, -1).clone()
            pos_tensor = torch.tensor(pos_labels).unsqueeze(1).expand(-1, NUM_DESC, -1).clone()
            color_tensor = torch.tensor(color_labels).unsqueeze(1).expand(-1, NUM_DESC, -1).clone()
            for i in range(num_parts):
                for j in range(NUM_DESC):
                    if all_part_zeros[i][j]: label_embeds[i, j] = 0.0
                    if all_pos_zeros[i][j]: pos_tensor[i, j] = 0.0
                    if all_color_zeros[i][j]: color_tensor[i, j] = 0.0
            spatial_feats = torch.zeros(num_parts, NUM_DESC, DIM)
            if spatial_texts:
                enc = encode_texts(spatial_texts, siglip, tokenizer, device)
                for row, (i, j) in zip(enc, spatial_indices):
                    spatial_feats[i, j] = row
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'desc_feats': desc_feats, 'pos_labels': pos_tensor, 'color_labels': color_tensor, 'label_embeds': label_embeds, 'spatial_text_feats': spatial_feats, 'spatial_has_mask': spatial_mask, 'spatial_type_ids': spatial_type}, out_path)
            if args.write_sample_meta:
                (out_path.parent / 'spatial_text_meta.json').write_text(json.dumps(spatial_meta, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception as exc:
            failed.append({'sample': sample, 'error': repr(exc)})
            print(f'FAIL {sample}: {exc}', flush=True)
    write_json(Path(args.out) / 'build_failures.json', failed)
    return failed


def validate_prompt_feats(train_data_root, limit=200):
    files = sorted(Path(train_data_root).glob('*/prompt_feat.pt'))[:limit]
    stats = Counter(); examples = []
    for f in files:
        d = torch.load(f, map_location='cpu', weights_only=False)
        for k in ['desc_feats', 'pos_labels', 'color_labels', 'label_embeds', 'spatial_text_feats', 'spatial_has_mask', 'spatial_type_ids']:
            if k not in d:
                raise RuntimeError(f'missing {k} in {f}')
        if not torch.isfinite(d['spatial_text_feats']).all():
            raise RuntimeError(f'nonfinite spatial_text_feats in {f}')
        stats['files'] += 1
        stats['slots'] += int(d['spatial_has_mask'].numel())
        stats['spatial_nonzero'] += int(d['spatial_has_mask'].sum().item())
        examples.append({'file': str(f), 'shape': list(d['spatial_text_feats'].shape), 'mask_sum': float(d['spatial_has_mask'].sum().item())})
    return {'stats': dict(stats), 'examples': examples[:10]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['stats', 'qwen_full', 'build_train_data', 'full_pipeline', 'validate'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--train-data-out', default=TRAIN_DATA_ROOT)
    ap.add_argument('--base-url', default=os.environ.get('WORDPART_LLM_BASE_URL', ''))
    ap.add_argument('--model', default='qwen-part-parser')
    ap.add_argument('--concurrency', type=int, default=48)
    ap.add_argument('--batch-size', type=int, default=10)
    ap.add_argument('--limit-qwen', type=int, default=0)
    ap.add_argument('--limit-samples', type=int, default=0)
    ap.add_argument('--retry', type=int, default=2)
    ap.add_argument('--timeout', type=int, default=180)
    ap.add_argument('--max-tokens', type=int, default=1000)
    ap.add_argument('--log-every', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--rebuild-slots', action='store_true')
    ap.add_argument('--overwrite-prompt', action='store_true')
    ap.add_argument('--write-sample-meta', action='store_true')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    qwen_tasks, direct_records, null_records = build_pool_tasks()
    full_qwen_count = len(qwen_tasks)
    full_qwen_by_type = dict(Counter(t['expected_type'] for t in qwen_tasks))
    if args.limit_qwen:
        random.seed(args.seed)
        by_type = defaultdict(list)
        for t in qwen_tasks:
            by_type[t['expected_type']].append(t)
        selected = []
        if by_type.get('absolute') and by_type.get('relative'):
            half = max(1, args.limit_qwen // 2)
            selected.extend(random.sample(by_type['absolute'], min(half, len(by_type['absolute']))))
            selected.extend(random.sample(by_type['relative'], min(args.limit_qwen - len(selected), len(by_type['relative']))))
            if len(selected) < args.limit_qwen:
                rest = [t for t in qwen_tasks if t not in selected]
                selected.extend(random.sample(rest, min(args.limit_qwen - len(selected), len(rest))))
        else:
            selected = random.sample(qwen_tasks, min(args.limit_qwen, len(qwen_tasks)))
        qwen_tasks = selected
    write_json(out / 'pool_stats.json', {'qwen_tasks': full_qwen_count, 'direct_records': len(direct_records), 'null_records': len(null_records), 'qwen_by_type': full_qwen_by_type, 'active_qwen_tasks': len(qwen_tasks), 'active_qwen_by_type': dict(Counter(t['expected_type'] for t in qwen_tasks))})
    if args.mode == 'stats':
        print(json.dumps(read_json(out / 'pool_stats.json'), ensure_ascii=False, indent=2), flush=True); return
    if args.mode in {'qwen_full', 'full_pipeline'} and not args.base_url:
        raise ValueError('--base-url or WORDPART_LLM_BASE_URL is required for online generation')
    if args.mode in {'qwen_full', 'full_pipeline'}:
        asyncio.run(run_qwen(args, qwen_tasks, out))
    records = merge_records(out, direct_records, null_records)
    summary = summarize(out, qwen_tasks, direct_records, null_records, records)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.mode in {'build_train_data', 'full_pipeline'}:
        failed = build_train_data(args, records)
        val = validate_prompt_feats(args.train_data_out)
        write_json(out / 'validate_prompt_feats.json', val)
        print(json.dumps({'build_failures': len(failed), 'validate': val}, ensure_ascii=False, indent=2), flush=True)
    if args.mode == 'validate':
        val = validate_prompt_feats(args.train_data_out)
        write_json(out / 'validate_prompt_feats.json', val)
        print(json.dumps(val, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
