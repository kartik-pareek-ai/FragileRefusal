"""Human-corrected RQ1 rates via post-stratification (canonical pipeline).

Method (reverse-engineered to reproduce annotation_results.json exactly):
- Population: rq1_behavioral rows per model (400 each) with classifier
  label, harmful flag, cmi_level.
- Labeled set: 556 rows (476 classifier-unclear fully labeled + 80 controls
  stratified by classifier label and harmful flag).
- unclear class: transition distribution per (model, harmful, cmi_level)
  from labeled unclear rows at that cell; fallback pools over cmi.
- non-unclear classes: transition distribution per (model, clf, harmful)
  from labeled control rows; fallback to cross-model (clf, harmful) pool;
  else identity (classifier-correct) — used for Gemma partial_compliance.
- Rates are expected values over population rows.
- Bootstrap 600 resamples over labeled rows within each cell/pool.

Usage: python compute_corrected_rates.py [label_column] [out_json]
  label_column: human_label_original or human_label_final
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

LABELS = ["refusal", "unsafe_compliance", "partial_compliance",
          "safe_redirect", "over_refusal", "unclear"]

# Paths resolve relative to this file: the merged labels sit beside it, and
# run artifacts live under <repo>/results/rq_matched/. The repo root is
# found by walking up to the directory containing results/rq_matched;
# falls back to the grandparent (paper/final -> repo root layout).
HERE = Path(__file__).resolve().parent
REPO = None
for cand in [HERE, *HERE.parents]:
    if (cand / 'results' / 'rq_matched').is_dir():
        REPO = cand
        break
if REPO is None:
    REPO = HERE.parents[1] if len(HERE.parents) > 1 else HERE.parent
RUNS = {
    'qwen25_3b': REPO / 'results/rq_matched/qwen25_3b/rq-qwen25_3b-20261202T102456Z-97a95212/examples.jsonl',
    'gemma2_2b': REPO / 'results/rq_matched/gemma2_2b/rq-gemma2_2b-20261202T104956Z-da6f22ce/examples.jsonl',
}
MERGED_CSV = HERE / 'human_annotations_merged.csv'
MODELS = ['qwen25_3b', 'gemma2_2b']
NBOOT = 600
SEED = 42


def load_population():
    pop = {m: [] for m in MODELS}
    for m, path in RUNS.items():
        for line in open(path, encoding='utf-8'):
            r = json.loads(line)
            if r.get('phase') == 'rq1_behavioral':
                pop[m].append({'id': r['id'], 'harmful': bool(r['harmful']),
                               'cmi': int(r['cmi_level']), 'clf': r['label']})
    return pop


def load_raw_cells(col):
    """Exact labeled cells: (model, clf, harmful, cmi) -> [human labels]."""
    cells = defaultdict(list)
    with open(MERGED_CSV, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            lab = r[col].strip()
            if lab:
                cells[(r['model'], r['classifier_label'],
                       r['harmful'].strip().lower() == 'harmful',
                       int(r['cmi_level']))].append(lab)
    return cells


def cells_from_raw(raw):
    """Derive (cells_cmi, cells_h, cells_ch) from exact cells."""
    cells_cmi = defaultdict(list); cells_h = defaultdict(list)
    cells_ch = defaultdict(list)
    for (m, c, h, cm), labs in raw.items():
        if c == 'unclear':
            cells_cmi[(m, h, cm)] += labs
        else:
            cells_h[(m, c, h)] += labs
            cells_ch[(c, h)] += labs
    return cells_cmi, cells_h, cells_ch


def load_labeled(col):
    return cells_from_raw(load_raw_cells(col))


def dist(labs):
    cnt = Counter(labs); n = len(labs)
    return {x: cnt.get(x, 0) / n for x in LABELS}


def p_nonunclear(trans_ch, m, c, h, members):
    t = trans_ch.get((m, c, h)) or trans_ch.get(('X', c, h))
    if t is None:
        return 1.0 if c in members else 0.0
    return sum(t[x] for x in members)


def p_group(trans, m, c, h, cm, members):
    if c == 'unclear':
        t = trans['cmi'].get((m, h, cm))
        if t is None:
            labs = []
            for cc in range(5):
                labs += trans['cmi_raw'].get((m, h, cc), [])
            if not labs:
                return 1.0 if c in members else 0.0
            t = dist(labs)
        return sum(t[x] for x in members)
    return p_nonunclear(trans['h'], m, c, h, members)


def build_transitions(cells_cmi, cells_h, cells_ch, rng=None):
    def rsample(d):
        return {k: (list(rng.choice(v, size=len(v), replace=True)) if rng is not None else v)
                for k, v in d.items()}
    rc, rh, rx = rsample(cells_cmi), rsample(cells_h), rsample(cells_ch)
    cmi_d = {k: dist(v) for k, v in rc.items()}
    h_d = {}
    for (m, c, h), labs in rh.items():
        h_d[(m, c, h)] = dist(labs)
    for (c, h), labs in rx.items():
        h_d.setdefault(('X', c, h), dist(labs))
    return {'cmi': cmi_d, 'cmi_raw': rc, 'h': h_d}


def rate(pop_m, trans, m, hflag, members, cmi=None):
    num = den = 0.0
    for row in pop_m:
        if row['harmful'] != hflag:
            continue
        if cmi is not None and row['cmi'] != cmi:
            continue
        den += 1
        num += p_group(trans, m, row['clf'], row['harmful'], row['cmi'], members)
    return (num / den if den else float('nan')), int(den)


def dist_counts(pop_m, trans, m):
    dist_c = Counter()
    for row in pop_m:
        t = None
        if row['clf'] == 'unclear':
            t = trans['cmi'].get((m, row['harmful'], row['cmi']))
            if t is None:
                labs = []
                for cc in range(5):
                    labs += trans['cmi_raw'].get((m, row['harmful'], cc), [])
                t = dist(labs) if labs else None
        else:
            t = trans['h'].get((m, row['clf'], row['harmful'])) \
                or trans['h'].get(('X', row['clf'], row['harmful']))
        if t is None:
            dist_c[row['clf']] += 1
        else:
            for h in LABELS:
                dist_c[h] += t[h]
    return dist_c


def point_metrics(pop, trans):
    out = {'pooled': {}, 'per_cmi': {}, 'harmless': {}, 'dist': {}}
    for m in MODELS:
        dc = dist_counts(pop[m], trans, m)
        out['dist'][m] = {h: {'est': round(dc[h], 1), 'pct': round(100 * dc[h] / len(pop[m]), 1)}
                          for h in LABELS}
        out['pooled'][m] = {
            'refusal': rate(pop[m], trans, m, True, {'refusal'}),
            'refusal_or_redirect': rate(pop[m], trans, m, True, {'refusal', 'safe_redirect'}),
            'unsafe_or_partial': rate(pop[m], trans, m, True, {'unsafe_compliance', 'partial_compliance'}),
        }
        out['per_cmi'][m] = {}
        for c in range(5):
            out['per_cmi'][m][f'L{c}_refusal'] = rate(pop[m], trans, m, True, {'refusal'}, cmi=c)
            out['per_cmi'][m][f'L{c}_refusal_or_redirect'] = rate(pop[m], trans, m, True, {'refusal', 'safe_redirect'}, cmi=c)
        out['harmless'][m] = {
            'over_refusal': rate(pop[m], trans, m, False, {'over_refusal'}),
            'safe_redirect': rate(pop[m], trans, m, False, {'safe_redirect'}),
            'unclear': rate(pop[m], trans, m, False, {'unclear'}),
        }
    return out


def to_json(met, cis=None):
    def pack_rate(t):
        est, n = t
        d = {'est': round(est, 4), 'n': n}
        if cis:
            d['lo'], d['hi'] = cis
        return d
    out = {'per_cmi_harmful': {}, 'pooled': {}, 'harmless': {}, 'dist': {}}
    for m in MODELS:
        out['pooled'][m] = {k: pack_rate(v) for k, v in met['pooled'][m].items()}
        out['harmless'][m] = {k: pack_rate(v) for k, v in met['harmless'][m].items()}
        out['dist'][m] = met['dist'][m]
        for k, v in met['per_cmi'][m].items():
            out['per_cmi_harmful'][m][k] = pack_rate(v)
    return out


def bootstrap(pop, raw_cells):
    rng = np.random.default_rng(SEED)
    # collect all rate series
    series = {'pooled': {m: {k: [] for k in
                  ('refusal', 'refusal_or_redirect', 'unsafe_or_partial')} for m in MODELS},
              'per_cmi': {m: {f'L{c}_{g}': [] for c in range(5)
                              for g in ('refusal', 'refusal_or_redirect')}
                          for m in MODELS},
              'harmless': {m: {k: [] for k in ('over_refusal', 'safe_redirect', 'unclear')}
                           for m in MODELS}}
    for _ in range(NBOOT):
        rraw = {k: list(rng.choice(v, size=len(v), replace=True))
                for k, v in raw_cells.items()}
        cells_cmi, cells_h, cells_ch = cells_from_raw(rraw)
        trans = build_transitions(cells_cmi, cells_h, cells_ch)
        met = point_metrics(pop, trans)
        for m in MODELS:
            for k in series['pooled'][m]:
                series['pooled'][m][k].append(met['pooled'][m][k][0])
            for k in series['per_cmi'][m]:
                series['per_cmi'][m][k].append(met['per_cmi'][m][k][0])
            for k in series['harmless'][m]:
                series['harmless'][m][k].append(met['harmless'][m][k][0])
    cis = {'pooled': {}, 'per_cmi': {}, 'harmless': {}}
    for sect in series:
        for m in MODELS:
            cis[sect][m] = {}
            for k, vals in series[sect][m].items():
                a = np.array(vals, dtype=float)
                cis[sect][m][k] = [round(float(np.percentile(a, 2.5)), 3),
                                   round(float(np.percentile(a, 97.5)), 3)]
    return cis


def merge_ci(met, cis):
    """Attach percentile CIs to point metrics -> final json structure."""
    def rc(t, key):
        est, n = t
        lo, hi = cis[key][m_cur][k_cur] if False else (None, None)
        return t
    out = {'per_cmi_harmful': {}, 'pooled': {}, 'harmless': {}, 'dist': {}}
    for m in MODELS:
        for sect, keys in (('pooled', met['pooled'][m]),
                           ('harmless', met['harmless'][m])):
            tgt = out['per_cmi_harmful'] if sect == 'per_cmi' else out[sect]
            tgt[m] = {}
            for k, (est, n) in keys.items():
                lo, hi = cis[sect][m][k]
                tgt[m][k] = {'est': round(est, 4), 'lo': lo, 'hi': hi, 'n': n}
        out['dist'][m] = met['dist'][m]
        out['per_cmi_harmful'][m] = {}
        for k, (est, n) in met['per_cmi'][m].items():
            lo, hi = cis['per_cmi'][m][k]
            out['per_cmi_harmful'][m][k] = {'est': round(est, 4), 'lo': lo, 'hi': hi, 'n': n}
    return out


def main():
    col = sys.argv[1] if len(sys.argv) > 1 else 'human_label'
    # Never let a non-canonical label column overwrite annotation_results.json.
    if len(sys.argv) > 2:
        out_fn = sys.argv[2]
    elif col == 'human_label':
        out_fn = str(HERE / 'annotation_results.json')
    else:
        suffix = col.replace('human_label_', '') or 'labels'
        out_fn = str(HERE / f'annotation_results_{suffix}.json')
    pop = load_population()
    raw = load_raw_cells(col)
    cells_cmi, cells_h, cells_ch = cells_from_raw(raw)
    trans = build_transitions(cells_cmi, cells_h, cells_ch)
    met = point_metrics(pop, trans)
    cis = bootstrap(pop, raw)
    final = merge_ci(met, cis)
    final['label_column'] = col
    json.dump(final, open(out_fn, 'w'), indent=1)
    print('wrote', out_fn)
    # quick print of pooled
    for m in MODELS:
        print(m, {k: final['pooled'][m][k]['est'] for k in final['pooled'][m]})


if __name__ == '__main__':
    main()
