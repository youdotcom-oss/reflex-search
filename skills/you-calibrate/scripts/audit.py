"""Offline Reflex Search trace diagnostics. Never print prompts, URLs, grades or task IDs."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def profile(out):
    events = [e for e in out['trajectory'] if e['type'] == 'tool_call'
              and e['name'] in ('you-search', 'you-extract')]
    calls = out['reflexCalls']
    if [(e['name'], e['durationMs']) for e in events] != [(c['name'], c['durationMs']) for c in calls]:
        raise ValueError('Cannot align tool events and responses')
    waves = Counter()
    seen = defaultdict(set)
    queries = set()
    p = Counter(wall_ms=out['wallMs'], searches=0, queries=0, dup_query=0, extracts=0,
                docs=0, extracted=0, repeat=0, changed=0, missing_goal=0, near_floor=0)
    for event, call in zip(events, calls):
        if call['name'] == 'you-search':
            waves[event['turn']] += 1
            p['searches'] += 1
            query = ' '.join(call['arguments']['query'].split())
            if not query or not call['arguments']['intent'].strip():
                raise ValueError('Missing search terms or intent')
            p['queries'] += 1
            p['dup_query'] += query in queries
            queries.add(query)
            continue
        p['extracts'] += 1
        for doc in (call['structuredContent'] or {}).get('results', []):
            p['docs'] += 1
            if not doc.get('extracted') or not doc.get('markdown'):
                continue
            p['extracted'] += 1
            url = doc.get('url')
            goal = ' '.join((doc.get('document_intent') or '').split())
            if not goal or not url:
                p['missing_goal'] += 1
                continue
            if seen[url]:
                p['repeat' if goal in seen[url] else 'changed'] += 1
            seen[url].add(goal)
            score = doc.get('intent_match_score')
            if score is not None and .41 <= score < .46:
                p['near_floor'] += 1
    p['waves'] = len(waves)
    p['parallel'] = sum(n > 1 for n in waves.values())
    return dict(p)


def analyze(files):
    arms = defaultdict(set)
    cells = defaultdict(dict)
    for path in files:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                model, arm, root, band = (row[k] for k in ('model', 'arm', 'root', 'band'))
                if arm not in {'I', 'R', 'P', 'C'} or not model or not root or band not in {'light', 'deep'}:
                    raise ValueError('Invalid model, arm, root or band')
                cell = cells[model, band, root, row.get('attempt', 1)]
                if arm in cell:
                    raise ValueError('Duplicate attempt for one arm')
                arms[model].add(arm)
                cell[arm] = profile(row['outcome'])
    totals = defaultdict(Counter)
    for (model, band, _, _), cell in cells.items():
        matched = {'I', 'P'} <= arms[model] and cell.keys() == arms[model]
        for arm, counts in cell.items():
            for scope in (('all', 'matched') if matched else ('all',)):
                totals[model, band, arm, scope].update(counts, n=1)
    return [dict(model=m, band=b, arm=a, scope=s, **counts)
            for (m, b, a, s), counts in sorted(totals.items())]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    rows = analyze(parser.parse_args().files)
    if not rows:
        parser.error('No completed traces')
    print(json.dumps({'profiles': rows}, indent=2))
