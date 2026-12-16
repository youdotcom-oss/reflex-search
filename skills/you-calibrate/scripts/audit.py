"""Offline model+harness diagnostics. No prompt, URL, grade or task ID in output."""
import argparse,json,sqlite3
from collections import Counter,defaultdict
from pathlib import Path

FIELDS='waves searches parallel branches queries dup_query intent_same intent_pair lag known follow late hard wide read uptake took_other ended_read answer past_answer stop past_stop unknown extracts docs extracted changed repeat missing_goal near_floor one_wave no_docs cap wall_ms'.split()

def norm(x):
    return ' '.join(x.split()) if isinstance(x,str) else ''

def profile(out):
    events=[a for a in out['trajectory'] if a['type']=='tool_call' and a['name'] in ('you-search','you-extract')]
    calls=out['reflexCalls']
    if [(a['name'],a['durationMs']) for a in events]!=[(c['name'],c['durationMs']) for c in calls]:
        raise ValueError('Cannot align tool events and responses')
    waves=defaultdict(list);seen={};queries=set();p=Counter(dict.fromkeys(FIELDS,0))
    p['wall_ms']=out['wallMs'];p['cap']=int(out['turns']>=15)
    for ev,c in zip(events,calls):waves[ev['turn']].append(c)
    prior_intent='';pending=None
    for turn,batch in sorted(waves.items()):
        searches=[];urls=set();new=[]
        for c in batch:
            a=c['arguments'];s=c['structuredContent'] or {}
            if c['name']=='you-search':
                searches.append((a,s));continue
            p['extracts']+=1
            for doc in s.get('results') or []:
                p['docs']+=1;url=doc.get('url');goal=norm(doc.get('document_intent'))
                if url:urls.add(url)
                if not doc.get('extracted') or not doc.get('markdown'):continue
                p['extracted']+=1
                if not goal or not url:p['missing_goal']+=1;continue
                if url in seen:p['repeat' if goal in seen[url] else 'changed']+=1
                new.append((url,goal))
                score=doc.get('intent_match_score')
                if score is not None and .41<=score<.46:p['near_floor']+=1
        for url,goal in new:seen.setdefault(url,set()).add(goal)
        if pending and urls:
            pending['urls'].update(urls)
        if not searches:continue
        if pending:finish(p,pending,True)
        pending=None;p['waves']+=1;p['searches']+=len(searches)
        if len(searches)>1:p['parallel']+=1
        batchq=set()
        for a,s in searches:
            subs=a.get('sub_queries');subs=subs if isinstance(subs,list) else [];p['branches']+=len(subs)
            for q in subs:
                q=norm(q.get('query') if isinstance(q,dict) else q)
                if q:p['queries']+=1;p['dup_query']+=int(q in queries);batchq.add(q)
            r=s.get('round')
            if not s.get('next_step'):p['unknown']+=1
            if r is not None:
                p['known']+=1;p['late']+=int(r>=3);p['lag']+=int(r<min(15,p['waves']));p['follow']+=int(p['waves']>1)
                if r>=2 and str(s.get('perceived_difficulty')).lower()=='hard':
                    p['hard']+=1;p['wide']+=int(len(subs)>7)
        queries.update(batchq)
        if len(searches)!=1:prior_intent='';continue
        a,s=searches[0];intent=norm(a.get('intent'))
        if prior_intent and intent:p['intent_pair']+=1;p['intent_same']+=int(prior_intent==intent)
        prior_intent=intent
        pending=dict(hint=s.get('next_step'),rec=set(s.get('recommended_extract_urls') or []),urls=set())
    if pending:finish(p,pending,False)
    p['one_wave']=int(p['waves']==1);p['no_docs']=int(not p['extracted'])
    return dict(p)

def finish(p,w,more):
    h=w['hint']
    if h=='read' and w['rec']:
        p['read']+=1;p['uptake']+=int(bool(w['rec']&w['urls']))
        p['took_other']+=int(bool(w['urls']) and not w['rec']&w['urls'])
        p['ended_read']+=int(not more and not w['urls'])
    if h in ('answer','stop'):
        p[h]+=1;p['past_'+h]+=int(more)

def analyze(files):
    db=sqlite3.connect(':memory:');db.execute('pragma temp_store=memory')
    db.execute('create table runs(model,arm,root,band,'+','.join(FIELDS)+', primary key(model,arm,root))')
    for path in files:
        with path.open() as f:
            for line in f:
                r=json.loads(line)
                if 'model' in r:
                    model,arm,root,band=(r[k] for k in ('model','arm','root','band'))
                else:
                    _,_,arm,model,_,root,_=r['trialKey'].split('|')
                    band='deep' if r['task']['source'] in ('fabv2','medbrowsecomp','draco') else 'light'
                if arm not in ('I','R','P','A','B','C') or not model or not root or band not in ('light','deep'):raise ValueError('bad key')
                p=profile(r['outcome']);row=[model,arm,root,band]+[p[k] for k in FIELDS]
                db.execute('insert into runs values ('+','.join('?'*len(row))+')',row)
    labels={r[0] for r in db.execute('select distinct arm from runs')}
    arms='ABRC' if labels.intersection('ABC') else 'IRP'
    if not labels.issubset(set(arms)):raise ValueError('Cannot mix experiment layouts')
    db.row_factory=sqlite3.Row
    sums=','.join(f'sum({k}) as {k}' for k in FIELDS)
    out=[]
    for scope,cond in [('all','1'),('matched',f'(model,root,band) in (select model,root,band from runs group by model,root,band having count(*)={len(arms)})')]:
        sql=f'select model,arm,band,count(*) n,{sums} from runs where {cond} group by model,arm,band order by model,arm,band'
        out.extend(dict(r,scope=scope) for r in db.execute(sql))
    db.close();return out

def preflight(rows):
    reports={}
    corrected=any(r['arm'] in 'ABC' for r in rows)
    for m in sorted({r['model'] for r in rows}):
        arms={a:Counter() for a in ('ABRC' if corrected else 'IRP')}
        for r in rows:
            if r['model']==m and r['scope']=='matched':
                arms[r['arm']].update({k:r[k] for k in ['lag','follow','n','parallel','unknown']})
        i=arms['B' if corrected else 'I']+arms['R'];p=arms['C' if corrected else 'P']
        if not p['n']:status='missing_matched_controls'
        elif not min(i['follow'],p['follow']):status='missing_followups'
        elif bool(i['lag'])!=bool(p['lag']):status='review_round_asymmetry'
        elif i['lag']+p['lag']:status='review_round_lag'
        else:status='verify_fixed_input_parity'
        reports[m]={'status':status,'arms':arms}
    return reports

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('files',nargs='+',type=Path)
    rows=analyze(ap.parse_args().files)
    if not rows:ap.error('No completed traces')
    print(json.dumps({'preflight':preflight(rows),'profiles':rows},indent=2))
