#!/usr/bin/env python3
"""多层粒度 1.0：从 tag store 构建可导航 DAG（阶段→场景/thread→叶子→记忆 + domain 横切）。
注意：work 的“阶段”是月占位、life 的 thread 作为对话段；不是完整的语义阶段图。
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

D=Path(r"I:\FacetMem\data\v05")
records=[json.loads(l) for l in (D/"tag_store_v05.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
out={}
for ds in ("work","life"):
    recs=[r for r in records if r["dataset"]==ds]; nodes=set(); edges=set()
    def node(t,id): return f"{t}:{id}"; 
    for r in recs:
        phase=r["axes"]["time"].get("month") if ds=="work" else r["axes"]["time"].get("date")
        phase_key=("month" if ds=="work" else "day",phase)
        seconds=[r["thread_id"]] if ds=="life" else (r["axes"].get("scene") or [])
        for leaf in r["canonical_leaves"]:
            nodes.add(node("leaf",leaf)); nodes.add(node(phase_key[0],phase_key[1])); edges.add((node(phase_key[0],phase_key[1]),node("leaf",leaf)))
            for s in seconds:
                nodes.add(node("scene" if ds=="work" else "thread",s)); edges.add((node("scene" if ds=="work" else "thread",s),node("leaf",leaf)))
                edges.add((node(phase_key[0],phase_key[1]),node("scene" if ds=="work" else "thread",s)))
            for dom in r["axes"]["event"].get("domains",[]):
                nodes.add(node("domain",dom)); edges.add((node("domain",dom),node("leaf",leaf)))
            mem=node("memory",f"{ds}:{r['id']}"); nodes.add(mem); edges.add((node("leaf",leaf),mem))
    # multi-parent leaves (only incoming parent types besides memory)
    parents=defaultdict(set)
    for a,b in edges:
        if a.startswith(("month:","day:","scene:","thread:","domain:")) and b.startswith("leaf:"): parents[b].add(a)
    bytype=Counter(n.split(":",1)[0] for n in nodes)
    etype=Counter(f"{a.split(':',1)[0]}->{b.split(':',1)[0]}" for a,b in edges)
    # 每个叶子的父节点按类型计数；类型之间各有一个父是结构必然，算不上多归属。
    pt=defaultdict(lambda: defaultdict(set))
    for k,v in parents.items():
        for x in v: pt[k][x.split(":",1)[0]].add(x)
    multi_same={k:{t:len(vv) for t,vv in d.items() if len(vv)>1} for k,d in pt.items() if any(len(vv)>1 for vv in d.values())}
    multi_by_type=Counter()
    for k,d in multi_same.items():
        for t in d: multi_by_type[t]+=1
    multi={k:parents[k] for k in multi_same}
    stats={"levels":(["month","scene","leaf","memory"] if ds=="work" else ["day","thread","leaf","memory"]),
           "nodes":len(nodes),"nodes_by_type":dict(bytype),"edges":len(edges),"edges_by_type":dict(etype),
           "leaves_total":bytype.get("leaf",0),
           "leaves_with_multi_same_type_parent":len(multi_same),
           "multi_same_type_counts":dict(multi_by_type),
           "top_multi_parent":[(k,len(v),sorted(v)[:6]) for k,v in sorted(multi.items(),key=lambda kv:-len(kv[1]))[:8]]}
    out[ds]=stats
    print("\n==",ds); print(json.dumps(stats,ensure_ascii=False,indent=1))
    # save edges for inspection
    (D/f"hierarchy_edges_{ds}.json").write_text(json.dumps(sorted([list(e) for e in edges],key=lambda x:(x[0],x[1])),ensure_ascii=False,indent=1),encoding="utf-8")
(D/"hierarchy_v05.json").write_text(json.dumps({"note":"多层粒度1.0：month/day占位，不是语义阶段；见 docs/research/v0.6-multilevel-graph.md","datasets":out},ensure_ascii=False,indent=1),encoding="utf-8")
