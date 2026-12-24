#!/usr/bin/env python3
"""blind mention→anchor candidates：top5/10 覆盖统计 + 输出候选表给别人选。"""
import json
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

D=Path(r"I:\FacetMem\data\v05")
qs={x["qid"]:x for x in json.loads((D/"anchor_questions_v2.json").read_text(encoding="utf-8"))["items"]}
pred={x["qid"]:x for x in json.loads((D/"anchor_questions_v2_anchor_parse.json").read_text(encoding="utf-8"))["items"]}
model=TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", cache_dir=r"I:\dsh\memory\models")
def emb(xs):
 a=np.array(list(model.embed(xs)),dtype=np.float32); a/=np.linalg.norm(a,axis=1,keepdims=True); return a
eps=json.loads((D/"life_episodes_v05.json").read_text(encoding="utf-8"))
msgs={r["id"]:r for r in (json.loads(l) for l in (D/"life_faceted_threads.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
recs=[json.loads(l) for l in (D/"work_faceted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
byid={r["id"]:r for r in recs}
Ltexts=[e["topic"]+"\n"+"\n".join(msgs[i]["text"] for i in e["ids"]) for e in eps]
Wtexts=[r["text"] for r in recs]; WTtexts=[r["axes"]["event"]["topics"][0]+"\n"+r["text"] for r in recs]
out=[]; stat={"life":{}, "work":{}}
LE=emb(Ltexts); WE=emb(Wtexts); WTE=emb(WTtexts)
for qid,q in qs.items():
    mention=pred[qid]["anchor_mention"]
    if q["dataset"]=="life":
        sim=(emb([mention])@LE.T)[0]; order=np.argsort(-sim)[:10]; cands=eps
        g=set(q["anchor_episode_ids"]); rank=next((i+1 for i,j in enumerate(np.argsort(-sim)) if eps[j]["episode_id"] in g),None)
        candlist=[{"key":eps[j]["episode_id"],"topic":eps[j]["topic"],"time":eps[j]["start"],"snippet":msgs[eps[j]["ids"][0]]["text"][:160],"score":round(float(sim[j]),3)} for j in order]
    else:
        sim=(emb([mention])@WE.T)[0]; simt=(emb([mention])@WTE.T)[0]
        orderw=list(dict.fromkeys(list(np.argsort(-sim)[:8])+list(np.argsort(-simt)[:8])))
        g=q["anchor_id"]; rank=next((i+1 for i,j in enumerate(np.argsort(-sim)) if recs[j]["id"]==g),None)
        orderw=orderw[:10] if len(orderw)>10 else orderw
        # 把 blind parser 的 leaf_candidates 对应的文档也纳入候选池
        lc=set(json.loads((D/"anchor_questions_v2_parsed.json").read_text(encoding="utf-8"))["items"][0]["constraints"].get("leaf_candidates", [])) if False else set(next(x for x in json.loads((D/"anchor_questions_v2_parsed.json").read_text(encoding="utf-8"))["items"] if x["qid"]==qid)["constraints"].get("leaf_candidates") or [])
        for i,r in enumerate(recs):
            if r["axes"]["event"]["topics"][0] in lc and i not in orderw: orderw.append(i)
        candlist=[{"key":str(recs[j]["id"]),"topic":recs[j]["axes"]["event"]["topics"][0],"time":recs[j]["ts"],"snippet":recs[j]["text"][:160],"score":round(float(max(sim[j],simt[j])),3)} for j in orderw]
        # top5 union check separately
        union5={recs[j]["id"] for j in list(np.argsort(-sim)[:5])+list(np.argsort(-simt)[:5])}
        stat["work"].setdefault("union5",0); stat["work"]["union5"] += g in union5
        print(qid,"work rank(text)",rank,"in union5",g in union5,"in_pool",any(recs[j]["id"]==g for j in orderw),"pool",len(orderw))
    if q["dataset"]=="life": print(qid,"life rank(alltext)",rank,"top10",rank is not None and rank<=10)
    out.append({"qid":qid,"dataset":q["dataset"],"mention":mention,"relation":q["relation"],"candidates":candlist})
(D/"anchor_v2_resolution_candidates.json").write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding="utf-8")
print("wrote",len(out),"items")
