#!/usr/bin/env python3
"""由 v05 近邻关系判定构建 canonical 叶子 registry（same 并查集；hierarchical 挂父子）。"""
import json
from collections import defaultdict
from pathlib import Path

D=Path(r"I:\FacetMem\data\v05")
for ds in ("work","life"):
    rows=[l.split("\t") for l in (D/f"{ds}_leaf_vocab_v05.txt").read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
    info={r[0]:{"domains":r[1],"count":int(r[2])} for r in rows}; leaves=list(info)
    pairs=json.loads((D/f"{ds}_leaf_pairs_v05.json").read_text(encoding="utf-8"))["pairs"]
    js={x["id"]:x for x in json.loads((D/f"{ds}_leaf_fusion_judgments_v05.json").read_text(encoding="utf-8-sig"))["items"]}
    parent={l:l for l in leaves}
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb: parent[rb]=ra
    for p in pairs:
        if js[p["id"]]["verdict"]=="same": union(p["a"],p["b"])
    clusters=defaultdict(list)
    for l in leaves: clusters[find(l)].append(l)
    alias={}; canon=[]
    for members in clusters.values():
        if len(members)==1: c=members[0]
        else:
            # canonical：count 最大，其次更短、再字典序；其余做 alias
            c=sorted(members,key=lambda x:(-info[x]["count"],len(x),x))[0]
            for m in members:
                if m!=c: alias[m]=c
        canon.append({"name":c,"members":sorted(members),"domains":sorted({d for m in members for d in info[m]["domains"].split("/")}),"count":sum(info[m]["count"] for m in members)})
    hier=[]
    for p in pairs:
        if js[p["id"]]["verdict"]=="hierarchical":
            hier.append({"parent":p["a"],"child":p["b"],"reason":js[p["id"]].get("reason","")})
    reg={"schema":"facetmem.leaf_registry.v1","dataset":ds,"status":"draft",
         "generated_from":"v05 leaf vocab + BGE nearest pairs >=.75 + LLM relation judgments",
         "leaf_count_before":len(leaves),"canonical_count":len(clusters),"alias_count":len(alias),
         "aliases":dict(sorted(alias.items())),"hierarchical":hier,
         "canonical_leaves":sorted(canon,key=lambda x:x["name"])}
    (D/f"{ds}_leaf_registry_v05.json").write_text(json.dumps(reg,ensure_ascii=False,indent=1),encoding="utf-8")
    print(ds,"before",len(leaves),"canonical",len(clusters),"merges",len(leaves)-len(clusters),"aliases",len(alias),"hier",len(hier))
    for a,c in alias.items(): print("  alias:",a,"->",c)
