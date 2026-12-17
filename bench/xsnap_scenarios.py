import json, time, urllib.request, sys, threading
U="http://127.0.0.1:30000/v1/chat/completions"
def call(msgs, max_tokens=48):
    body={"model":"qwen4","messages":msgs,"max_tokens":max_tokens,"temperature":0,"seed":7,"reasoning_effort":"low"}
    t0=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request(U,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=900))
    tf=r.get("tensorfold",{}); m=r["choices"][0]["message"]
    return dict(wall=round(time.time()-t0,2), prompt=r["usage"]["prompt_tokens"], cached=tf.get("cached"), prefill=round(tf.get("prefill_s",0),2)), (m.get("reasoning_content") or "")+"|"+(m.get("content") or "")
mode=sys.argv[1]; out={}
def rec(name, msgs, **kw):
    st,txt=call(msgs,**kw); out[name]=txt; print(f"{name:28} {st}  {txt[:50]!r}", flush=True)
filler=lambda tag,n: " ".join(f"{tag} entry {i}: item code {i*7919%1000}, shelf {i%37}, the quick brown fox jumps over the lazy dog." for i in range(n))
S={"role":"system","content":"You answer in one short sentence.\n"+filler("A",1300)}
H=[S,{"role":"user","content":"What is the item code of entry 5?"},{"role":"assistant","content":"The item code of entry 5 is 595."},
   {"role":"user","content":"And entry 6?"},{"role":"assistant","content":"The item code of entry 6 is 514."}]
q=lambda t: H+[{"role":"user","content":t}]
rec("1 cold Q1", q("What is the shelf of entry 40?"))
rec("2 branch Q2 (same history)", q("What is the item code of entry 12?"))
rec("3 branch Q1 again", q("What is the shelf of entry 40?"))
rec("4 regenerate Q2", q("What is the item code of entry 12?"))
H2=H[:3]+[{"role":"user","content":"Different second question: entry 7?"}]
rec("5 rewind to turn 1", H2)
S2={"role":"system","content":S["content"][:len(S["content"])*8//10]+" EDITED "+S["content"][len(S["content"])*8//10:]}
rec("6 history edited at 80%", [S2]+H[1:]+[{"role":"user","content":"What is the shelf of entry 40?"}])
rec("7 back to original Q1", q("What is the shelf of entry 40?"))
W=[{"role":"system","content":"You answer in one short sentence.\n"+filler("W",1300)}]
rec("8 warm-up (1 token)", W+[{"role":"user","content":"x"}], max_tokens=1)
rec("9 real message after warm", W+[{"role":"user","content":"What is the item code of entry 3?"}])
B=[{"role":"system","content":"You answer in one short sentence.\n"+filler("B",2600)}]
rec("10 other long chat cold", B+[{"role":"user","content":"What is the shelf of entry 9?"}])
rec("11 first chat again Q1", q("What is the shelf of entry 40?"))
res=[None]*3
def br(i): res[i]=call(q(f"What is the item code of entry {20+i}?"))
t0=time.time(); th=[threading.Thread(target=br,args=(i,)) for i in range(3)]; [t.start() for t in th]; [t.join() for t in th]
print("12 three parallel branches: wall %.2f"%(time.time()-t0), [r[0] for r in res]); 
for i in range(3): out[f"12.{i}"]=res[i][1]
json.dump(out, open(f"xsnap_{mode}.json","w"))
if mode!="ref":
    ref=json.load(open("xsnap_ref.json")); bad=[k for k in ref if ref[k]!=out.get(k)]
    print("OUTPUT CHECK vs reference engine:", "IDENTICAL on all %d outputs"%len(ref) if not bad else f"DIFFERENT on {bad}")
