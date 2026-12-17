"""Gate for the multi-snapshot engine change: run with the feature off (mode ref), again off (ref2, repeatability),
then on (mode on). Part A: 72 requests over branching/rewinding/edited long chats, 3 chats at once. Part B: GSM8K-150
behind a long shared instruction block so partial resumes happen, 4 at once. Greedy, fixed seed."""
import json, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
U="http://127.0.0.1:30000/v1/chat/completions"
def call(msgs, max_tokens=64, effort="low"):
    body={"model":"qwen4","messages":msgs,"max_tokens":max_tokens,"temperature":0,"seed":7,"reasoning_effort":effort}
    r=json.load(urllib.request.urlopen(urllib.request.Request(U,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=1800))
    m=r["choices"][0]["message"]; tf=r.get("tensorfold",{})
    return (m.get("reasoning_content") or "")+"|"+(m.get("content") or ""), tf.get("cached",0), r["usage"]["prompt_tokens"], tf.get("prefill_s",0)
mode=sys.argv[1]; out={}; t0=time.time()
fill=lambda tag,n: " ".join(f"{tag} record {i}: code {i*7919%1000}, bay {i%41}, weight {i*31%97} kg, the parcel waits on the dock." for i in range(n))
def chat(c):
    r=random.Random(c); n=r.choice([500,900,1400,2000]); res=[]
    sysm={"role":"system","content":"Answer in one short sentence.\n"+fill(f"C{c}",n)}
    hist=[sysm]
    for t in range(4):
        hist+= [{"role":"user","content":f"What is the code of record {r.randint(1,n-1)}?"},{"role":"assistant","content":f"It is {r.randint(0,999)}."}]
    steps=[]
    for k in range(24):
        kind=r.choice(["branch","branch","rewind","edit","extend","same"])
        if kind=="branch": m=hist+[{"role":"user","content":f"What is the bay of record {r.randint(1,n-1)}?"}]
        elif kind=="rewind": cut=1+2*r.randint(0,3); m=hist[:cut]+[{"role":"user","content":f"What is the weight of record {r.randint(1,n-1)}?"}]
        elif kind=="edit":
            c0=sysm["content"]; p=r.randint(len(c0)//10,len(c0)-10); m=[{"role":"system","content":c0[:p]+" (note) "+c0[p:]}]+hist[1:]+[{"role":"user","content":f"What is the bay of record {r.randint(1,n-1)}?"}]
        elif kind=="extend":
            hist=hist+[{"role":"user","content":f"And the code of record {r.randint(1,n-1)}?"},{"role":"assistant","content":f"It is {r.randint(0,999)}."}]; m=hist+[{"role":"user","content":"Which record did I ask about last?"}]
        else: m=hist+[{"role":"user","content":"What is the code of record 3?"}]
        txt,cached,prompt,pre=call(m); res.append((f"A{c}.{k}.{kind}",txt,cached,prompt,pre))
    return res
with ThreadPoolExecutor(3) as ex: allr=[x for r in ex.map(chat, range(3)) for x in r]
for name,txt,cached,prompt,pre in allr: out[name]=txt
print("part A: %d requests, prompt tokens %d, reused %d (%.0f%%), prefill %.1f s"%(len(allr),sum(x[3] for x in allr),sum(x[2] for x in allr),100*sum(x[2] for x in allr)/sum(x[3] for x in allr),sum(x[4] for x in allr)), flush=True)
rows=[json.loads(l) for l in open("/home/serverdestroyers/nvfp2/gsm8k_test.jsonl")][:150]
rules="You solve arithmetic word problems. Work step by step, then give the final line as `#### <number>`.\nReference tables (not needed for most problems):\n"+fill("T",330)
def g(i):
    txt,cached,prompt,pre=call([{"role":"system","content":rules},{"role":"user","content":rows[i]["question"]}], max_tokens=1200, effort="low")
    return i,txt,cached
with ThreadPoolExecutor(4) as ex: gr=list(ex.map(g, range(150)))
num=lambda s: (re.findall(r"-?\d[\d,]*\.?\d*", s.replace("$","")) or ["x"])[-1].replace(",","").rstrip(".")
ok=0
for i,txt,cached in gr:
    out[f"G{i}"]=txt; ans=txt.split("|",1)[1]; m=re.search(r"####\s*(.+)", ans); got=num(m.group(1) if m else ans); want=num(rows[i]["answer"].split("####")[-1])
    try: ok+= abs(float(got)-float(want))<1e-6
    except ValueError: pass
print("part B: GSM8K-150 correct %d/150, requests that resumed partway %d, %.0f s total"%(ok,sum(1 for x in gr if x[2]>0),time.time()-t0), flush=True)
json.dump(out,open(f"gate_{mode}.json","w"))
if mode!="ref":
    ref=json.load(open("gate_ref.json")); bad=[k for k in ref if ref[k]!=out.get(k)]
    print(f"compared with gate_ref.json: {len(ref)-len(bad)}/{len(ref)} outputs identical; different: {bad[:12]}")
