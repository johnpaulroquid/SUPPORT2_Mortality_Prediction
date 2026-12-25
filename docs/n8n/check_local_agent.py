"""Check the local-model agent without n8n: same system prompt and tool description as the Ollama workflow, real FastAPI behind it.

Run from the repository root with the API (port 8000) and Ollama (port 11434, model qwen2.5:7b) running:
    python docs/n8n/check_local_agent.py "65 year old man with sepsis, no cancer."
"""
import json, urllib.request, sys
wf=json.load(open('docs/n8n/support2_agent_ollama.workflow.json'))
sysmsg=[n for n in wf['nodes'] if n['name']=='SUPPORT2 Agent'][0]['parameters']['options']['systemMessage']
desc=[n for n in wf['nodes'] if n['name']=='predict_risk'][0]['parameters']['toolDescription']
tools=[{"type":"function","function":{"name":"predict_risk","description":desc,"parameters":{"type":"object","properties":{"body":{"type":"object","description":"JSON body"}},"required":["body"]}}}]
def post(url,data):
    r=urllib.request.Request(url,json.dumps(data).encode(),{"content-type":"application/json"})
    try: return json.load(urllib.request.urlopen(r,timeout=300))
    except urllib.error.HTTPError as e: return {"status":e.code,"detail":json.load(e)}
def chat(msgs):
    return post("http://127.0.0.1:11434/api/chat",{"model":"qwen2.5:7b","messages":msgs,"tools":tools,"stream":False,"options":{"temperature":0,"num_ctx":8192}})["message"]
def run(user):
    msgs=[{"role":"system","content":sysmsg},{"role":"user","content":user}]
    for _ in range(4):
        m=chat(msgs); msgs.append(m)
        if not m.get("tool_calls"): return m["content"]
        for tc in m["tool_calls"]:
            args=tc["function"]["arguments"]; body=args.get("body",args)
            print("  TOOL CALL ->",json.dumps(body))
            out=post("http://localhost:8000/predict",body)
            msgs.append({"role":"tool","content":json.dumps(out)[:3000]})
    return "(no final answer)"
for q in sys.argv[1:]:
    print("USER:",q); print("ASSISTANT:",run(q),"\n")
