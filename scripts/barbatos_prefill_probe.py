import json, sys, time, urllib.request

FILLER = ("The quarterly maintenance review covers the Dalton office systems. "
          "Each workstation runs the same baseline image, updates are staged on "
          "Tuesday nights, and the backup verification report is filed before "
          "Friday close of business. Exceptions are logged with a reason code. ")

def stream_ttft(port, repeats=120):
    payload = {"model": "inkling2-mini",
               "messages": [{"role": "system", "content": FILLER * repeats},
                            {"role": "user", "content": "According to the review notes above, on which night are updates staged? Answer in one short sentence."}],
               "temperature": 0, "max_tokens": 60, "stream": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    start = time.perf_counter(); ttft = None; text = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try: obj = json.loads(data)
            except json.JSONDecodeError: continue
            ch = obj.get("choices") or []
            if not ch: continue
            piece = (ch[0].get("delta", {}).get("content") or ch[0].get("delta", {}).get("reasoning_content") or "")
            if piece:
                if ttft is None: ttft = time.perf_counter() - start
                text.append(piece)
    return ttft, time.perf_counter() - start, "".join(text)[-80:]

port = int(sys.argv[1]); reps = int(sys.argv[2]) if len(sys.argv) > 2 else 120
t, tot, tail = stream_ttft(port, reps)
print(f"port={port} filler_x{reps} ttft={t:.2f}s total={tot:.2f}s tail={tail!r}")
