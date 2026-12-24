#!/usr/bin/env python3
"""Check a running Glimmer engine for mistakes that no error message shows.

    scripts/check_release.py                   all but crowd
    scripts/check_release.py --only reuse
    scripts/check_release.py --only crowd      40 requests at once
    scripts/check_release.py --only copy       fills every slot first, about two minutes

  reuse   A question behind a partly cached text must get the right answer.
  share   New chats with the same long start must reuse it.
  stop    A `stop` string ends the answer, streamed or not.
  cancel  The engine stops working within a second after a client goes away.
  crowd   More requests than slots: all of them must finish.
  copy    A chat that copies its start from a chat still writing must still call its tool,
          on slots that have held long chats.

Needs an engine that nobody else is using, because `cancel` waits for it to be idle. Every check
takes cached chats out of some slots, and `crowd` and `copy` out of all of them. The
next message in such a chat is slower, once. Exits with 1 if a check fails.
"""

import argparse
import http.client
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

WORDS = (
    "ledger river stone copper signal window orbit maple anchor violet harbor lantern pepper "
    "marble falcon garden ticket saddle velvet candle bridge timber pocket mirror planet button "
    "feather carbon basket tunnel whistle meadow"
).split()
STORY = "Write a very long, detailed story of at least 3500 words about a lighthouse keeper."


class Engine:
    def __init__(self, port, model):
        self.port, self.model = port, model

    def get(self, path):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", path)
        reply = json.loads(conn.getresponse().read())
        conn.close()
        return reply

    def open(self, text, max_tokens, **extra):
        body = {
            "model": self.model,
            "temperature": 0,
            "reasoning_effort": "none",
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": text}],
            **extra,
        }
        headers = {"Content-Type": "application/json", "X-Basalt-TIR": "off"}
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        return conn, conn.getresponse()

    def ask(self, text, max_tokens, **extra):
        """The answer, why it ended, and the usage."""
        conn, reply = self.open(text, max_tokens, **extra)
        raw = reply.read().decode()
        conn.close()
        if reply.status != 200:
            raise RuntimeError(f"HTTP {reply.status}: {raw[:200]}")
        if not extra.get("stream"):
            data = json.loads(raw)
            choice = data["choices"][0]
            return choice["message"].get("content") or "", choice["finish_reason"], data["usage"]
        answer, finish, usage = "", None, {}
        for line in raw.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            data = json.loads(line[6:])
            if data.get("error"):
                raise RuntimeError(str(data["error"])[:200])
            usage = data.get("usage") or usage
            for choice in data.get("choices") or []:
                answer += choice["delta"].get("content") or ""
                finish = choice.get("finish_reason") or finish
        return answer, finish, usage

    def turns(self):
        """How many turns are open, still read their prompt, and write."""
        health = self.get("/health")
        return [health[f"{kind}_turns"] for kind in ("active", "prefilling", "decoding")]


def notes(title, words):
    return f"{title} notes: " + " ".join(words)


def plain(text):
    return " ".join(text.lower().replace(",", " ").replace(".", " ").split())


def cached_tokens(usage):
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0


def check_reuse(engine, trials):
    """One text continued in three ways, the last one branching off earliest.

    The sizes matter. The first chat runs a few thousand tokens past the shared part, so the
    second one takes over its slot. The question then needs rows that the second chat may have
    overwritten or never received. On 64d4a40, 4 of 5 such answers were wrong. An engine may
    also reuse nothing here and read the text again.
    """
    shared, earlier, extra, needle = 5440, 3420, 3580, 2600
    rng = random.Random(time.time_ns())
    task = (
        "\n\nTask: find the words 'station Kestrel' above and repeat the next 12 words exactly, "
        "nothing else."
    )
    good = True
    for trial in range(trials):
        words = [rng.choice(WORDS) for _ in range(shared + extra)]
        words[needle - 2 : needle + 12] = ["station", "Kestrel", *rng.sample(WORDS, 12)]
        # The model sometimes stops a word early or repeats the two search words. A wrong cache
        # garbles the start.
        want = " ".join(words[needle : needle + 8])
        first, other = (f"{rng.randrange(10**9)} {rng.randrange(10**9)}" for _ in range(2))
        engine.ask(notes(first, words) + "\nReply with ok.", 4)
        engine.ask(notes(first, words[:shared]) + "\nReply with ok.", 4)
        right = {}
        for kind, title in (("branch", first), ("again", first), ("cold", other)):
            answer, _, usage = engine.ask(notes(title, words[:earlier]) + task, 48)
            reused, prompt = cached_tokens(usage), usage["prompt_tokens"]
            right[kind] = want in plain(answer) and (kind != "again" or reused > 0.9 * prompt)
            print(
                f"  {trial + 1} {kind:6} {'ok   ' if right[kind] else 'WRONG'} "
                f"{reused} of {prompt} tokens reused"
            )
            if not right[kind]:
                print(f"      wanted {want}\n      got    {plain(answer)[:120]}")
        if not right["cold"]:
            print("      wrong with nothing cached too, so this try does not count")
        good &= all(right.values()) or not right["cold"]
    return good


def check_share(engine, _trials):
    """New chats that begin with the same long text must not read it all again."""
    rng = random.Random(time.time_ns())
    start = notes(f"{rng.randrange(10**9)}", [rng.choice(WORDS) for _ in range(7000)])
    good = True
    whole = 0
    for chat in range(4):
        reused = []
        text = f"{start}\n\nChat {chat}. Reply with ok."
        for turn in range(3):
            answer, _, usage = engine.ask(text, 8)
            reused.append(cached_tokens(usage))
            whole = max(whole, usage["prompt_tokens"])
            text += f"\n{answer}\nTurn {turn + 2}. Reply with ok."
        # A new chat may step back by one window (2,048 tokens) for the drafter.
        ok = (chat == 0 or reused[0] > whole - 2500) and min(reused[1:]) > whole - 2500
        good &= ok
        print(f"  chat {chat + 1} {'ok   ' if ok else 'WRONG'} reused {reused} of about {whole}")
    return good


def check_stop(engine, _trials):
    count = (
        "Count from one to twelve in lowercase English words separated by spaces. "
        "Output only the words."
    )
    good = True
    for stream in (False, True):
        extra = {"stream": True, "stream_options": {"include_usage": True}} if stream else {}
        answer, finish, usage = engine.ask(count, 120, stop=["seven"], **extra)
        ok = answer.split() == "one two three four five six".split() and finish == "stop"
        good &= ok
        kind = "stream" if stream else "whole"
        tokens = usage.get("completion_tokens")
        print(f"  {kind:6} {'ok   ' if ok else 'WRONG'} {answer!r}, {finish}, {tokens} tokens")
    return good


def check_cancel(engine, _trials):
    good = True
    long_text = " ".join(random.Random(time.time_ns()).choices(WORDS, k=40_000))
    for kind, text in (("writing", STORY), ("reading", f"{long_text}\n\n{STORY}")):
        if any(engine.turns()):
            print("  the engine is busy with other requests; try again later")
            return False
        conn, reply = engine.open(text, 1500, stream=True)
        deadline, in_time = time.time() + 5, False
        while not in_time and time.time() < deadline:
            _, reading, writing = engine.turns()
            in_time = bool(writing if kind == "writing" else reading and not writing)
        reply.close()
        conn.close()
        left, idle_after = time.time(), None
        while idle_after is None and time.time() - left < 60:
            time.sleep(0.05)
            if not any(engine.turns()):
                idle_after = time.time() - left
        ok = in_time and idle_after is not None and idle_after < 1
        good &= ok
        took = "over 60" if idle_after is None else f"{idle_after:.2f}"
        note = "" if in_time else f" (never seen {kind}, so this tested nothing)"
        print(f"  while {kind} {'ok   ' if ok else 'WRONG'} idle after {took} s{note}")
    return good


def check_crowd(engine, _trials):
    total = 40

    def one(i):
        try:
            text = f"Repeat this number and nothing else: {1000 + 37 * i}"
            return str(1000 + 37 * i) in engine.ask(text, 16)[0]
        except (OSError, RuntimeError, ValueError) as err:
            return f"{err}"

    started = time.time()
    with ThreadPoolExecutor(total) as pool:
        results = list(pool.map(one, range(total)))
    good = results.count(True)
    print(f"  {good} of {total} right in {time.time() - started:.1f} s")
    for problem in sorted({r for r in results if isinstance(r, str)}):
        print(f"  {results.count(problem)} x {problem[:160]}")
    return good == total


LIST_DIR = {
    "type": "function",
    "function": {
        "name": "list_dir",
        "description": "List a directory.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def check_copy(engine, _trials):
    """A fresh engine hides this. Before 242f68d a copy into a slot that had held another chat
    went wrong about one time in six, and every other check here still passed."""
    rounds, fillers = 10, 36
    rng = random.Random(time.time())

    def words(count):
        return " ".join(rng.choice(WORDS) for _ in range(count))

    def user(text):
        return {"role": "user", "content": text}

    def post(messages, max_tokens, **extra):
        body = {
            "model": engine.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": messages,
            **extra,
        }
        headers = {"Content-Type": "application/json"}
        conn = http.client.HTTPConnection("127.0.0.1", engine.port, timeout=300)
        conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        reply = conn.getresponse()
        raw = reply.read().decode()
        conn.close()
        if reply.status != 200:
            raise RuntimeError(f"HTTP {reply.status}: {raw[:200]}")
        return json.loads(raw)

    def called_its_tool(reply):
        calls = reply["choices"][0]["message"].get("tool_calls") or []
        try:
            return bool(calls) and all(
                "path" in json.loads(call["function"]["arguments"]) for call in calls
            )
        except (ValueError, TypeError):
            return False

    # Long chats in every slot, so each later copy lands on rows of another text.
    fill = [
        f"Filler {i} {time.time()}: {words(7000)}\nReply with one word."
        for i in range(fillers)
    ]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda text: post([user(text)], 24), fill))

    copied, wrong = 0, []
    for number in range(rounds):
        system = {
            "role": "system",
            "content": "You review code. Use the tool to look at files before you answer. "
            "Always start by listing the directory you were given.\n"
            f"Notes {number} {time.time()}: {words(2500)}",
        }
        with ThreadPoolExecutor(5) as pool:
            essay = [system, user("Write a 1200 word essay about rivers.")]
            writer = pool.submit(post, essay, 500)
            time.sleep(1.5)
            readers = [
                pool.submit(
                    post,
                    [system, user(f"Review the directory src/part{i}. Start now.")],
                    2000,
                    tools=[LIST_DIR],
                )
                for i in range(4)
            ]
            writer.result()
            for reader in readers:
                reply = reader.result()
                if cached_tokens(reply["usage"]) < 1000:
                    continue  # The writer had finished, so this chat copied nothing.
                copied += 1
                if not called_its_tool(reply):
                    choice = reply["choices"][0]
                    said = plain(choice["message"].get("content") or "")[:80]
                    wrong.append(f"{choice['finish_reason']}: {said}")
    print(f"  {copied - len(wrong)} of {copied} chats that copied their start called the tool")
    for problem in wrong[:5]:
        print(f"  WRONG {problem}")
    if copied < 2 * rounds:
        print("  too few chats copied, so this tested little")
        return False
    # Read from scratch, such a chat skips its tool call well under once in a hundred.
    return len(wrong) <= 1


CHECKS = {
    "reuse": check_reuse,
    "share": check_share,
    "stop": check_stop,
    "cancel": check_cancel,
    "crowd": check_crowd,
    "copy": check_copy,
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, default=8019)
    parser.add_argument("--model", default="glimmer-1.5-abliterated")
    parser.add_argument("--trials", type=int, default=6, help="for reuse (default 6)")
    parser.add_argument("--only", choices=CHECKS, action="append")
    args = parser.parse_args()

    engine = Engine(args.port, args.model)
    print("build", engine.get("/health").get("build_git_sha"))
    failed = []
    for name in args.only or ("reuse", "share", "stop", "cancel"):
        print(name)
        if not CHECKS[name](engine, args.trials):
            failed.append(name)
    print("failed: " + ", ".join(failed) if failed else "all passed")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
