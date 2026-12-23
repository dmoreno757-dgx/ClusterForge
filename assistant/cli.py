"""Terminal chat, operator-selected evidence and opt-in metadata tracing."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid
from urllib.request import Request

from assistant import agents, desk, vllm
import monitor

LAB = Path(__file__).resolve().parents[1] / "lab"
STATE = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "omarchy-hpc"
ROUTER = "http://127.0.0.1:4000/v1/chat/completions"

def manage(args):
    if args.action == "new":
        print(agents.create(args.name, args.source))
    elif args.action == "show":
        print(json.dumps(agents.load(args.name), indent=2))
    else:
        for directory in (agents.BUILTINS, agents.USER_DIR):
            for path in sorted(directory.glob("*.json")):
                if agents.NAME.fullmatch(path.stem):
                    print(f"{path.stem:20} {path}")

def messages_for(profile, evidence, history, question):
    system = (desk.GUIDE + "\n" + profile["instructions"]
              + "\nOnly the evidence below describes this turn. Ignore previous readings. "
              "Demo data is fictional. Missing, null and expired readings are unknown. "
              "If source is none, give general advice only.\n" + json.dumps(evidence))
    return [{"role": "system", "content": system}, *history, {"role": "user", "content": question}]

def complete(args, messages):
    if args.backend == "desk":
        result = subprocess.run(monitor.DESK + ["ask"], input=json.dumps(messages, ensure_ascii=False),
                                text=True, capture_output=True, check=True, timeout=260)
        return result.stdout
    if args.backend == "ollama":
        return desk.infer(messages, model=args.model or desk.MODEL)
    url, model = ((vllm.URL + "/chat/completions", vllm.MODEL) if args.backend == "vllm"
                  else (ROUTER, "clusterforge"))
    body = {"model": args.model or model, "messages": messages,
            "max_tokens": 460, "temperature": 0.2, "stream": False}
    request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with desk.LOCAL.open(request, timeout=230) as response:
        return json.load(response)["choices"][0]["message"]["content"]

def plain(text):
    # Model output is terminal text, even if it contains escape sequences.
    if not isinstance(text, str):
        raise ValueError("Expected a text response.")
    return "".join(c for c in text if c.isprintable() or c in "\n\t").strip()

def record(event):
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(STATE / "agent-audit.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a") as stream:
        stream.write(json.dumps(event) + "\n")

def trace(event):
    # Construct a new payload. No profile names, instructions, prompts, values or answers.
    from langsmith import Client
    client = Client(auto_batch_tracing=False)
    client.create_run(name="ClusterForge CLI", run_type="chain", project_name="ClusterForge",
                      id=event["id"], start_time=dt.datetime.fromisoformat(event["start"]),
                      end_time=dt.datetime.fromisoformat(event["end"]),
                      inputs={key: event[key] for key in ("backend", "context", "readers")},
                      outputs={"status": event["status"]})

def turn(args, profile, history, question):
    if not 1 <= len(question) <= 1800:
        raise ValueError("Enter a question of 1–1,800 characters.")
    event = {"id": str(uuid.uuid4()), "start": dt.datetime.now(dt.timezone.utc).isoformat(),
             "agent": args.agent, "backend": args.backend, "context": args.context,
             "readers": [], "status": "failed"}
    try:
        evidence = agents.observe(profile, args.context, event["readers"])
        if args.preview:
            print(json.dumps({"instructions": profile["instructions"], "evidence": evidence}, indent=2))
            event["status"] = "preview"
            return
        if evidence["source"] != "none":
            print("Evidence  " + json.dumps(evidence), file=sys.stderr)
        try:
            answer = plain(complete(args, messages_for(profile, evidence, history, question)))
        except (OSError, IndexError, KeyError, AttributeError, TypeError, json.JSONDecodeError) as error:
            service = {"ollama": "Ollama on 127.0.0.1:11434 and the installed model",
                       "vllm": "./lab vllm check and the running Slurm job",
                       "desk": "the deployed desk and ./lab status",
                       "switchyard": "Switchyard on 127.0.0.1:4000 and its route"}
            raise ValueError("Inference failed. Check " + service[args.backend] + ".") from error
        if not answer:
            raise ValueError("Empty response from the model.")
        print(answer)
        history.extend([{"role": "user", "content": question[:500]},
                        {"role": "assistant", "content": answer[:800]}])
        del history[:-4]
        event["status"] = "ok"
    finally:
        event["end"] = dt.datetime.now(dt.timezone.utc).isoformat()
        try:
            record(event)
        except OSError as error:
            raise ValueError(f"Could not append the CLI audit record under {STATE}.") from error
        if args.langsmith:
            try:
                trace(event)
            except Exception:
                print("LangSmith export failed. Check the SDK, project access and key.", file=sys.stderr)

def chat(args):
    profile = agents.load(args.agent)
    if args.model and (args.backend == "desk" or not re.fullmatch(r"[\w./:-]{1,128}", args.model)):
        raise ValueError("--model accepts a host Ollama model, vLLM model or Switchyard route.")
    if args.langsmith and (args.preview or not os.environ.get("LANGSMITH_API_KEY")):
        raise ValueError("--langsmith requires LANGSMITH_API_KEY and a model request.")
    if args.context is None:
        args.context = "live" if args.backend == "desk" else "none"
    if not profile["read"]:
        args.context = "none"
    if args.command == "ask":
        question = " ".join(args.question).strip()
        if question == "-":
            raw = sys.stdin.read(1802)
            if len(raw) > 1801:
                raise ValueError("Input exceeds 1,800 characters.")
            question = raw.strip()
        if not question and not args.preview:
            raise ValueError('Use ./lab ask "your question", ./lab ask - for stdin or ./lab llm.')
    if args.context == "live" or (args.backend == "desk" and not args.preview):
        try:
            subprocess.run([str(LAB), "check"], check=True, timeout=30)
        except subprocess.SubprocessError as error:
            raise ValueError("The default desk needs the enrolled Omarchy lab. "
                             "For laptop chat use ./lab llm --backend ollama. "
                             "For an offline preview use ./lab ask --agent queue --context demo --preview.") from error
    if args.command == "ask":
        turn(args, profile, [], question or "Preview")
        return
    print(f"ClusterForge · {args.agent} · {args.backend} · {args.context} · /clear or /exit")
    history = []
    while True:
        try:
            question = input("> ").strip()
        except EOFError:
            return
        if question in ("/exit", "/quit"):
            return
        if question == "/clear":
            history.clear()
        elif question:
            turn(args, profile, history, question)

def main():
    parser = argparse.ArgumentParser(prog="./lab")
    commands = parser.add_subparsers(dest="command", required=True)
    admin = commands.add_parser("agents").add_subparsers(dest="action", required=True)
    admin.add_parser("list")
    admin.add_parser("show").add_argument("name")
    new = admin.add_parser("new")
    new.add_argument("name")
    new.add_argument("--from", dest="source", default="lab")
    for name in ("ask", "llm"):
        command = commands.add_parser(name)
        command.add_argument("--agent", default="lab")
        command.add_argument("--context", choices=("live", "none", "demo"),
                             help="default live on desk, none on host backends")
        command.add_argument("--backend", choices=("desk", "ollama", "switchyard", "vllm"), default="desk")
        command.add_argument("--model", help="host Ollama model, vLLM model or Switchyard route")
        command.add_argument("--langsmith", action="store_true", help="export metadata to LangSmith")
        if name == "ask":
            command.add_argument("--preview", action="store_true", help="show evidence without inference")
            command.add_argument("question", nargs="*")
        else:
            command.set_defaults(preview=False)
    args = parser.parse_args()
    if args.command == "agents":
        manage(args)
    else:
        chat(args)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except FileExistsError:
        raise SystemExit("Agent already exists. Choose a new name.")
    except subprocess.SubprocessError:
        raise SystemExit("Lab connection failed. Check ./lab status and refresh the code with ./lab assistant.")
    except (OSError, KeyError, IndexError, AttributeError, TypeError):
        raise SystemExit("Check your agent and audit paths, local service and model or route.")
    except ValueError as error:
        raise SystemExit(plain(str(error)))
