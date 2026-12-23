"""Opt-in NemoClaw deployment on the Omarchy workstation's local Docker engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import secrets
from string import Template
import subprocess
import sys
import tempfile
import uuid

from assistant import cli, inference_bridge, vllm

VERSION = "v0.1.1"
ARCHIVE = f"nemoclaw-{VERSION}-linux_amd64.tar.gz"
DOWNLOAD = f"https://github.com/NVIDIA/NemoClaw/releases/download/{VERSION}/{ARCHIVE}"
SHA256 = "cf0044749f2bac50da7fd47aa5f1d618bf14b910dbd2db47eceb945313e8cdd3"
IMAGE = ("ghcr.io/nvidia/nemoclaw/v1/openclaw@sha256:"
         "046b8eacfdadd1b5da2b39a5e0156d2648123fba9872e92265df9368815d97a6")
ENGINE = "unix:///var/run/docker.sock"
ROOT = cli.STATE.resolve() / "nemoclaw"
BUNDLE = ROOT / VERSION
BIN = BUNDLE / "dist/linux_amd64/bin/nemoclaw"
STATE = ROOT / "state"
CONFIG = ROOT / "deployment.yaml"
RESULT = ROOT / "apply.json"
TEMPLATE = cli.LAB.parent / "config/nemoclaw.yaml.in"


def install():
    docker = ["docker", "--host", ENGINE]
    subprocess.run([*docker, "version"], check=True)
    if not BIN.is_file():
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            archive = Path(tmp) / ARCHIVE
            subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https",
                            "-fL", "--retry", "2", "-o", str(archive), DOWNLOAD], check=True)
            digest = hashlib.sha256()
            with archive.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
            if digest.hexdigest() != SHA256:
                raise ValueError("NemoClaw archive checksum mismatch. Nothing extracted.")
            unpack = Path(tmp) / "bundle"
            unpack.mkdir()
            subprocess.run(["tar", "-xzf", str(archive), "-C", str(unpack)], check=True)
            if not (unpack / BIN.relative_to(BUNDLE)).is_file():
                raise ValueError("Unexpected NemoClaw bundle layout.")
            unpack.rename(BUNDLE)
    subprocess.run([str(BIN), "--version"], check=True)
    subprocess.run([*docker, "pull", IMAGE], check=True)


def render(uid):
    host, port = inference_bridge.ADDRESS
    return Template(TEMPLATE.read_text()).substitute(
        uid=uid, engine=ENGINE, network=inference_bridge.NETWORK,
        endpoint=f"http://{host}:{port}/v1", image=IMAGE, model=vllm.MODEL)


def private_value(path, generate=None):
    if generate and not path.exists():
        with path.open("x") as output:
            os.fchmod(output.fileno(), 0o600)
            output.write(generate() + "\n")
    value = path.read_text().strip()
    if not value or path.stat().st_mode & 0o077:
        raise ValueError(f"Check contents and owner-only permissions for {path}.")
    return value


def config():
    uid = private_value(ROOT / "uid", lambda: str(uuid.uuid4()))
    return render(uuid.UUID(uid))


def run(*args, **kwargs):
    env = os.environ.copy()
    env["PATH"] = f"{BIN.parent}{os.pathsep}{env['PATH']}"
    env.pop("FORGE_INFERENCE_KEY", None)
    if args[0] in ("plan", "apply") and "--destroy" not in args:
        env["FORGE_INFERENCE_KEY"] = private_value(ROOT / "key", lambda: secrets.token_urlsafe(32))
    return subprocess.run([str(BIN), *args], check=True, env=env, text=True, **kwargs)


def deployment(action):
    yaml = config()
    if action == "plan":
        if not CONFIG.exists():
            with CONFIG.open("x") as output:
                output.write(yaml)
        print(f"Review {CONFIG} and the plan below before apply.", file=sys.stderr)
    if not CONFIG.exists() or CONFIG.read_text() != yaml:
        raise ValueError("Missing or changed deployment. Review the saved YAML and ./lab nemo config "
                         "before running ./lab nemo plan.")
    args = [action, "-o", "json", "--progress", "off", "--state-dir", str(STATE), str(CONFIG)]
    if action == "plan":
        run(*args)
        return
    # A failed update must never leave an old runtime ID selected for ask.
    RESULT.unlink(missing_ok=True)
    result = run(*args, stdout=subprocess.PIPE)
    info = json.loads(result.stdout)
    if info.get("outcome") != "succeeded":
        raise ValueError(f"Apply did not succeed. Preserve {STATE} for recovery.")
    with RESULT.open("x") as output:
        output.write(result.stdout)
    print("Applied. Run ./lab nemo status, then verify inference with ./lab nemo ask.")


def ask(question):
    if question == "-":
        question = sys.stdin.read(1802)
        if len(question) > 1801:
            raise ValueError("Input exceeds 1,800 characters.")
    question = question.strip()
    if not 1 <= len(question) <= 1800:
        raise ValueError("Enter a question of 1–1,800 characters.")
    if not RESULT.exists() or not (ROOT / "key").exists():
        raise ValueError("No successful local deployment. Check ./lab nemo plan and ./lab nemo apply.")
    info = json.loads(RESULT.read_text())
    agent = info["agents"]["assistant"]
    ids = [agent["agent"], agent["runtimeId"]]
    if info.get("outcome") != "succeeded" or not all(isinstance(s, str) and s.strip() for s in ids):
        raise ValueError("No active assistant in the last apply result.")
    key = private_value(ROOT / "key")
    vllm.check()
    with inference_bridge.serve(key):
        result = run("osh", "--state-dir", str(STATE), "--", "sandbox", "exec",
                     "-n", "assistant", "--no-tty", "--", "fabric-agent-ctl", "invoke",
                     "--agent", ids[0], "--runtime-id", ids[1], "--input", "-",
                     input=json.dumps(question) + "\n", stdout=subprocess.PIPE, timeout=300)
    reply = json.loads(result.stdout)
    if reply.get("status") != "succeeded" or reply["result"].get("status") != "succeeded":
        raise ValueError("Agent invocation failed. Check OpenShell diagnostics before retrying.")
    answer = cli.plain(reply["result"]["output"]["response"])
    if not answer:
        raise ValueError("Empty response from OpenClaw.")
    print(answer)


def main():
    parser = argparse.ArgumentParser(prog="./lab nemo", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("config", help="render private deployment YAML without a cluster or credentials")
    commands.add_parser("install", help="install the verified Linux bundle and pull the OpenClaw image")
    plan = commands.add_parser("plan", help="preview the managed Docker gateway and isolated sandbox")
    plan.add_argument("--destroy", action="store_true", help="preview removal instead")
    commands.add_parser("apply", help="provision or update from the reviewed configuration")
    commands.add_parser("status", help="list OpenShell sandboxes")
    commands.add_parser("ask", help="invoke the sandbox via vLLM").add_argument("question", nargs="+")
    remove = commands.add_parser("destroy", help="remove the deployment including sandbox files")
    remove.add_argument("--confirm", required=True, action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.action != "config" and (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise ValueError("Run on the x86_64 Omarchy workstation. ./lab nemo config works offline.")
    if args.action != "config" and os.geteuid() == 0:
        raise ValueError("Use the workstation owner's normal account with local Docker access.")
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.action == "config":
        print(config(), end="")
    elif args.action == "install":
        install()
    elif not BIN.is_file():
        raise ValueError("Install the bundled clients first with ./lab nemo install.")
    elif args.action == "status":
        run("osh", "--state-dir", str(STATE), "--", "sandbox", "list")
    elif args.action == "ask":
        ask(" ".join(args.question))
    elif args.action == "destroy" or (args.action == "plan" and args.destroy):
        preview = run("plan", "--destroy", "-o", "json", "--state-dir", str(STATE),
                      stdout=subprocess.PIPE)
        if args.action == "plan":
            print(preview.stdout, end="")
        elif json.loads(preview.stdout).get("complete") is True:
            run("destroy", "--state-dir", str(STATE))
            RESULT.unlink(missing_ok=True)
        else:
            raise ValueError("Incomplete removal plan. Check ./lab nemo plan --destroy.")
    else:
        deployment(args.action)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except subprocess.TimeoutExpired:
        raise SystemExit("Agent timed out. Check for side effects before retrying.")
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"Command failed ({error.returncode}). Check the output above and {ROOT}.")
    except (KeyError, AttributeError, TypeError, json.JSONDecodeError):
        raise SystemExit("Unexpected NemoClaw response. Inspect the private deployment state.")
    except (OSError, ValueError) as error:
        raise SystemExit(cli.plain(str(error)))
