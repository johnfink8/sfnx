"""Exercise mixed admission with barely enough pages for both requests."""
import json
import os
import subprocess
from pathlib import Path


def main():
    config = json.loads(Path("serve/sfnx-nano-mixed.json").read_text())
    args = config["args"]
    args[args.index("--max-context") + 1] = "196608"
    # Leave room for setup, a two-page writer and a 768-page prompt.
    env = {**os.environ, **config["env"], "FNX_KV_PAGES": "837"}
    command = ["bash", "tools/s27.sh", str(Path(config["exe"]).resolve()), "--serve", *args]
    with subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        assert proc.stdin and proc.stdout
        for line in proc.stdout:
            if line.startswith("READY"):
                break
        else:
            raise RuntimeError("engine exited before READY")
        writer = [1, 3] + [18677] * 480 + [
            19089, 2375, 1032, 1585, 1860, 47166, 142799, 58077,
            3309, 1327, 12878, 1046, 13228, 5693, 1046, 4,
        ]
        proc.stdin.write("BGEN 0 8192 temperature=0 " + ",".join(map(str, writer)) +
                         "\nBGEN 1 1 temperature=0 " + "34," * 196579 + "34\n")
        proc.stdin.flush()
        reading = complete = False
        decoded = 0
        for line in proc.stdout:
            if line.startswith(("ERR", "BDONE 0 ")):
                raise RuntimeError(line.strip())
            if line.startswith("BADM 0 1"):
                reading = True
            if reading and line.startswith("BT 0 "):
                decoded += 1
            if line.startswith("DONE 1 196580 "):
                complete = True
            if line.startswith("BADM 1 0"):
                proc.stdin.write("BSTOP 0\n")
                break
        proc.stdin.close()
        for line in proc.stdout:
            if line.startswith("ERR"):
                raise RuntimeError(line.strip())
        if proc.wait() or not complete or not decoded:
            raise RuntimeError(f"exit={proc.returncode}, complete={complete}, decoded={decoded}")
        print(f"196580-token read completed alongside {decoded} decode tokens")


if __name__ == "__main__":
    main()
