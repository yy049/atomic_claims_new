"""The Trust-Align code we run without copying it into this repository, pinned to one commit.

    python scripts/common/trust_align_pin.py --repo /data/t_2014041/25_yy/projects/trust-align \\
        trust_align/dpo.py trust_align/utils.py trust_align/training_configs/deepspeed_zero3.yaml

Exit status 1, with the reasons, when the repository holding those files is not at
configs/default.yaml trust_align.commit, or one of them is missing or differs from that commit
(files git does not track are not looked at). scripts/train/train_sft.sh and train_dpo.sh run it
before training; check_dpo_data.py (the scripts it reads the chat template from) and trust_score.py
(the prompt files) call `problems`, and trust_score.py records where trust_eval is installed with
`commit_of`.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402


def _git(where, *args):
    """git in `where`, without the optional index refresh: the checkout is only read."""
    return subprocess.run(["git", "--no-optional-locks", "-C", where, *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def commit_of(path):
    """(commit, files changed against it) of the git checkout holding `path`; None outside git."""
    where = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    try:
        return (_git(where, "rev-parse", "HEAD"),
                _git(where, "status", "--porcelain", "--untracked-files=no", "--", os.path.abspath(path)).splitlines())
    except (OSError, subprocess.CalledProcessError):
        return None


def problems(paths, commit):
    """Why the files or directories at `paths` are not those of `commit`, as messages; [] when they are."""
    found = []
    for path in paths:
        if not os.path.exists(path):
            found.append(f"{path} 不存在")
            continue
        state = commit_of(path)
        if state is None:
            found.append(f"{path} 不在 git 仓库里，核对不了它的提交")
            continue
        head, changed = state
        if head != commit:
            found.append(f"{path} 所在的仓库在提交 {head[:7]}，不是钉住的 {commit[:7]}（configs/default.yaml trust_align.commit）")
        if changed:
            found.append(f"{path} 和提交 {head[:7]} 里的不一样（{changed[0].strip()} 等 {len(changed)} 个文件）")
    return list(dict.fromkeys(found))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", help="files the caller uses, relative to --repo")
    parser.add_argument("--repo", required=True, help="the Trust-Align checkout")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    commit = load_config(args.config, args.set)["trust_align"]["commit"]
    found = problems([os.path.join(args.repo, name) for name in args.files], commit)
    for problem in found:
        print(f"ERROR: Trust-Align: {problem}", file=sys.stderr)
    if not found:
        print(f"trust-align {commit[:7]}：{len(args.files)} 个文件和钉住的提交一致")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
