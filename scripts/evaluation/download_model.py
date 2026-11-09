"""Download a model from the Hugging Face Hub at a fixed commit and check every file against the Hub.

    python scripts/evaluation/download_model.py declare-lab/trustalign_llama3_8b \
        /data/t_2014041/models/trustalign_llama3_8b --revision 44cdf0daafc255499efa337b7fb16d1662a8b243

For step 15's reference row: Trust-Align's released Llama-3-8B (SFT then DPO, their DPO
checkpoint-90). Run it on a node that reaches the Hub; where huggingface.co is blocked, set
HF_ENDPOINT=https://hf-mirror.com (huggingface_hub reads it). Needs only huggingface_hub, which
the trust_eval and trust_align environments have.

The files are written into OUT_DIR itself, not the Hugging Face cache in the home directory. An
OUT_DIR that already has files is refused unless --resume is given (a download cut off halfway:
complete files are skipped). Afterwards every file's size, and the sha256 of every large (LFS)
file, is compared with what the Hub lists for that commit; a mismatch exits with status 1.
--exclude PATTERN (repeatable, fnmatch on the file's path in the repository) leaves files out, e.g. the pickled
copies of weights a repository also has as safetensors: --exclude "*.bin" (sentence-transformers/gtr-t5-xxl).

Downloading is the one step that must go online: HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE, which the commands that
load models export, are dropped for this process only (the shell keeps them), before huggingface_hub reads them.
"""
import argparse
import fnmatch
import hashlib
import os
import sys


def _version(text):
    return tuple(int(x) for x in text.split(".")[:2] if x.isdigit())


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


OFFLINE = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def online(environ=os.environ):
    """Drop the offline switches from `environ`; the names of those that were set."""
    return [name for name in OFFLINE if environ.pop(name, None) is not None]


def excluded(path, patterns):
    """Does a file's path in the repository match one of the --exclude patterns?"""
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo", help="the Hub repository, e.g. declare-lab/trustalign_llama3_8b")
    parser.add_argument("out_dir", help="directory to write the model into")
    parser.add_argument("--revision", required=True, help="the commit to download (full hash)")
    parser.add_argument("--resume", action="store_true", help="go on with a download cut off in OUT_DIR")
    parser.add_argument("--exclude", action="append", default=[], metavar="PATTERN",
                        help="leave out the files whose path matches (fnmatch), e.g. '*.bin'; repeatable")
    args = parser.parse_args(argv)

    if os.path.isdir(args.out_dir) and os.listdir(args.out_dir) and not args.resume:
        print(f"ERROR: {args.out_dir} already has files; --resume to go on with a cut-off download")
        return 1
    dropped = online()
    if dropped:
        print(f"note: {', '.join(dropped)} dropped for this download only (the shell keeps them)")
    import huggingface_hub
    from huggingface_hub import HfApi, snapshot_download

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    try:
        info = HfApi().model_info(args.repo, revision=args.revision, files_metadata=True)
    except OSError as error:            # requests' connection and HTTP errors, huggingface_hub's offline error
        print(f"ERROR: cannot reach {endpoint} ({type(error).__name__}: {error}). "
              "Where huggingface.co is blocked, set HF_ENDPOINT=https://hf-mirror.com")
        return 1
    if info.sha != args.revision:
        print(f"ERROR: the Hub gives commit {info.sha} for revision {args.revision}; pass the full hash")
        return 1
    files = {s.rfilename: s for s in info.siblings if not excluded(s.rfilename, args.exclude)}
    left_out = sorted(s.rfilename for s in info.siblings if excluded(s.rfilename, args.exclude))
    total = sum(s.size or 0 for s in files.values())
    print(f"{args.repo} @ {info.sha} from {endpoint}: {len(files)} files, {total / 1e9:.1f} GB -> {args.out_dir}"
          + (f"; left out: {', '.join(left_out)}" if left_out else ""))

    kwargs = {}
    if _version(huggingface_hub.__version__) < (0, 23):
        kwargs["local_dir_use_symlinks"] = False     # older versions link large files into ~/.cache
    if args.exclude:
        kwargs["ignore_patterns"] = list(args.exclude)
    snapshot_download(args.repo, revision=args.revision, local_dir=args.out_dir, **kwargs)

    bad = 0
    for name, s in sorted(files.items()):
        path = os.path.join(args.out_dir, name)
        if not os.path.isfile(path):
            print(f"  MISSING  {name}")
            bad += 1
            continue
        size = os.path.getsize(path)
        if s.size is not None and size != s.size:
            print(f"  SIZE     {name}: {size} bytes, the Hub has {s.size}")
            bad += 1
            continue
        if s.lfs is not None:
            want = s.lfs["sha256"] if isinstance(s.lfs, dict) else s.lfs.sha256   # a dict before 0.21
            if _sha256(path) != want:
                print(f"  SHA256   {name}: differs from the Hub's {want}")
                bad += 1
                continue
            print(f"  ok       {name} (sha256)")
        else:
            print(f"  ok       {name}")
    if bad:
        print(f"{bad} file(s) wrong: delete them and run again with --resume")
        return 1
    with open(os.path.join(args.out_dir, "download_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"repo: {args.repo}\nrevision: {info.sha}\nendpoint: {endpoint}\n"
                f"huggingface_hub: {huggingface_hub.__version__}\n"
                + (f"left out: {', '.join(left_out)}\n" if left_out else ""))
    print(f"all {len(files)} files match the Hub; {args.out_dir}/download_info.txt written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
