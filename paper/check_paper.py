"""Static checks of the paper's sources, for machines without LaTeX, and of what ARR desk-rejects.

    python paper/check_paper.py            # draft: errors only; lists what is still open
    python paper/check_paper.py --final    # also fails while a \\todo or \\tbd is left

It does not replace a real compile: it knows nothing of macros, fonts or page counts.
"""
import argparse
import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent
MAIN = "main.tex"
# acl-org/acl-style-files, commit 24272820f6c457a34a6ac61d74b7488466175e41; ARR forbids modifying them
STYLE_FILES = {"acl.sty": "19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de",
               "acl_natbib.bst": "e332fd51dcea48e2a8a89754892c3cb99674a1cd70b527b661e9aaffc235e83c"}
IDENTIFYING = ("gitee", "letyygo", "t_2014041", "C3-H200", "tomsoly")     # would break anonymity
# words per section of the 8 counted pages, a rough budget with one figure and five tables
BUDGET = {"introduction": 700, "related": 550, "problem": 450, "method": 1000, "setup": 650, "results": 1600,
          "conclusion": 120}
INPUT = re.compile(r"\\input\{([^}]+)\}")
CITE = re.compile(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}")
LABEL = re.compile(r"\\label\{([^}]+)\}")
REF = re.compile(r"\\[a-z]*ref\{([^}]+)\}")
GRAPHICS = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
ENVIRONMENT = re.compile(r"\\(begin|end)\{([^}]+)\}")
OPEN_MARK = re.compile(r"\\todo\{|\\tbd\b")


def strip_comments(text):
    """The text without LaTeX comments (a % escaped by a backslash stays)."""
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines())


def expand(root, name, errors, seen):
    """The source with every \\input replaced by its file; files are collected in `seen`."""
    path = root / (name if name.endswith(".tex") else name + ".tex")
    if not path.is_file():
        errors.append(f"{name}：\\input 的文件不存在")
        return ""
    seen[path.relative_to(root).as_posix()] = None
    text = strip_comments(path.read_text(encoding="utf-8"))
    return INPUT.sub(lambda m: expand(root, m.group(1), errors, seen), text)


def balance_errors(name, text):
    """Unbalanced braces and environments of one file."""
    errors = []
    depth = 0
    for char in re.sub(r"\\[{}\\]", "", text):
        depth += (char == "{") - (char == "}")
        if depth < 0:
            break
    if depth:
        errors.append(f"{name}：花括号不配对")
    stack = []
    for kind, env in ENVIRONMENT.findall(text):
        if kind == "begin":
            stack.append(env)
        elif not stack or stack.pop() != env:
            errors.append(f"{name}：\\end{{{env}}} 对不上")
            break
    else:
        if stack:
            errors.append(f"{name}：\\begin{{{stack[-1]}}} 没有结束")
    return errors


def word_count(text):
    """Roughly the words a section prints: no commands, math or table cells' markup."""
    text = re.sub(r"\$[^$]*\$", " ", text)
    text = re.sub(r"\\(?:label|ref|citep?|input|begin|end|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}", " ", text)
    return len(re.findall(r"(?<![\\A-Za-z])[A-Za-z][A-Za-z'-]+", text))


def check(root=ROOT, final=False):
    """(errors, open markers per file, words per section) of the paper under `root`."""
    root = pathlib.Path(root)
    errors = []
    for name, digest in STYLE_FILES.items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            errors.append(f"{name}：不存在或被改过（ARR 不许改官方样式文件）")
    seen = {}
    source = expand(root, MAIN, errors, seen)
    if not re.search(r"\\usepackage\[review\]\{acl\}", source):
        errors.append(f"{MAIN}：投稿要用 \\usepackage[review]{{acl}}")
    bib = (root / "refs.bib").read_text(encoding="utf-8") if (root / "refs.bib").is_file() else ""
    keys = set(re.findall(r"^@\w+\{([^,\s]+),", bib, flags=re.M))
    cited = {key.strip() for group in CITE.findall(source) for key in group.split(",")}
    errors += [f"引用了 refs.bib 里没有的 {key}" for key in sorted(cited - keys)]
    labels = LABEL.findall(source)
    errors += [f"标签重复：{label}" for label in sorted({x for x in labels if labels.count(x) > 1})]
    errors += [f"引用了不存在的标签 {ref}" for ref in sorted(set(REF.findall(source)) - set(labels))]
    errors += [f"图不存在：{name}" for name in GRAPHICS.findall(source) if not (root / name).is_file()]
    positions = [(source.find(mark), mark) for mark in
                 (r"\section{Conclusion}", r"\section*{Limitations}", r"\bibliography{", r"\appendix")]
    missing = [mark for at, mark in positions if at < 0]
    errors += [f"缺 {mark}（ARR 缺 Limitations 会直接拒稿）" for mark in missing]
    if not missing and [at for at, _ in positions] != sorted(at for at, _ in positions):
        errors.append("顺序不对：应是结论、Limitations、参考文献、附录")
    still_open = {}
    for name in seen:
        text = (root / name).read_text(encoding="utf-8")
        body = strip_comments(text)
        errors += balance_errors(name, body)
        if re.search(r"[^\x00-\x7f]", text):
            errors.append(f"{name}：有非 ASCII 字符")
        lowered = text.lower()
        errors += [f"{name}：出现了能认出作者的 {word}" for word in IDENTIFYING if word.lower() in lowered]
        if name != "macros.tex" and OPEN_MARK.search(body):
            still_open[name] = len(OPEN_MARK.findall(body))
    errors += [f"refs.bib：出现了能认出作者的 {word}" for word in IDENTIFYING if word.lower() in bib.lower()]
    if final and still_open:
        errors.append(f"还有 {sum(still_open.values())} 处 \\todo / \\tbd 没填")
    words = {section: word_count(expand(root, f"sections/{section}", [], {})) for section in BUDGET}
    return errors, still_open, words


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", action="store_true", help="投稿前用：还有 \\todo、\\tbd 就算不过")
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    errors, still_open, words = check(args.root, args.final)
    print("| 节 | 词数 | 预算 |\n|---|---|---|")
    for section, budget in BUDGET.items():
        print(f"| {section} | {words[section]} | {budget} |")
    print(f"| 合计 | {sum(words.values())} | {sum(BUDGET.values())} |")
    if still_open:
        print(f"还没填的 \\todo、\\tbd：{sum(still_open.values())} 处，"
              + "、".join(f"{name} {count}" for name, count in still_open.items()))
    for error in errors:
        print("错误：" + error, file=sys.stderr)
    print("通过" if not errors else f"没通过：{len(errors)} 处错误")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
