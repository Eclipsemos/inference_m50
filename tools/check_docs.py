"""Check project Markdown links, headings and reachability without a network."""

from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\(([^)\s]+)\)")
HEADING = re.compile(r"^#{1,6}\s+(.+)$")


def scan(source):
    """Read inline links and ATX headings outside fenced examples."""
    anchors = set()
    links = []
    fence = None
    for number, line in enumerate(source.splitlines(), 1):
        text = line.lstrip()
        if fence:
            if text.rstrip() == fence:
                fence = None
            continue
        if match := re.match(r"^(`{3,}|~{3,})", text):
            fence = match[1]
            continue
        if match := HEADING.match(line):
            # GitHub keeps hyphens, underscores and Unicode letters in anchors.
            slug = re.sub(r"[^\w -]", "", match[1].lower()).replace(" ", "-")
            anchor = slug
            i = 0
            while anchor in anchors:
                i += 1
                anchor = f"{slug}-{i}"
            anchors.add(anchor)
        for target in LINK.findall(re.sub(r"`[^`]*`", "", line)):
            if not urlsplit(target).scheme and not target.startswith("//"):
                links.append((number, target))
    return anchors, links, fence


def main():
    raw = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    )
    files = {p for p in raw.decode("utf-8").split("\0") if p and (ROOT / p).is_file()}
    folders = {str(parent) for p in files for parent in PurePosixPath(p).parents}
    pages = {
        p: scan((ROOT / p).read_text(encoding="utf-8"))
        for p in sorted(files)
        if p.endswith(".md")
    }
    edges = {p: set() for p in pages}
    errors = []
    count = 0
    for path, (_, links, unclosed) in pages.items():
        if unclosed:
            errors.append(f"{path}: unclosed code fence")
        for number, target in links:
            count += 1
            url = urlsplit(target)
            dest = (
                posixpath.normpath(
                    posixpath.join(posixpath.dirname(path), unquote(url.path))
                )
                if url.path
                else path
            )
            if dest in folders:
                dest = posixpath.join(dest, "README.md")
                if dest not in pages:
                    continue
            if dest not in files:
                errors.append(f"{path}:{number}: missing target {target}")
            elif dest in pages:
                edges[path].add(dest)
                if url.fragment and unquote(url.fragment) not in pages[dest][0]:
                    errors.append(f"{path}:{number}: unknown heading {target}")
    seen = set()
    todo = ["README.md"]
    while todo:
        page = todo.pop()
        if page not in seen:
            seen.add(page)
            todo.extend(edges.get(page, ()))
    errors.extend(
        f"{p}: unreachable from README.md" for p in sorted(pages.keys() - seen)
    )
    print(f"{len(pages)} pages, {count} internal links, {len(errors)} errors")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
