"""Verify wheel and sdist payloads against source. Run after python -m build."""

import base64
import csv
import hashlib
import io
import re
import tarfile
import zipfile
from configparser import ConfigParser
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "dgscriptguard"
LEGACY = "vllm_language_guard"
SCRIPTS = {
    "dgscriptguard": "dgscriptguard.cli:main",
    "vllm-language-guard": "vllm_language_guard.cli:main",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def safe(name):
    p = PurePosixPath(name)
    require(
        not p.is_absolute()
        and ".." not in p.parts
        and "\\" not in name
        and "__pycache__" not in p.parts
        and not p.name.startswith(".env"),
        name,
    )


def check_docs():
    compose = (ROOT / "examples/docker-compose.yml").read_text(encoding="utf-8").rstrip()
    require(
        (ROOT / "README.ru.md").read_bytes() == (ROOT / "README.md").read_bytes(),
        "Keep README.ru.md in sync with the default Russian README.md",
    )
    for name in ("README.md", "README.en.md"):
        readme = (ROOT / name).read_text(encoding="utf-8")
        require(f"```yaml\n{compose}\n```" in readme, f"Compose example differs in {name}")
    for path in [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")]:
        text = path.read_text(encoding="utf-8")
        for url in re.findall(r"\]\(([^)]+)\)", text):
            if url.startswith(("#", "https://", "http://")):
                continue
            dest = (path.parent / url.split("#")[0]).resolve()
            require(
                dest.is_relative_to(ROOT) and dest.exists(), f"Broken link in {path.name}: {url}"
            )


def metadata(blob):
    message = BytesParser().parsebytes(blob)
    require(message["Name"] == PACKAGE, "Unexpected distribution name")
    require(message["License-Expression"] == "MIT", "Expected MIT license metadata")
    require(message["Description-Content-Type"].startswith("text/markdown"), "Expected Markdown")
    require(message["Version"], "No version")
    return message["Version"]


def check_wheel(path):
    expected = {
        f"{package}/{f.name}": f
        for package in (PACKAGE, LEGACY)
        for f in (ROOT / "src" / package).glob("*.py")
    }
    for package in (PACKAGE, LEGACY):
        for module in ("__init__", "cli", "policy", "processor", "kernels", "vocabulary"):
            require(f"{package}/{module}.py" in expected, f"Missing {package}.{module}")
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        require(len(names) == len(set(names)), "Duplicate wheel members")
        for name in names:
            safe(name)
        (info,) = [n[: -len("METADATA")] for n in names if n.endswith(".dist-info/METADATA")]
        version = metadata(wheel.read(info + "METADATA"))
        require(info == f"{PACKAGE}-{version}.dist-info/", "Metadata directory mismatch")
        allowed = {
            info + name
            for name in ("METADATA", "WHEEL", "entry_points.txt", "RECORD", "licenses/LICENSE")
        }
        require(set(names) == set(expected) | allowed, "Unexpected wheel contents")
        entries = ConfigParser(interpolation=None)
        entries.optionxform = str
        entries.read_string(wheel.read(info + "entry_points.txt").decode("utf-8"))
        require(entries.sections() == ["console_scripts"], "Unexpected entry point group")
        require(dict(entries["console_scripts"]) == SCRIPTS, "Missing or unexpected CLI")
        for name, src in expected.items():
            require(wheel.read(name) == src.read_bytes(), name)
        require(
            wheel.read(info + "licenses/LICENSE") == (ROOT / "LICENSE").read_bytes(),
            "License mismatch",
        )
        record = info + "RECORD"
        tracked = set()
        for name, digest, size in csv.reader(io.StringIO(wheel.read(record).decode())):
            require(name not in tracked and name in names, name)
            tracked.add(name)
            if name == record:
                require(not digest and not size, "RECORD may not hash itself")
                continue
            data = wheel.read(name)
            h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            require(digest == "sha256=" + h and int(size) == len(data), name)
        require(tracked == set(names), "Missing RECORD entries")
    return version


def check_sdist(path, version):
    expected = {"pyproject.toml", "LICENSE", ".gitignore", ".dockerignore"}
    expected.add("examples/docker-compose.yml")
    expected.update(p.name for p in ROOT.glob("*.md"))
    for d in ("src", "benchmarks", "tests", "examples", "docs", "scripts"):
        for p in (ROOT / d).rglob("*"):
            if p.is_file() and (
                p.suffix in (".py", ".md", ".json", ".svg") or p.name == "Dockerfile"
            ):
                expected.add(p.relative_to(ROOT).as_posix())
    tracked = set()
    with tarfile.open(path, "r:gz") as archive:
        for item in archive:
            safe(item.name)
            require(item.isfile(), item.name)
            folder, short = item.name.split("/", 1)
            require(folder == f"{PACKAGE}-{version}" and short not in tracked, item.name)
            tracked.add(short)
            data = archive.extractfile(item).read()
            if short == "PKG-INFO":
                require(metadata(data) == version, "Source version mismatch")
            else:
                require(short in expected and data == (ROOT / short).read_bytes(), short)
    require(tracked == expected | {"PKG-INFO"}, f"Incomplete sdist: {expected - tracked}")


def main():
    (wheel,) = (ROOT / "dist").glob("*.whl")
    (source,) = (ROOT / "dist").glob("*.tar.gz")
    check_docs()
    version = check_wheel(wheel)
    check_sdist(source, version)
    for artifact in (wheel, source):
        print(hashlib.sha256(artifact.read_bytes()).hexdigest(), artifact.name)


if __name__ == "__main__":
    main()
