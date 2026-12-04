"""Build a platform-specific application lock from acquired and validated wheels."""

from __future__ import annotations

import argparse
from pathlib import Path

from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name

from scripts.create_platform_lock import _read_wheel, guard_path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def roots() -> list[Requirement]:
    document = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = document["project"]
    specs = [*project["dependencies"], *project["optional-dependencies"]["dev"], *document["build-system"]["requires"]]
    for name in ("requirements-app.txt", "requirements-app-test.txt"):
        specs.extend(
            line.strip() for line in (ROOT / name).read_text().splitlines() if line.strip() and not line.startswith("#")
        )
    specs.extend(("pip>=25.3", "ruff==0.17.5"))
    return [Requirement(item) for item in specs]


def make_lock(wheelhouse: Path, output: Path, *, required: list[Requirement] | None = None) -> None:
    guard_path(wheelhouse)
    guard_path(output)
    versions, graph, digests = {}, {}, {}
    for wheel in sorted(wheelhouse.glob("*.whl")):
        name, version, dependencies, digest = _read_wheel(wheel, set(sys_tags()))
        if name in versions:
            raise ValueError(f"Expected exactly one compatible wheel per distribution: {name}")
        versions[name], graph[name], digests[name] = version, dependencies, digest
    processed = set()

    def visit(req: Requirement, extras: set[str]) -> None:
        if req.marker and not any(req.marker.evaluate({"extra": e}) for e in extras | {""}):
            return
        name = canonicalize_name(req.name)
        if name not in versions or versions[name] not in req.specifier:
            raise ValueError(f"Missing or incompatible wheel for {req}")
        key = (name, frozenset(req.extras))
        if key in processed:
            return
        processed.add(key)
        for dependency in graph[name]:
            visit(dependency, set(req.extras))

    for root in roots() if required is None else required:
        visit(root, set())
    if {name for name, _ in processed} != set(versions):
        raise ValueError("Wheelhouse contains distributions outside the resolved application dependency closure")
    rows = [f"{name}=={versions[name]} --hash=sha256:{digests[name]}" for name in sorted(versions)]
    with output.open("x", encoding="utf-8") as f:
        f.write(
            "# Exact acquired compatible application wheels; installation and audit required.\n"
            + "\n".join(rows)
            + "\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--wheelhouse", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--roots-file", type=Path, help="Explicit verified upstream build roots; default is full app")
    args = parser.parse_args()
    if args.inputs and not args.wheelhouse and not args.output and not args.roots_file:
        guard_path(args.inputs)
        with args.inputs.open("x", encoding="utf-8") as f:
            f.write("\n".join(str(req) for req in roots()) + "\n")
    elif args.wheelhouse and args.output and not args.inputs:
        required = None
        if args.roots_file:
            guard_path(args.roots_file)
            required = [Requirement(line) for line in args.roots_file.read_text().splitlines() if line.strip()]
            if not required or any(req.url for req in required):
                parser.error("build roots must be nonempty index requirements")
        make_lock(args.wheelhouse, args.output, required=required)
    else:
        parser.error("provide --inputs or --wheelhouse and --output")


if __name__ == "__main__":
    main()
