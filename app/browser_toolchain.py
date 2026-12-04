"""Verify official browser build inputs without changing the research wheel validator."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.tags import sys_tags

from scripts.create_platform_lock import MAX_EXPANDED_BYTES, MAX_MEMBER_BYTES, MAX_MEMBERS, _read_wheel, guard_path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

PLAYWRIGHT_VERSION = "1.65.3"
PLAYWRIGHT_SHA256 = "fbe0fd38372d3ca749f5d0b9fabfc4d7219312e22221d2f3c89bd0ba4ad144bf"
SOURCE_ROOT = f"playwright-{PLAYWRIGHT_VERSION}"
NODE_VERSION = "26.14.0"
NODE_SHA256 = "9d71dc178e15eb59247e7acfc863b1ad501d0c8feffbec81ff775d43cfb0e8f1"
NODE_ROOT = f"node-v{NODE_VERSION}-linux-x64"
# A separately authenticated native executable, never a wheel member. The wheel
# limits are unchanged. Bound this external archive and the one extracted ELF.
NODE_MEMBER_LIMIT = 256 * 1024 * 1024
SOURCE_ARCHIVE_LIMIT = 32 * 1024 * 1024
NODE_ARCHIVE_LIMIT = 64 * 1024 * 1024
CHUNK = 1024 * 1024


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive(path: Path, expected: str, limit: int) -> str:
    guard_path(path)
    if not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError("invalid or oversized input archive")
    digest = file_sha256(path)
    if digest != expected:
        raise ValueError("official archive SHA-256 mismatch")
    return digest


def members(archive: tarfile.TarFile, root: str, *, source: bool) -> dict[str, tarfile.TarInfo]:
    result = {}
    expanded = 0
    for entry in archive:
        name = entry.name.rstrip("/")
        if (
            not name
            or "\\" in name
            or any(part in ("", ".", "..") for part in name.split("/"))
            or name.split("/")[0] != root
            or name in result
            or len(name) > 1024
        ):
            raise ValueError("unsafe or duplicate archive path")
        if source and not (entry.isfile() or entry.isdir()):
            raise ValueError("source archive contains a nonregular member")
        if not source and not (entry.isfile() or entry.isdir() or entry.issym() or entry.islnk()):
            raise ValueError("unsupported Node archive member")
        # Only the exact named Node executable may exceed the wheel-member bound.
        limit = NODE_MEMBER_LIMIT if not source and name == f"{root}/bin/node" else MAX_MEMBER_BYTES
        expanded += entry.size
        if entry.size < 0 or entry.size > limit or expanded > MAX_EXPANDED_BYTES or len(result) >= MAX_MEMBERS:
            raise ValueError("archive expansion or member count limit exceeded")
        result[name] = entry
    return result


def read_metadata(archive: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    if not member.isfile() or member.size > CHUNK:
        raise ValueError("missing or oversized source metadata")
    stream = archive.extractfile(member)
    if stream is None:
        raise ValueError("cannot read source metadata")
    with stream:
        data = stream.read(CHUNK + 1)
    if len(data) != member.size:
        raise ValueError("source metadata size mismatch")
    return data


def source_requirements(path: Path) -> list[str]:
    verify_archive(path, PLAYWRIGHT_SHA256, SOURCE_ARCHIVE_LIMIT)
    with tarfile.open(path, "r:gz") as archive:
        inventory = members(archive, SOURCE_ROOT, source=True)
        metadata = BytesParser().parsebytes(read_metadata(archive, inventory[f"{SOURCE_ROOT}/PKG-INFO"]))
        if metadata.get("Name", "").lower() != "playwright" or metadata.get("Version") != PLAYWRIGHT_VERSION:
            raise ValueError("unexpected source distribution identity")
        config = tomllib.loads(read_metadata(archive, inventory[f"{SOURCE_ROOT}/pyproject.toml"]).decode("utf-8"))
    build = config["build-system"]
    if build.get("build-backend") != "setuptools.build_meta" or "backend-path" in build:
        raise ValueError("unexpected upstream build backend")
    requirements = [Requirement(value) for value in build["requires"]]
    if not requirements or any(
        req.url
        or req.marker
        or req.extras
        or len(list(req.specifier)) != 1
        or any(spec.operator != "==" or "*" in spec.version for spec in req.specifier)
        for req in requirements
    ):
        raise ValueError("upstream build roots must be exact index package pins")
    return [str(req) for req in requirements] + ["pip==26.3"]


def verify_source_wheel(path: Path) -> dict:
    if path.name != f"playwright-{PLAYWRIGHT_VERSION}-py3-none-any.whl":
        raise ValueError("source-built wheel must have the expected universal filename")
    name, version, _, digest = _read_wheel(path, set(sys_tags()))
    if name != "playwright" or str(version) != PLAYWRIGHT_VERSION:
        raise ValueError("unexpected built wheel identity")
    with zipfile.ZipFile(path) as archive:
        if any(name in archive.namelist() for name in ("playwright/driver/node", "playwright/driver/node.exe")):
            raise ValueError("source-built wheel contains a bundled Node executable")
        if "playwright/driver/package/cli.js" not in archive.namelist():
            raise ValueError("source-built wheel lacks the actual Playwright driver")
    return {"filename": path.name, "sha256": digest, "source_sha256": PLAYWRIGHT_SHA256}


def install_node(path: Path, output: Path) -> dict:
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError("external Node input is exclusively Linux x86-64")
    verify_archive(path, NODE_SHA256, NODE_ARCHIVE_LIMIT)
    guard_path(output)
    with tarfile.open(path, "r:xz") as archive:
        inventory = members(archive, NODE_ROOT, source=False)
        entry = inventory[f"{NODE_ROOT}/bin/node"]
        if not entry.isfile() or not entry.mode & 0o111 or entry.size < 64:
            raise ValueError("Node executable is not a regular executable member")
        stream = archive.extractfile(entry)
        if stream is None:
            raise ValueError("cannot read Node executable")
        with stream:
            header = stream.read(64)
            if header[:6] != b"\x7fELF\x02\x01" or int.from_bytes(header[18:20], "little") != 62:
                raise ValueError("Node executable is not a Linux x86-64 ELF")
            with output.open("xb") as target:
                target.write(header)
                total = len(header)
                while chunk := stream.read(CHUNK):
                    total += len(chunk)
                    if total > NODE_MEMBER_LIMIT or total > entry.size:
                        raise ValueError("Node executable exceeds its bounded member size")
                    target.write(chunk)
            if total != entry.size:
                raise ValueError("Node executable size mismatch")
    output.chmod(0o700)
    version = subprocess.check_output([str(output.absolute()), "--version"], text=True, timeout=15).strip()
    if version != f"v{NODE_VERSION}":
        raise ValueError("external Node version mismatch")
    binary_sha = file_sha256(output)
    return {"version": version, "archive_sha256": NODE_SHA256, "binary_sha256": binary_sha, "bytes": total}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("source-roots")
    source.add_argument("archive", type=Path)
    source.add_argument("output", type=Path)
    wheel = commands.add_parser("verify-wheel")
    wheel.add_argument("wheel", type=Path)
    node = commands.add_parser("install-node")
    node.add_argument("archive", type=Path)
    node.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "source-roots":
        requirements = source_requirements(args.archive)
        guard_path(args.output)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write("\n".join(requirements) + "\n")
    elif args.command == "verify-wheel":
        print(json.dumps(verify_source_wheel(args.wheel), indent=2))
    else:
        print(json.dumps(install_node(args.archive, args.output), indent=2))


if __name__ == "__main__":
    main()
