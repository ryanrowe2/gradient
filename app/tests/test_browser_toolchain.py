"""Fail-closed tests with explicitly synthetic archives; not upstream certification."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from app import browser_toolchain as tool
from app.lock_wheels import make_lock


def make_tar(path, entries, mode="w:gz"):
    with tarfile.open(path, mode) as archive:
        for name, content, kind in entries:
            entry = tarfile.TarInfo(name)
            entry.type = kind
            entry.mode = 0o755
            entry.size = len(content)
            if kind == tarfile.SYMTYPE:
                entry.linkname = "outside"
            archive.addfile(entry, io.BytesIO(content))
    return path


def test_archive_hash_and_size(tmp_path):
    path = tmp_path / "sample.tar.gz"
    path.write_bytes(b"fixture")
    digest = hashlib.sha256(b"fixture").hexdigest()
    assert tool.verify_archive(path, digest, 7) == digest
    with pytest.raises(ValueError, match="SHA-256"):
        tool.verify_archive(path, "0" * 64, 7)
    with pytest.raises(ValueError, match="oversized"):
        tool.verify_archive(path, digest, 6)


def test_symlink_input(tmp_path):
    file = tmp_path / "actual"
    file.write_bytes(b"a")
    link = tmp_path / "link"
    link.symlink_to(file)
    with pytest.raises(ValueError, match="symlink"):
        tool.verify_archive(link, hashlib.sha256(b"a").hexdigest(), 1)


@pytest.mark.parametrize("name", ["other/file", "root/../escape", "/root/file", "root/a\\b"])
def test_unsafe_source_path(tmp_path, name):
    path = make_tar(tmp_path / "bad.tar.gz", [(name, b"a", tarfile.REGTYPE)])
    with tarfile.open(path) as archive, pytest.raises(ValueError, match="unsafe"):
        tool.members(archive, "root", source=True)


def test_duplicate_source_path(tmp_path):
    path = make_tar(tmp_path / "duplicate.tar.gz", [("root/file", b"a", tarfile.REGTYPE)] * 2)
    with tarfile.open(path) as archive, pytest.raises(ValueError, match="duplicate"):
        tool.members(archive, "root", source=True)


def test_source_symlink_rejected(tmp_path):
    path = make_tar(tmp_path / "link.tar.gz", [("root/link", b"", tarfile.SYMTYPE)])
    with tarfile.open(path) as archive, pytest.raises(ValueError, match="nonregular"):
        tool.members(archive, "root", source=True)


def test_source_expansion_bound(tmp_path, monkeypatch):
    path = make_tar(tmp_path / "large.tar.gz", [("root/data", b"abc", tarfile.REGTYPE)])
    monkeypatch.setattr(tool, "MAX_MEMBER_BYTES", 2)
    with tarfile.open(path) as archive, pytest.raises(ValueError, match="expansion"):
        tool.members(archive, "root", source=True)


@pytest.mark.parametrize(
    "requires,valid", [('"setuptools==84.2.1", "wheel==0.48.0"', True), ('"setuptools>=68"', False)]
)
def test_verified_source_metadata(tmp_path, monkeypatch, requires, valid):
    root = tool.SOURCE_ROOT
    content = f'[build-system]\nrequires = [{requires}]\nbuild-backend = "setuptools.build_meta"\n'.encode()
    path = make_tar(
        tmp_path / "source.tar.gz",
        [
            (f"{root}/PKG-INFO", f"Name: playwright\nVersion: {tool.PLAYWRIGHT_VERSION}\n".encode(), tarfile.REGTYPE),
            (f"{root}/pyproject.toml", content, tarfile.REGTYPE),
        ],
    )
    monkeypatch.setattr(tool, "PLAYWRIGHT_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    if valid:
        assert tool.source_requirements(path) == ["setuptools==84.2.1", "wheel==0.48.0", "pip==26.3"]
    else:
        with pytest.raises(ValueError, match="exact index"):
            tool.source_requirements(path)


def test_platform_wheel_rejected_before_parse(tmp_path):
    with pytest.raises(ValueError, match="universal filename"):
        tool.verify_source_wheel(tmp_path / "playwright-1.65.3-py3-none-manylinux1_x86_64.whl")


def test_node_bad_elf_is_never_written_or_run(tmp_path, monkeypatch):
    path = make_tar(tmp_path / "node.tar.xz", [(f"{tool.NODE_ROOT}/bin/node", b"x" * 64, tarfile.REGTYPE)], "w:xz")
    monkeypatch.setattr(tool, "NODE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(tool.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tool.platform, "machine", lambda: "x86_64")
    dest = tmp_path / "node"
    with pytest.raises(ValueError, match="ELF"):
        tool.install_node(path, dest)
    assert not dest.exists()


def test_node_rejects_symlink_executable(tmp_path, monkeypatch):
    path = make_tar(tmp_path / "node.tar.xz", [(f"{tool.NODE_ROOT}/bin/node", b"", tarfile.SYMTYPE)], "w:xz")
    monkeypatch.setattr(tool, "NODE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(tool.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tool.platform, "machine", lambda: "x86_64")
    dest = tmp_path / "node"
    with pytest.raises(ValueError, match="regular executable"):
        tool.install_node(path, dest)
    assert not dest.exists()


def test_build_root_lock_rejects_missing_package(tmp_path):
    with pytest.raises(ValueError, match="Missing or incompatible"):
        make_lock(Path(tmp_path), tmp_path / "lock", required=[Requirement("packaging==26.4")])
    assert not (tmp_path / "lock").exists()


def synthetic_wheel(tmp_path, *, tag="py3-none-any", bundled_node=False, corrupt=False, driver=True):
    """Generate a tiny synthetic fixture with a complete RECORD, never a real Playwright wheel."""
    import base64
    import zipfile

    dist = "playwright-1.65.3.dist-info"
    entries = {
        f"{dist}/METADATA": b"Metadata-Version: 2.1\nName: playwright\nVersion: 1.65.3\n",
        f"{dist}/WHEEL": f"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: {tag}\n".encode(),
    }
    if driver:
        entries["playwright/driver/package/cli.js"] = b"// synthetic fixture only\n"
    if bundled_node:
        entries["playwright/driver/node"] = b"fake binary"
    record = []
    for name, content in entries.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
        record.append(f"{name},sha256={digest},{len(content)}")
    record.append(f"{dist}/RECORD,,")
    entries[f"{dist}/RECORD"] = ("\n".join(record) + "\n").encode()
    if corrupt:
        entries["playwright/driver/package/cli.js"] = b"modified"
    path = tmp_path / "playwright-1.65.3-py3-none-any.whl"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return path


def test_source_wheel_strict_positive_fixture(tmp_path):
    wheel = synthetic_wheel(tmp_path)
    report = tool.verify_source_wheel(wheel)
    assert report["sha256"] == hashlib.sha256(wheel.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"tag": "py3-none-manylinux1_x86_64"}, "internal tags"),
        ({"bundled_node": True}, "bundled Node"),
        ({"corrupt": True}, "RECORD hash mismatch"),
        ({"driver": False}, "lacks the actual"),
    ],
)
def test_source_wheel_negative_fixture(tmp_path, changes, reason):
    with pytest.raises(ValueError, match=reason):
        tool.verify_source_wheel(synthetic_wheel(tmp_path, **changes))
