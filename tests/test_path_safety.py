"""Regression tests for manifest path and recipe containment."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.build_publication_artifacts import PublicationBuildError, _resolve_inside
from spikebias.path_safety import resolve_inside


@pytest.mark.parametrize(
    "resolver,error",
    [(_resolve_inside, PublicationBuildError), (resolve_inside, ValueError)],
)
def test_manifest_path_resolvers_reject_escape(
    tmp_path: Path,
    resolver,
    error: type[Exception],
) -> None:
    assert resolver(tmp_path, "nested/artifact.json", "artifact").is_relative_to(tmp_path)
    with pytest.raises(error, match="escapes"):
        resolver(tmp_path, "../outside.json", "artifact")
    with pytest.raises(error, match="relative"):
        resolver(tmp_path, (tmp_path / "absolute.json").as_posix(), "artifact")


def test_manifest_path_resolver_rejects_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    link = root / "linked"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable in this environment")

    with pytest.raises(ValueError, match="escapes"):
        resolve_inside(root, "linked/artifact.json", "artifact")


def test_justfile_has_no_shell_source_interpolation() -> None:
    repository = Path(__file__).parents[1]
    assert "{{" not in (repository / "justfile").read_text(encoding="utf-8")
