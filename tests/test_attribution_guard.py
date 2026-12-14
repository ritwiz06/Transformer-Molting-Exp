"""Tests for the attribution guard (scripts/check_attribution.sh) and its installer
(scripts/install_hooks.sh). Each test builds a throwaway git repository under tmp_path and
hides the machine's own git config, so the result does not depend on who runs it."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
GUARD = SCRIPTS / "check_attribution.sh"
INSTALLER = SCRIPTS / "install_hooks.sh"
OWNER_EMAIL = "owner@example.com"
OTHER_EMAIL = "other@example.com"
# The guard's three files must name the words or files they handle (D-024).
ALLOWLISTED = (
    "scripts/check_attribution.sh",
    "scripts/install_hooks.sh",
    "tests/test_attribution_guard.py",
)
LOCAL_IGNORES = ("CLAUDE.md", ".claude/")
REPORT_HEADER = "Tracked files that contain these words:"
CO_AUTHOR_LINE = "Co-authored-by: Helper <helper@example.com>"


@dataclass
class Repo:
    """A temporary git repository. Keyword arguments to git() and commit() are extra
    environment variables, such as GIT_AUTHOR_EMAIL."""

    path: Path
    env: dict[str, str]

    def git(self, *args: str, check: bool = True, **env: str) -> subprocess.CompletedProcess[str]:
        """Run git in the repository and capture its output."""
        return subprocess.run(
            ["git", *args],
            cwd=self.path,
            env={**self.env, **env},
            capture_output=True,
            text=True,
            check=check,
        )

    def commit(self, message: str, **env: str) -> str:
        """Commit whatever is staged (possibly nothing) and return the new commit's hash."""
        self.git("commit", "--allow-empty", "--quiet", "--message", message, **env)
        return self.git("rev-parse", "HEAD").stdout.strip()

    def track(self, relpath: str, text: str) -> None:
        """Write a file and stage it."""
        file = self.path / relpath
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
        self.git("add", relpath)

    def run(self, script: Path, *args: str) -> subprocess.CompletedProcess[str]:
        """Run a bash script from inside the repository; a failing script does not raise."""
        return subprocess.run(
            ["bash", str(script), *args],
            cwd=self.path,
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )

    def install_scripts(self) -> Path:
        """Copy the guard and the installer to scripts/, where the pre-push hook looks for
        them, and return the copied installer."""
        (self.path / "scripts").mkdir()
        for script in (GUARD, INSTALLER):
            shutil.copy(script, self.path / "scripts" / script.name)
        return self.path / "scripts" / INSTALLER.name


def _reported_files(stdout: str) -> set[str]:
    """The paths in the guard's file report: the indented lines after its header."""
    lines = stdout.splitlines()
    header = next(i for i, line in enumerate(lines) if line.endswith(REPORT_HEADER))
    return {line.strip() for line in lines[header + 1 :] if line.startswith("  ")}


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    home = tmp_path / "home"
    home.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"), GIT_CONFIG_NOSYSTEM="1")
    work = tmp_path / "work"
    work.mkdir()
    repo = Repo(work, env)
    repo.git("init", "--quiet")
    repo.git("config", "user.name", "Owner")
    repo.git("config", "user.email", OWNER_EMAIL)
    return repo


def test_clean_commit_passes(repo: Repo) -> None:
    repo.commit("Add data loader")
    result = repo.run(GUARD, "HEAD")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "attribution check passed" in result.stdout


def test_foreign_author_email_is_blocked(repo: Repo) -> None:
    repo.commit("Add data loader", GIT_AUTHOR_EMAIL=OTHER_EMAIL)
    result = repo.run(GUARD, "HEAD")
    assert result.returncode == 1
    assert f"author email {OTHER_EMAIL} is not {OWNER_EMAIL}" in result.stdout


def test_foreign_committer_email_is_blocked(repo: Repo) -> None:
    repo.commit("Add data loader", GIT_COMMITTER_EMAIL=OTHER_EMAIL)
    result = repo.run(GUARD, "HEAD")
    assert result.returncode == 1
    assert f"committer email {OTHER_EMAIL} is not {OWNER_EMAIL}" in result.stdout


@pytest.mark.parametrize(
    "message",
    [
        f"Tune loader\n\n{CO_AUTHOR_LINE}",
        "Tune loader\n\nCo-Authored-By: Helper <helper@example.com>",
        "Tune loader\n\nGenerated with a coding tool",
        "Tune loader with Claude",
        "Tune loader the Anthropic way",
        "Tune loader\n\nContact: noreply@anthropic.com",
    ],
)
def test_forbidden_word_in_message_is_blocked(repo: Repo, message: str) -> None:
    repo.commit(message)
    result = repo.run(GUARD, "HEAD")
    assert result.returncode == 1
    assert "message contains a forbidden word" in result.stdout


def test_only_commits_in_the_range_are_checked(repo: Repo) -> None:
    repo.commit("Old commit by someone else", GIT_AUTHOR_EMAIL=OTHER_EMAIL)
    repo.commit("Add data loader")
    assert repo.run(GUARD, "HEAD~1..HEAD").returncode == 0
    assert repo.run(GUARD, "HEAD").returncode == 1


def test_missing_user_email_is_an_error(repo: Repo) -> None:
    repo.commit("Add data loader")
    repo.git("config", "--unset", "user.email")
    result = repo.run(GUARD, "HEAD")
    assert result.returncode == 1
    assert "git config user.email is not set" in result.stderr


def test_file_report_lists_matching_files_without_failing(repo: Repo) -> None:
    repo.track("notes.md", "Drafted with Claude.\n")
    repo.commit("Add notes")
    result = repo.run(GUARD, "HEAD")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "notes.md" in result.stdout


def test_file_report_skips_exactly_the_three_allowlisted_files(repo: Repo) -> None:
    others = (
        "scripts/other.sh",
        "tests/test_other.py",
        "scripts/install_hooks.sh.orig",
        "docs/scripts/check_attribution.sh",
        "tests/test_attribution_guard_extra.py",
    )
    for relpath in (*ALLOWLISTED, *others):
        repo.track(relpath, "mentions Anthropic\n")
    repo.commit("Add files")
    result = repo.run(GUARD, "HEAD")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _reported_files(result.stdout) == set(others)


def test_install_hooks_twice_adds_each_local_ignore_once(repo: Repo) -> None:
    installer = repo.install_scripts()
    exclude = repo.path / ".git" / "info" / "exclude"
    exclude.parent.mkdir(exist_ok=True)
    exclude.write_text("# existing rule\nkeep-me")  # no final newline, on purpose
    (repo.path / "CLAUDE.md").write_text("local notes\n")
    (repo.path / ".claude").mkdir()
    (repo.path / ".claude" / "settings.json").write_text("{}\n")
    assert "CLAUDE.md" in repo.git("status", "--porcelain").stdout

    for _ in range(2):
        result = repo.run(installer)
        assert result.returncode == 0, result.stderr

    assert exclude.read_text().splitlines() == ["# existing rule", "keep-me", *LOCAL_IGNORES]
    status = repo.git("status", "--porcelain").stdout
    assert "CLAUDE.md" not in status
    assert ".claude/" not in status


def test_install_hooks_keeps_an_existing_different_hook(repo: Repo) -> None:
    installer = repo.install_scripts()
    hook = repo.path / ".git" / "hooks" / "pre-push"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\necho mine\n")
    result = repo.run(installer)
    assert result.returncode == 1
    assert "not replacing it" in result.stderr
    assert hook.read_text() == "#!/bin/sh\necho mine\n"
    assert "CLAUDE.md" not in (repo.path / ".git" / "info" / "exclude").read_text()


def test_pre_push_hook_blocks_a_bad_push_and_allows_a_clean_one(repo: Repo, tmp_path: Path) -> None:
    installer = repo.install_scripts()
    remote = tmp_path / "remote.git"
    repo.git("init", "--quiet", "--bare", str(remote))
    repo.git("remote", "add", "origin", str(remote))
    assert repo.run(installer).returncode == 0

    clean = repo.commit("Add data loader")
    assert repo.git("push", "--quiet", "origin", "HEAD", check=False).returncode == 0
    bad = repo.commit(f"Tune loader\n\n{CO_AUTHOR_LINE}")
    blocked = repo.git("push", "--quiet", "origin", "HEAD", check=False)

    assert blocked.returncode != 0
    assert "message contains a forbidden word" in blocked.stderr + blocked.stdout
    remote_refs = repo.git("ls-remote", "origin").stdout
    assert clean in remote_refs
    assert bad not in remote_refs


def test_pre_push_hook_allows_deleting_a_remote_branch(repo: Repo, tmp_path: Path) -> None:
    installer = repo.install_scripts()
    remote = tmp_path / "remote.git"
    repo.git("init", "--quiet", "--bare", str(remote))
    repo.git("remote", "add", "origin", str(remote))
    assert repo.run(installer).returncode == 0
    repo.commit("Add data loader")
    assert repo.git("push", "--quiet", "origin", "HEAD:topic", check=False).returncode == 0

    deleted = repo.git("push", "--quiet", "origin", "--delete", "topic", check=False)

    assert deleted.returncode == 0, deleted.stderr
    assert "refs/heads/topic" not in repo.git("ls-remote", "origin").stdout
