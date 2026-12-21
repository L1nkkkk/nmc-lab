"""Local fallback when GitHub App authentication cannot create the public repository.

Run from the clean clone made from the signed-off handoff commit.
No force push, credential export, upstream rewrite or access to ntc_learning.
"""

import argparse
import os
import re
import subprocess
from pathlib import Path

REPO = "L1nkkkk/nmc-lab"
URL = "https://github.com/" + REPO + ".git"
ROOT = Path(__file__).resolve().parents[2]


def command(*args, check=True):
    return subprocess.run(
        args,
        cwd=ROOT,
        env={**os.environ, "GH_HOST": "github.com", "GH_PROMPT_DISABLED": "1"},
        capture_output=True,
        text=True,
        check=check,
    )


def git(*args):
    return command("git", *args).stdout.strip()


def gh(*args):
    proc = command("gh", *args, check=False)
    if proc.returncode:
        raise SystemExit(
            proc.stderr.strip() or proc.stdout.strip() or "Check gh auth status on this computer."
        )
    return proc.stdout.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--expected", required=True, help="Pinned 40-character commit hash from the handoff"
    )
    p.add_argument(
        "--publish",
        action="store_true",
        help="Create the public repo if absent and push this exact commit",
    )
    args = p.parse_args()
    if not re.fullmatch("[a-f0-9]{40}", args.expected) or git("rev-parse", "HEAD") != args.expected:
        raise SystemExit("Handoff revision mismatch. No changes made.")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Tracked files changed. Use the clean handoff clone.")
    login = gh("api", "user", "--jq", ".login")
    if login.lower() != REPO.split("/")[0].lower():
        raise SystemExit("Switch gh to L1nkkkk. Do not publish under another account.")
    print("Verified local revision", args.expected, "target", URL, "public main")
    if not args.publish:
        print("Dry run. No writes.")
        return
    check = command("gh", "api", "repos/" + REPO, "--jq", ".visibility", check=False)
    if check.returncode:
        if "404" not in check.stderr + check.stdout:
            raise SystemExit("Repository lookup failed. Check GitHub CLI connectivity.")
        gh(
            "repo",
            "create",
            REPO,
            "--public",
            "--description",
            "Neural Mesh Compression Lab - mesh fidelity and neural surface compression",
        )
    if gh("api", "repos/" + REPO, "--jq", ".visibility") != "public":
        raise SystemExit("Remote visibility is not public. No changes to existing repository.")
    # Use gh for this operation only; do not replace credentials or remotes in existing clones.
    auth = [
        "-c",
        "credential.helper=",
        "-c",
        "credential.https://github.com.helper=!gh auth git-credential",
    ]
    refs = git(*auth, "ls-remote", "--heads", URL)
    heads = {row.split()[1]: row.split()[0] for row in refs.splitlines()}
    remote = heads.get("refs/heads/main")
    if remote != args.expected:
        if heads and not remote:
            raise SystemExit("Existing repository has branches but no main. Review its history.")
        if (
            remote
            and command(
                "git", "merge-base", "--is-ancestor", remote, args.expected, check=False
            ).returncode
        ):
            raise SystemExit("Remote main has unknown work. Do not force push.")
        git(*auth, "push", URL, args.expected + ":refs/heads/main")
    confirmed = gh("api", "repos/" + REPO + "/commits/main", "--jq", ".sha")
    if confirmed != args.expected:
        raise SystemExit("Remote SHA mismatch, check GitHub before claiming success.")
    print("Verified https://github.com/" + REPO + "/tree/" + confirmed + "/experiments/nsc")


if __name__ == "__main__":
    main()
