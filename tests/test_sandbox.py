"""The sandbox tools: offline with a fake sandbox, and once against real Docker."""

from __future__ import annotations

import shutil
import subprocess

import pytest
from test_agent import ScriptedModel, tool_outputs

from search_agent import Sandbox, research, verify
from search_agent.agent import GIT_NAME, GIT_NAMED

CODE = "int frames(int n) {\n    return n - 1;  /* drops the last frame */\n}\n"


class FakeSandbox:
    def __init__(self, workspace, git_name=None):
        self.workspace, self.git_name, self.commands = workspace, git_name, []
        (workspace / "repo").mkdir(parents=True)
        (workspace / "repo" / "decode.c").write_text(CODE)
        (workspace / "repo" / "blob.bin").write_bytes(b"\xff\xfe\x00")

    def run(self, command):
        self.commands.append(command)
        if command.startswith("{ cd"):  # the git naming probe
            return {"exit_code": 0 if self.git_name else 1, "output": self.git_name or ""}
        return {"exit_code": 0, "output": "cloned"}


def cite(path):
    def step(messages):
        import json

        outputs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        source_id = next(o["source_id"] for o in outputs if "source_id" in o)
        quote = "return n - 1;  /* drops the last frame */"
        evidence = [{"claim": "off by one", "source_id": source_id, "quote": quote}]
        return "submit", {"answer": "found", "evidence": evidence}

    return step


def run(tmp_path, sandbox, steps, **kwargs):
    return research("find the bug", out_dir=tmp_path, model="fake", client=ScriptedModel(steps),
                    sandbox=sandbox, **kwargs)  # fmt: skip


def test_a_workspace_file_becomes_a_citable_source(tmp_path):
    sandbox = FakeSandbox(tmp_path / "workspace")
    steps = [("bash", {"command": "git clone https://github.com/acme/codec repo"}),
             ("read_sandbox_file", {"path": "/work/repo/decode.c"}), cite("repo/decode.c")]  # fmt: skip
    result = run(tmp_path, sandbox, steps)
    ran, opened = tool_outputs(tmp_path)[:2]
    assert ran["output"] == "cloned" and ran["left"]["commands"] == 29
    assert opened["content"].splitlines()[1] == "2|     return n - 1;  /* drops the last frame */"
    assert opened["source_type"] == "sandbox_file"
    assert result["evidence"][0]["url"] == "workspace:repo/decode.c"
    assert result["usage"]["commands"] == 1 and verify(tmp_path) == []


def test_a_file_in_a_git_checkout_is_named_by_origin_commit_and_path(tmp_path):
    name = "https://github.com/acme/codec@" + "a" * 40 + ":src/decode.c"
    sandbox = FakeSandbox(tmp_path / "workspace", git_name=name)
    result = run(tmp_path, sandbox, [("read_sandbox_file", {"path": "repo/decode.c"}), cite("x")])
    assert result["evidence"][0]["url"] == name


@pytest.mark.parametrize("path", ["../result.json", "/etc/passwd", "repo", "repo/blob.bin"])
def test_read_sandbox_file_refuses_paths_outside_the_workspace_and_non_text(tmp_path, path):
    (tmp_path / "result.txt").write_text("outside")
    sandbox = FakeSandbox(tmp_path / "workspace")
    with pytest.raises(Exception, match="no accepted submission"):
        run(tmp_path, sandbox, [("read_sandbox_file", {"path": path})], max_turns=1)
    out = tool_outputs(tmp_path)[0]
    assert not out["ok"]
    assert out.get("error") in {
        "path_outside_work",
        "file_missing",
        "not_utf8_text",
    }
    assert "recovery" in out


def test_read_sandbox_file_rejects_source_id_as_path(tmp_path):
    sandbox = FakeSandbox(tmp_path / "workspace")
    steps = [
        ("read_sandbox_file", {"path": "/work/repo/decode.c"}),
        ("read_sandbox_file", {"path": "src_000001"}),
    ]
    with pytest.raises(Exception, match="no accepted submission"):
        run(tmp_path, sandbox, steps, max_turns=2)
    opened, refused = tool_outputs(tmp_path)
    assert opened["ok"] and opened["source_id"] == "src_000001"
    assert refused["error"] == "not_a_sandbox_path"
    assert "source ID" in refused["message"]
    assert "recovery" in refused


def test_blocked_names_and_the_command_budget_apply_to_bash(tmp_path):
    sandbox = FakeSandbox(tmp_path / "workspace")
    steps = [("bash", {"command": "git clone https://github.com/laude-institute/terminal-bench"}),
             ("bash", {"command": "ls"}), ("bash", {"command": "ls -la"})]  # fmt: skip
    with pytest.raises(Exception, match="no accepted submission"):
        run(tmp_path, sandbox, steps, blocked=["terminal-bench"], max_commands=2, max_turns=3)
    blocked, ran, over = tool_outputs(tmp_path)
    assert "blocked" in blocked["error"] and ran["ok"] and "no commands left" in over["error"]
    assert sandbox.commands == ["ls"]


def test_without_a_sandbox_the_tools_do_not_exist(tmp_path):
    with pytest.raises(Exception, match="no accepted submission"):
        run(tmp_path, None, [("bash", {"command": "ls"})], max_turns=1)
    assert tool_outputs(tmp_path)[0]["error"] == "unknown tool bash"


@pytest.mark.docker
@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_real_sandbox_runs_commands_and_shares_only_the_workspace(tmp_path):
    with Sandbox(tmp_path / "workspace") as sandbox:
        made = sandbox.run("git init -q repo && echo 'hello sandbox' > repo/a.txt && id -u && pwd")
        slow = sandbox.run("sleep 30", timeout=1)
        container = sandbox.container
    assert made["exit_code"] == 0 and made["output"].split()[-1] == "/work"
    assert (tmp_path / "workspace" / "repo" / "a.txt").read_text() == "hello sandbox\n"
    assert slow["exit_code"] == 137 and "longer than 1 s" in slow["output"]
    listed = subprocess.run(["docker", "ps", "-aq", "--no-trunc"], capture_output=True, text=True)
    assert container not in listed.stdout


@pytest.mark.docker
@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_real_git_checkout_names_only_tracked_unmodified_files(tmp_path):
    setup = (
        "git init -q repo && cd repo && mkdir src && echo one > src/a.c && echo two > b.c && "
        "git add src/a.c b.c && git -c user.name=t -c user.email=t@t commit -qm init && "
        "git remote add origin https://github.com/acme/codec && "
        "echo changed > b.c && echo x > new.c"
    )
    with Sandbox(tmp_path / "workspace") as sandbox:
        assert sandbox.run(setup)["exit_code"] == 0
        names = {path: sandbox.run(GIT_NAME.format(p=path)) for path in
                 ("repo/src/a.c", "repo/b.c", "repo/new.c")}  # fmt: skip
    tracked = names["repo/src/a.c"]
    assert tracked["exit_code"] == 0 and GIT_NAMED.fullmatch(tracked["output"])
    assert tracked["output"].startswith("https://github.com/acme/codec@")
    assert tracked["output"].endswith(":src/a.c")
    assert names["repo/b.c"]["exit_code"] != 0 and names["repo/new.c"]["exit_code"] != 0
