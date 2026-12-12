"""结论要落在**读过的代码**上。

**为什么这些都要测**：它们治的是同一类病——
「跑完了，答案也出了，但答案跟这个仓库没关系」。

- 没有项目体检：模型得花三四轮自己摸清项目，
  而那几轮的观察加起来比一份概览还贵。
- grep 的摘要只留文件名：模型**忘了自己 grep 过什么**，
  于是断言「errors.py 里没有异常类型」——
  而它自己的 grep 结果里明明有 ``class ModelError``。
- grep 的额度按字母序花：模型看到了 approval.py，却没看到 loop.py。
- 重复时只说「换个文件」：模型不知道换哪个，
  于是连着三轮重复同一个调用。
- 不说明读过哪些文件：模型对没读过的文件下断言。

（背景见 ADR-0029。）
"""

from __future__ import annotations

from pathlib import Path

from agent_workbench import AgentConfig, ReActLoop, ScriptedModel, ToolRegistry
from agent_workbench import fs_tools
from agent_workbench.fs_tools import _next_unread, workspace_overview
from agent_workbench.loop import _message_text

TASK = "分析一下这个项目，都有哪些可以提升的地方"


def _workspace(tmp_path: Path) -> Path:
    """一个像样的小仓库：有大的源码文件、测试文件、若干模块。"""
    pkg = tmp_path / "agent_workbench"
    pkg.mkdir()
    (pkg / "loop.py").write_text(
        "class ReActLoop:\n" + "    def step(self):\n        pass\n" * 80,
        encoding="utf-8",
    )
    (pkg / "errors.py").write_text(
        "class ModelError(RuntimeError):\n    pass\n"
        "class ModelAuthError(ModelError):\n    pass\n",
        encoding="utf-8",
    )
    (pkg / "small.py").write_text("def f():\n    pass\n", encoding="utf-8")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_loop.py").write_text("def test_x():\n    pass\n" * 200, encoding="utf-8")
    (tmp_path / "README.md").write_text("# 读我\n", encoding="utf-8")
    return tmp_path


def _registry(root: Path) -> ToolRegistry:
    registry = ToolRegistry()
    fs_tools.register_fs_tools(registry, root=root)
    return registry


def _tail(registry: ToolRegistry, script: list[dict]) -> str:
    """跑一遍脚本，把**最后一次请求**的尾巴取出来。"""
    model = ScriptedModel(script)
    loop = ReActLoop(
        model=model,
        registry=registry,
        config=AgentConfig(model="scripted", max_turns=len(script) + 2),
    )
    loop.run(TASK)
    return _message_text(model.requests[-1].messages[-1])


# ---------------------------------------------------------------------------
# 项目体检
# ---------------------------------------------------------------------------

def test_the_overview_says_how_big_the_project_is(tmp_path):
    """概览先说规模：模型得知道这是个多大的项目。"""
    overview = workspace_overview(_workspace(tmp_path))
    assert "源码" in overview, overview
    assert "行" in overview, overview


def test_the_overview_names_the_biggest_source_file(tmp_path):
    """概览要指出「重点文件是哪个」——这是模型直奔要害的依据。"""
    overview = workspace_overview(_workspace(tmp_path))
    assert "agent_workbench/loop.py" in overview, overview


def test_the_overview_keeps_tests_out_of_the_biggest_files(tmp_path):
    """测试文件再长也不该占「最大的源码文件」的位置。

    实测踩过：``tests/test_loop.py`` 比源码还长，
    概览一半的位置被它占了，真正该看的源码反而没位置。
    """
    overview = workspace_overview(_workspace(tmp_path))
    biggest = overview.split("最大的源码文件：")[-1]
    assert "tests/" not in biggest, biggest
    # 但测试**要算数**——只是不进「最大的那几个」。
    assert "测试" in overview, overview


def test_the_overview_reports_the_largest_top_level_definition(tmp_path):
    """「该不该拆」靠的是最大的那个定义，不是文件的总行数。"""
    overview = workspace_overview(_workspace(tmp_path))
    assert "ReActLoop" in overview, overview


def test_the_overview_is_pinned_on_the_tail_from_the_first_turn(tmp_path):
    """第一轮就该有地图——那一轮正是模型决定「先干什么」的那一轮。"""
    registry = _registry(_workspace(tmp_path))
    model = ScriptedModel([{"text": "好了"}])
    loop = ReActLoop(
        model=model, registry=registry, config=AgentConfig(model="scripted", max_turns=3)
    )
    loop.run(TASK)

    first_tail = _message_text(model.requests[0].messages[-1])
    assert "项目体检" in first_tail, first_tail


def test_the_overview_costs_nothing_when_there_are_no_sources(tmp_path):
    """空工作区不该让概览炸掉——它只是空的。"""
    assert workspace_overview(tmp_path) == ""


# ---------------------------------------------------------------------------
# 模块清单：别把存在的东西说成「未见」
# ---------------------------------------------------------------------------

def test_the_overview_lists_the_modules(tmp_path):
    """概览只列最大的几个文件的话，另外那些模块模型就当它们不存在。"""
    overview = workspace_overview(_workspace(tmp_path))
    assert "模块清单" in overview, overview
    assert "errors" in overview, overview


def test_the_overview_lists_the_non_source_files(tmp_path):
    """CI、打包配置、文档目录——都不是 .py，概览只数 .py 就把它们丢了。

    实测踩过：模型说「未见 CI/CD 流程」，
    而 ``.github/workflows/ci.yml`` 就在仓库根目录。
    """
    workspace = _workspace(tmp_path)
    (workspace / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    workflows = workspace / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "ci.yml").write_text("on: push\n", encoding="utf-8")
    overview = workspace_overview(workspace)
    assert "pyproject.toml" in overview, overview
    assert ".github/workflows/ci.yml" in overview, overview


def test_the_overview_ignores_what_gitignore_excludes(tmp_path):
    """本地产物不是「这个项目的一部分」——``.gitignore`` 说了不算。"""
    workspace = _workspace(tmp_path)
    (workspace / ".gitignore").write_text("runs/\n*.log\n", encoding="utf-8")
    (workspace / "runs").mkdir()
    (workspace / "runs" / "x.json").write_text("{}", encoding="utf-8")
    (workspace / "debug.log").write_text("x", encoding="utf-8")
    overview = workspace_overview(workspace)
    assert "runs" not in overview, overview
    assert "debug.log" not in overview, overview


def test_the_overview_reports_how_many_files_a_directory_has(tmp_path):
    """「docs」和「docs（33 个文件）」的差别是行动。"""
    workspace = _workspace(tmp_path)
    docs = workspace / "docs"
    docs.mkdir()
    for index in range(3):
        (docs / f"note{index}.md").write_text("x", encoding="utf-8")
    overview = workspace_overview(workspace)
    assert "docs" in overview, overview
    assert "3 个文件" in overview, overview


def test_the_module_roster_does_not_list_test_modules(tmp_path):
    """测试文件不构成「这个项目有哪些模块」。"""
    overview = workspace_overview(_workspace(tmp_path))
    roster = overview.split("模块清单：")[-1]
    assert "test_loop" not in roster, roster


def test_the_tail_says_that_the_roster_is_evidence(tmp_path):
    """清单是数据；「别把存在的说成没有」是要求——两者要分开。"""
    registry = _registry(_workspace(tmp_path))
    model = ScriptedModel([{"text": "好了"}])
    loop = ReActLoop(
        model=model, registry=registry, config=AgentConfig(model="scripted", max_turns=3)
    )
    loop.run(TASK)
    tail = _message_text(model.requests[0].messages[-1])
    assert "模块清单" in tail, tail
    assert "别写成" in tail, tail


# ---------------------------------------------------------------------------
# grep 的摘要：要留定义名
# ---------------------------------------------------------------------------

def test_the_grep_digest_keeps_the_definition_names(tmp_path):
    """留文件名留不住结论，留定义名才留得住。

    实测踩过：模型 grep 出 ``errors.py:32: class ModelError``，
    结论时那段观测已经被砍掉了，
    索引上只剩「命中在 errors.py 里」——
    它于是断言「errors.py 里没有异常类型」。
    """
    registry = _registry(_workspace(tmp_path))
    raw = registry.call("grep", {"pattern": "^class "}).content
    tool = registry.get("grep")
    assert tool is not None and tool.digest is not None

    line = tool.digest({"pattern": "^class "}, raw)
    assert "ModelError" in line, line
    assert "errors.py" in line, line


def test_the_grep_digest_says_so_when_nothing_matched(tmp_path):
    """没命中也要说清楚——空着不说，模型会以为「还没搜」。"""
    registry = _registry(_workspace(tmp_path))
    raw = registry.call("grep", {"pattern": "这个字符串不存在"}).content
    tool = registry.get("grep")
    assert tool is not None and tool.digest is not None

    line = tool.digest({"pattern": "x"}, raw)
    assert "没有命中" in line, line


def test_the_grep_map_survives_to_the_last_request(tmp_path):
    """索引的名额有限——地图那一类必须额外保住。

    实测踩过：grep 的摘要是整个项目��定义清单，
    比「读过某个文件」值钱得多，但它产生得早，
    按「最近优先」分配时第一个被挤出去。
    """
    registry = _registry(_workspace(tmp_path))
    tail = _tail(
        registry,
        [
            {"tools": [{"name": "grep", "input": {"pattern": "^class "}}]},
            {"tools": [{"name": "read_file", "input": {"path": "agent_workbench/loop.py"}}]},
            {"tools": [{"name": "read_file", "input": {"path": "agent_workbench/errors.py"}}]},
            {"text": "答案"},
        ],
    )
    assert "搜过" in tail, tail
    assert "ModelError" in tail, tail


# ---------------------------------------------------------------------------
# grep 的额度：按文件轮转
# ---------------------------------------------------------------------------

def test_the_grep_budget_covers_more_files(tmp_path):
    """同样 50 条额度，要覆盖尽可能多的文件。"""
    for index in range(12):
        (tmp_path / f"f{index}.py").write_text("def x():\n    pass\n", encoding="utf-8")
    registry = ToolRegistry()
    fs_tools.register_fs_tools(registry, root=tmp_path, max_matches=6)

    raw = registry.call("grep", {"pattern": "^def "}).content
    hit_files = {line.split(":")[0] for line in raw.splitlines() if line.startswith("f")}
    assert len(hit_files) >= 4, hit_files


# ---------------------------------------------------------------------------
# 重复时点名下一个该读哪个
# ---------------------------------------------------------------------------

def test_the_next_unread_names_the_biggest_unread_source_file(tmp_path):
    """模型重复调用时，harness 得替它选好下一个文件。"""
    workspace = _workspace(tmp_path)
    hint = _next_unread(workspace, set())
    assert "agent_workbench/loop.py" in hint, hint


def test_the_next_unread_skips_what_was_already_read(tmp_path):
    """读过的就不该再被推荐。"""
    workspace = _workspace(tmp_path)
    hint = _next_unread(workspace, {"agent_workbench/loop.py"})
    assert "loop.py" not in hint, hint


def test_the_next_unread_never_points_at_a_test_file(tmp_path):
    """测试文件再大也不是「下一个该看的」。"""
    workspace = _workspace(tmp_path)
    hint = _next_unread(workspace, set())
    assert "tests/" not in hint, hint


def test_the_repeat_note_points_at_a_concrete_file(tmp_path):
    """「换个材料看」没有可执行性——得说换哪个。"""
    registry = _registry(_workspace(tmp_path))
    model = ScriptedModel(
        [
            {"tools": [{"name": "list_dir", "input": {"path": "agent_workbench"}}]},
            {"tools": [{"name": "list_dir", "input": {"path": "agent_workbench"}}]},
            {"text": "答案"},
        ]
    )
    loop = ReActLoop(
        model=model, registry=registry, config=AgentConfig(model="scripted", max_turns=5)
    )
    result = loop.run(TASK)

    # 重复的那一轮，**观测**里应该点名了下一个该读的文件。
    observations = [
        event.text
        for event in result.trajectory.events
        if event.kind == "observation"
    ]
    text = "\n".join(observations)
    assert "下一个该读的文件" in text, text
    assert "agent_workbench/loop.py" in text, text


def test_reading_the_same_file_again_continues_where_it_left_off(tmp_path):
    """同一个文件再读一次——要的是**下一段**，不是同一段。

    实测踩过：模型连续两轮用**同样的参数**读 ``loop.py``，
    每次都只拿到开头 40 行——它想要下一段，
    而它自己并不知道自己读到哪儿了（那段观测早被服务端砍掉了）。
    """
    workspace = _workspace(tmp_path)
    (workspace / "agent_workbench" / "long.py").write_text(
        "".join(f"line_{i:04d}" + chr(10) for i in range(1, 200)), encoding="utf-8"
    )
    registry = ToolRegistry()
    fs_tools.register_fs_tools(registry, root=workspace, max_lines=20)
    model = ScriptedModel(
        [
            {"tools": [{"name": "read_file", "input": {"path": "agent_workbench/long.py"}}]},
            {"tools": [{"name": "read_file", "input": {"path": "agent_workbench/long.py"}}]},
            {"text": "答案"},
        ]
    )
    loop = ReActLoop(
        model=model, registry=registry, config=AgentConfig(model="scripted", max_turns=5)
    )
    result = loop.run(TASK)

    observations = [
        event.text for event in result.trajectory.events if event.kind == "observation"
    ]
    second = observations[1]
    assert "line_0021" in second, second[:200]
    assert "line_0001" not in second, second[:200]


# ---------------------------------------------------------------------------
# 读过哪些文件：别对没读过的下断言
# ---------------------------------------------------------------------------
def test_the_tail_says_which_files_were_actually_read(tmp_path):
    """模型得知道自己看过什么——不然它会对没读过的文件下断言。"""
    registry = _registry(_workspace(tmp_path))
    tail = _tail(
        registry,
        [
            {"tools": [{"name": "read_file", "input": {"path": "agent_workbench/errors.py"}}]},
            {"text": "答案"},
        ],
    )
    assert "你实际读过的文件" in tail, tail
    assert "agent_workbench/errors.py" in tail, tail


def test_the_tail_does_not_claim_to_have_read_anything_before_the_first_read(
    tmp_path,
):
    """一个文件都没读的时候，不该有「你读过这些」。"""
    registry = _registry(_workspace(tmp_path))
    tail = _tail(registry, [{"text": "答案"}])
    assert "你实际读过的文件" not in tail, tail


# ---------------------------------------------------------------------------
# 想要「更多行」：接着给，别把开头再给一遍
# ---------------------------------------------------------------------------

def _long_workspace(tmp_path: Path) -> Path:
    (tmp_path / "big.py").write_text(
        "".join(f"line_{i:04d}\n" for i in range(1, 121)), encoding="utf-8"
    )
    return tmp_path


def test_asking_for_more_lines_returns_the_next_chunk(tmp_path):
    """模型写 ``start_line=1, end_line=60`` 是「我还要更多」的意思。

    实测踩过：它拿到的是**早就看过的开头 40 行**，
    那一轮白费——模型在同一个文件上连着三轮原地打转。
    """
    registry = ToolRegistry()
    fs_tools.register_fs_tools(registry, root=_long_workspace(tmp_path), max_lines=20)
    model = ScriptedModel(
        [
            {"tools": [{"name": "read_file", "input": {"path": "big.py"}}]},
            {"tools": [{"name": "read_file", "input": {"path": "big.py", "start_line": 1, "end_line": 60}}]},
            {"text": "答案"},
        ]
    )
    loop = ReActLoop(
        model=model, registry=registry, config=AgentConfig(model="scripted", max_turns=6)
    )
    result = loop.run(TASK)

    observations = [
        event.text for event in result.trajectory.events if event.kind == "observation"
    ]
    second = observations[1]
    assert "line_0021" in second, second[:200]
    assert "line_0001" not in second, second[:200]


def test_an_explicit_start_line_is_respected(tmp_path):
    """模型明确说了从哪行开始，就照办——它可能真想回看某一段。"""
    registry = ToolRegistry()
    fs_tools.register_fs_tools(registry, root=_long_workspace(tmp_path), max_lines=20)
    model = ScriptedModel(
        [
            {"tools": [{"name": "read_file", "input": {"path": "big.py"}}]},
            {"tools": [{"name": "read_file", "input": {"path": "big.py", "start_line": 60, "end_line": 80}}]},
            {"text": "答案"},
        ]
    )
    loop = ReActLoop(
        model=model, registry=registry, config=AgentConfig(model="scripted", max_turns=6)
    )
    result = loop.run(TASK)

    observations = [
        event.text for event in result.trajectory.events if event.kind == "observation"
    ]
    second = observations[1]
    assert "line_0060" in second, second[:200]


def test_reading_a_finished_file_says_so(tmp_path):
    """读完了就别再给一遍——直接说「读完了」。"""
    (tmp_path / "small.py").write_text(
        "".join(f"line_{i}\n" for i in range(1, 11)), encoding="utf-8"
    )
    registry = ToolRegistry()
    fs_tools.register_fs_tools(registry, root=tmp_path, max_lines=20)
    model = ScriptedModel(
        [
            {"tools": [{"name": "read_file", "input": {"path": "small.py"}}]},
            {"tools": [{"name": "read_file", "input": {"path": "small.py", "start_line": 1, "end_line": 200}}]},
            {"text": "答案"},
        ]
    )
    loop = ReActLoop(
        model=model, registry=registry, config=AgentConfig(model="scripted", max_turns=8)
    )
    result = loop.run(TASK)

    observations = [
        event.text for event in result.trajectory.events if event.kind == "observation"
    ]
    assert any("已经读完" in text for text in observations), observations


# ---------------------------------------------------------------------------
# 可改进点候选：建议要带位置
# ---------------------------------------------------------------------------

def _candidate_workspace(tmp_path: Path) -> Path:
    """一个带得出候选的小仓库。"""
    pkg = tmp_path / "agent_workbench"
    pkg.mkdir()
    (pkg / "big.py").write_text(
        "class Big:\n" + "    def step(self):\n        pass\n" * 120, encoding="utf-8"
    )
    (pkg / "risky.py").write_text(
        "def f():\n    try:\n        pass\n    except:\n        pass\n", encoding="utf-8"
    )
    (pkg / "orphan.py").write_text("def g():\n    pass\n" * 80, encoding="utf-8")
    tests = tmp_path / "tests"
    tests.mkdir()
    # 故意**不叫** test_orphan.py：这个模块确实没人提到过。
    (tests / "test_other.py").write_text(
        "from agent_workbench import big\n\ndef test_x():\n    pass\n", encoding="utf-8"
    )
    return tmp_path


def _candidates(overview: str) -> str:
    """概览里的「可改进点候选」那一段——没有就返回空串。

    **为什么要单独取**：概览里还有「最大的源码文件」和「模块清单」，
    那些也会提到文件名——直接拿整段来断言，
    分不清「它是候选」还是「它只是被列了一下」。
    """
    marker = "可改进点候选（每条都带位置）："
    if marker not in overview:
        return ""
    return overview.split(marker)[-1]


def test_the_overview_carries_located_candidates(tmp_path):
    """候选要带**位置**——没有位置的建议没法落地。

    实测踩过：模型给的是「建议优化性能与资源管理」「建议遵循 PEP8」，
    这对这个仓库是空的（它已经有 ``usage.py``、分层的 ``errors.py``）。
    """
    overview = workspace_overview(_candidate_workspace(tmp_path))
    assert "可改进点候选" in overview, overview
    assert "agent_workbench/big.py:" in _candidates(overview), overview


def test_a_candidate_points_at_a_line_number(tmp_path):
    """位置要精确到行——「哪个文件」不够，得知道「哪一行」。"""
    candidates = _candidates(workspace_overview(_candidate_workspace(tmp_path)))
    assert "big.py:1 Big" in candidates, candidates
    assert "risky.py:4 裸 except" in candidates, candidates


def test_a_candidate_never_matches_the_detector_itself(tmp_path):
    """检测器不能把自己报成一条待办。

    实测踩过：待办标记原本是全文搜 ``TODO``，
    而检测器里就写着 ``r"\\b(?:TODO|FIXME)\\b"``——
    它把自己报成了 ``fs_tools.py:630 TODO``，
    模型拿着这条会说「这里还没做完」，纯属捏造。
    """
    workspace = tmp_path / "agent_workbench"
    workspace.mkdir()
    (workspace / "detector.py").write_text(
        "import re\nPATTERN = re.compile(r\"\\b(?:TODO|FIXME)\\b\")\n", encoding="utf-8"
    )
    candidates = _candidates(workspace_overview(tmp_path))
    assert "detector.py" not in candidates, candidates


def test_a_real_todo_in_a_comment_is_still_reported(tmp_path):
    """注释里的待办**是**线索——别把真的也一起扔了。"""
    workspace = tmp_path / "agent_workbench"
    workspace.mkdir()
    (workspace / "todo.py").write_text(
        "# TODO: 这里还没做完\ndef f():\n    pass\n", encoding="utf-8"
    )
    candidates = _candidates(workspace_overview(tmp_path))
    assert "todo.py:1 TODO" in candidates, candidates


def test_a_module_the_tests_mention_is_not_called_untested(tmp_path):
    """按**文件名**判「有没有测试」会判错。

    实测踩过：本仓库的 ``loop.py`` 没有任何 ``test_loop.py``，
    却被七个测试文件覆盖着——
    只看文件名，就会造出一条假的「没有测试」。
    """
    workspace = tmp_path / "agent_workbench"
    workspace.mkdir()
    (workspace / "mod.py").write_text("def f():\n    pass\n" * 80, encoding="utf-8")
    tests = workspace.parent / "tests"
    tests.mkdir()
    (tests / "test_something_else.py").write_text(
        "from agent_workbench import mod\n\ndef test_x():\n    pass\n", encoding="utf-8"
    )
    candidates = _candidates(workspace_overview(workspace.parent))
    assert "mod.py" not in candidates, candidates


def test_a_module_nobody_mentions_is_reported(tmp_path):
    """真没人测的模块要列出来——否则这一条候选就没了。"""
    candidates = _candidates(workspace_overview(_candidate_workspace(tmp_path)))
    assert "orphan.py" in candidates, candidates


def test_the_candidates_are_facts_not_conclusions(tmp_path):
    """候选只说「哪里怎么样」，不说「应该怎么办」。

    怎么办是模型的事——harness 把结论也给了，
    模型就退化成复读机，这个项目就失去了一个能读代码的模型。
    """
    candidates = _candidates(workspace_overview(_candidate_workspace(tmp_path)))
    assert "建议" not in candidates, candidates


def test_the_tail_tells_the_model_to_write_locations(tmp_path):
    """候选带了位置，还要**提醒模型照着写**——否则它照样给泛泛的建议。"""
    registry = _registry(_candidate_workspace(tmp_path))
    tail = _tail(registry, [{"text": "答案"}])
    assert "候选都带位置" in tail, tail


def test_the_tail_does_not_push_locations_when_there_are_no_candidates(tmp_path):
    """没有候选就别提位置——尾巴是要占窗口的。"""
    workspace = tmp_path / "agent_workbench"
    workspace.mkdir()
    (workspace / "tiny.py").write_text("def f():\n    pass\n", encoding="utf-8")
    registry = _registry(workspace)
    tail = _tail(registry, [{"text": "答案"}])
    assert "候选都带位置" not in tail, tail


# ---------------------------------------------------------------------------
# 测试覆盖：给模型一条**正面证据**
# ---------------------------------------------------------------------------

def _coverage(overview: str) -> str:
    """概览里的「测试里提到过的模块」那一段——没有就返回空串。

    这一段后面还跟着「可改进点候选」，所以要**切到下一段为止**——
    不然候选里的文件名会被当成覆盖清单里的。
    """
    marker = "测试里提到过的模块："
    if marker not in overview:
        return ""
    tail = overview.split(marker)[-1]
    for end in ("可改进点候选", "项目体检"):
        if end in tail:
            tail = tail.split(end)[0]
    return tail


def test_the_overview_names_the_modules_the_tests_mention(tmp_path):
    """**正面证据**：哪些模块被测试提到过。

    实测踩过：模型说过「未看到对 ``ReActLoop`` 的单元测试」，
    而事实上有七个测试文件在测它。
    它这么说的原因是**手上没有正面证据**——
    概览只说了「项目里有哪些模块」，没说「哪些被测过」。
    没有证据的地方，模型会自己编一个，而且爱编「没有」。
    """
    workspace = tmp_path / "agent_workbench"
    workspace.mkdir()
    (workspace / "loop.py").write_text("class ReActLoop:\n    pass\n", encoding="utf-8")
    tests = workspace.parent / "tests"
    tests.mkdir()
    (tests / "test_something_else.py").write_text(
        "from agent_workbench.loop import ReActLoop\n\ndef test_x():\n    pass\n",
        encoding="utf-8",
    )
    coverage = _coverage(workspace_overview(workspace.parent))
    assert "loop" in coverage, coverage


def test_a_module_nobody_mentions_is_not_in_the_coverage_list(tmp_path):
    """覆盖清单只列**有证据的**——没提到的模块不能混进去。"""
    coverage = _coverage(workspace_overview(_candidate_workspace(tmp_path)))
    assert "orphan" not in coverage, coverage
    assert "big" in coverage, coverage


def test_the_coverage_wording_does_not_overstate(tmp_path):
    """措辞必须是「提到过」——说成「覆盖」就是造了比事实更强的证据。

    测试里出现一个模块名，说明有测试**引用**它，
    不等于它的每个函数都有测试。
    **假证据比没证据更糟**（见 ADR-0035）。
    """
    overview = workspace_overview(_candidate_workspace(tmp_path))
    assert "测试里提到过的模块" in overview, overview
    assert "覆盖了" not in overview, overview


def test_there_is_no_coverage_section_without_tests(tmp_path):
    """一个测试文件都没有的时候，**不能**说「没有模块被测过」。

    那不是事实（是没查），而模型会拿它当证据——
    于是它会断言「这个项目没有测试」，而真正的原因只是它没找到。
    """
    workspace = tmp_path / "agent_workbench"
    workspace.mkdir()
    (workspace / "loop.py").write_text("class ReActLoop:\n    pass\n", encoding="utf-8")
    overview = workspace_overview(workspace)
    assert _coverage(overview) == "", overview


def test_the_coverage_reaches_the_pinned_tail(tmp_path):
    """正面证据要**钉在尾巴上**——它是模型下结论那一刻唯一拿得到的东西。"""
    registry = _registry(_candidate_workspace(tmp_path))
    tail = _tail(registry, [{"text": "答案"}])
    assert "测试里提到过的模块" in tail, tail


def test_the_tail_tells_the_model_that_covered_modules_have_tests(tmp_path):
    """光把证据摆出来还不够——要**点名**别把它写成「未在测试中体现」。

    实测踩过（2026-12-09 的实况跑）：体检里明明列着 ``fs_tools``，
    模型还是写了「某些模块（如 ``skills.py``、``fs_tools.py``）未在测试中体现」。
    """
    registry = _registry(_candidate_workspace(tmp_path))
    tail = _tail(registry, [{"text": "答案"}])
    assert "未在测试中体现" in tail, tail
