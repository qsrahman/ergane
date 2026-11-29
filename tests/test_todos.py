import json

import pytest

from ergane.prompts import SYSTEM_PROMPT_NO_TOOLS
from ergane.todos import TodoItem, TodoList
from ergane.tools import Tool
from helpers import run_repl, tool_with


def read_file(path: str) -> str:
    """Read a text file."""
    return "x"


def call(todos: TodoList, *items: tuple[str, str]) -> str:
    """Call the tool as the model would, with its JSON arguments."""
    arguments = json.dumps({"todos": [{"content": c, "status": s} for c, s in items]})
    return todos.tool().call(arguments)


class TestTodoTool:
    def test_the_list_is_replaced_whole(self):
        todos = TodoList()

        call(todos, ("a", "pending"), ("b", "pending"))
        result = call(todos, ("a", "in_progress"))

        assert todos.items == [TodoItem(content="a", status="in_progress")]
        assert result == "Todos updated: 0/1 completed, 1 in progress. Now: a"

    def test_the_result_counts_the_steps_and_names_the_active_one(self):
        result = call(
            TodoList(),
            ("a", "completed"),
            ("b", "in_progress"),
            ("c", "pending"),
            ("d", "cancelled"),
        )

        assert result == (
            "Todos updated: 1/4 completed, 1 in progress, 1 pending, 1 cancelled. "
            "Now: b"
        )

    def test_an_empty_list_clears_it(self):
        todos = TodoList()
        call(todos, ("a", "pending"))

        assert call(todos) == "Todos cleared"
        assert todos.items == []

    def test_two_steps_in_progress_are_refused_and_the_list_is_kept(self):
        todos = TodoList()
        call(todos, ("a", "pending"))

        result = call(todos, ("a", "in_progress"), ("b", "in_progress"))

        assert result.startswith("Error: ValueError: only one todo can be in_progress")
        assert [i.content for i in todos.items] == ["a"]
        assert todos.items[0].status == "pending"

    def test_an_empty_step_is_refused(self):
        assert "non-empty content" in call(TodoList(), ("  ", "pending"))

    def test_a_status_that_does_not_exist_is_refused_before_the_tool_runs(self):
        tool = TodoList().tool()
        arguments = '{"todos": [{"content": "a", "status": "done"}]}'

        assert (tool.check(arguments) or "").startswith("Invalid arguments")

    def test_it_runs_without_asking(self):
        assert TodoList().tool().read_only

    def test_every_update_is_counted(self):
        todos = TodoList()
        call(todos, ("a", "pending"))
        call(todos, ("a", "in_progress"), ("b", "in_progress"))  # refused

        assert todos.revision == 1

    def test_clear_counts_only_when_there_was_something_to_forget(self):
        todos = TodoList()
        todos.clear()
        assert todos.revision == 0

        call(todos, ("a", "pending"))
        todos.clear()
        assert todos.revision == 2
        assert todos.items == []


class TestTheReportForTheUser:
    def test_it_is_a_heading_with_the_count_and_the_checklist(self):
        todos = TodoList()
        call(todos, ("a", "completed"), ("b", "in_progress"), ("c", "pending"))

        assert todos.report() == "Todos 1/3 done\n[x] a\n[>] b\n[ ] c"

    def test_a_list_that_was_cleared_says_so(self):
        todos = TodoList()
        call(todos, ("a", "pending"))
        call(todos)

        assert todos.report() == "Todos cleared"


class TestTodoNotes:
    def test_a_list_with_open_steps_is_written_out(self):
        todos = TodoList()
        call(todos, ("a", "completed"), ("b", "in_progress"), ("c", "pending"))

        assert "[x] a\n[>] b\n[ ] c" in todos.notes()

    @pytest.mark.parametrize(
        "items",
        [[], [("a", "completed")], [("a", "completed"), ("b", "cancelled")]],
    )
    def test_a_list_with_nothing_left_to_do_says_nothing(self, items):
        todos = TodoList()
        call(todos, *items)

        assert todos.notes() == ""


class TestAgentWithTodos:
    def test_the_todo_tool_is_offered_with_other_tools(self, make_agent, fake_server):
        make_agent(tools=[tool_with(read_file)]).run_turn("hi")

        names = [t["name"] for t in fake_server.requests[0]["tools"]]
        assert names == ["todo", "read_file"]

    def test_a_chat_without_tools_stays_a_plain_chat(self, make_agent, fake_server):
        make_agent().run_turn("hi")

        request = fake_server.requests[0]
        assert not request.get("tools")
        assert request["instructions"].startswith(SYSTEM_PROMPT_NO_TOOLS)
        assert "todo" not in request["instructions"]

    def test_open_steps_are_in_the_instructions_when_no_call_holds_them(
        self, make_agent, fake_server
    ):
        agent = make_agent(tools=[tool_with(read_file)])
        call(agent.todos, ("write it", "in_progress"))

        agent.run_turn("hi")

        request = fake_server.requests[0]
        assert "as this turn began" in request["instructions"]
        assert "[>] write it" in request["instructions"]
        assert request["input"] == [{"role": "user", "content": "hi"}]

    def test_the_instructions_do_not_change_while_a_turn_runs(
        self, make_agent, fake_server
    ):
        # What a server has cached holds as far as a request is the same as the last.
        agent = make_agent(tools=[tool_with(read_file)])
        call(agent.todos, ("old step", "pending"))

        agent.run_turn("tool_todo")

        first, second = fake_server.requests
        assert "old step" in first["instructions"]
        assert second["instructions"] == first["instructions"]
        assert second["input"][: len(first["input"])] == first["input"]
        assert agent.todos.render() == "[>] write it\n[ ] test it"

    def test_the_list_counts_toward_the_context(self, make_agent):
        agent = make_agent(tools=[tool_with(read_file)])
        without = agent.context_estimate()
        call(agent.todos, ("x" * 400, "pending"))

        instructions, tools, history = agent.context_estimate()

        assert instructions >= without[0] + 100
        assert (tools, history) == without[1:]

    def test_the_list_is_left_out_once_no_tool_is_left(self, make_agent, fake_server):
        agent = make_agent()
        agent.update_server([], [tool_with(read_file)], "srv", None)
        call(agent.todos, ("frobnicate the widget", "in_progress"))
        agent.update_server(["read_file"], [], "srv", None)  # the server went away

        agent.run_turn("hi")

        request = fake_server.requests[0]
        # A chat with no tools never talks of tools, or of a list kept with one.
        assert request["instructions"].startswith(SYSTEM_PROMPT_NO_TOOLS)
        assert "frobnicate the widget" not in request["instructions"]
        assert "todo" not in request["instructions"]

    def test_finished_steps_are_not_repeated_in_the_instructions(
        self, make_agent, fake_server
    ):
        agent = make_agent(tools=[tool_with(read_file)])
        call(agent.todos, ("frobnicate the widget", "completed"))

        agent.run_turn("hi")

        assert "frobnicate the widget" not in fake_server.requests[0]["instructions"]

    def test_a_change_made_in_a_round_is_shown_once(self, make_agent):
        agent = make_agent(tools=[])

        def read_file(path: str) -> str:
            """Stand-in for a call of the todo tool: it changes the list."""
            return call(agent.todos, ("a", "in_progress"))

        agent.add_tools([tool_with(read_file)])
        reports: list[str] = []

        agent.run_turn("tool_call", on_todos=reports.append)

        assert reports == ["Todos 0/1 done\n[>] a"]

    def test_a_round_that_leaves_the_list_alone_shows_nothing(self, make_agent):
        agent = make_agent(tools=[tool_with(read_file)])
        notices: list[str] = []
        reports: list[str] = []

        agent.run_turn("tool_call", on_notice=notices.append, on_todos=reports.append)

        assert notices == [] and reports == []

    def test_reset_and_restore_forget_the_list(self, make_agent):
        agent = make_agent(tools=[tool_with(read_file)])
        call(agent.todos, ("a", "pending"))
        agent.reset()
        assert agent.todos.items == []

        call(agent.todos, ("a", "pending"))
        agent.restore([], None)
        assert agent.todos.items == []

    def test_a_given_tool_named_todo_takes_the_place_of_ours(self, make_agent):
        def todo(text: str) -> str:
            """Their own."""
            return "mine"

        agent = make_agent(tools=[tool_with(read_file)])
        agent.add_tools([Tool.from_function(todo)])

        assert agent.offered()["todo"].description == "Their own."


class TestTodoCommand:
    def test_it_shows_the_list(self, monkeypatch, make_agent, capsys):
        agent = make_agent()
        call(agent.todos, ("a", "completed"), ("b", "pending"))

        run_repl(monkeypatch, agent, ["/todo", "/exit"])

        assert "[x] a\n[ ] b" in capsys.readouterr().out

    def test_it_says_when_there_is_none(self, monkeypatch, make_agent, capsys):
        run_repl(monkeypatch, make_agent(), ["/todo", "/exit"])

        assert "No todos" in capsys.readouterr().out


class TestTheTodoToolThroughTheModel:
    """The whole path of a call: the model names `todo`, the agent finds it, checks the
    arguments, runs it, answers the call, and shows and keeps the list."""

    @pytest.fixture(autouse=True, params=[True, False], ids=["streaming", "not"])
    def streaming(self, request):
        return request.param

    def agent(self, make_agent, streaming):
        return make_agent(tools=[tool_with(read_file)], STREAMING=streaming)

    def test_the_call_is_answered_shown_and_kept(
        self, make_agent, fake_server, streaming
    ):
        agent = self.agent(make_agent, streaming)
        reports: list[str] = []
        shown: list[str] = []

        agent.run_turn(
            "tool_todo",
            on_todos=reports.append,
            on_call=lambda name, arguments: shown.append(name),
        )

        # Answered with the summary, and the model went on to its reply.
        answer = fake_server.requests[1]["input"][-1]
        assert answer["type"] == "function_call_output"
        assert answer["output"] == (
            "Todos updated: 0/2 completed, 1 in progress, 1 pending. Now: write it"
        )
        assert agent.todos.render() == "[>] write it\n[ ] test it"
        # It runs without asking and is not shown as a call line: the user is shown the
        # checklist instead.
        assert shown == []
        assert reports == ["Todos 0/2 done\n[>] write it\n[ ] test it"]
        # The call and its output are in the history, with the reply.
        items = agent.context.items
        assert [i.get("type") for i in items[1:3]] == [
            "function_call",
            "function_call_output",
        ]

    def test_the_list_goes_with_the_next_turn_after_the_tool_work_is_dropped(
        self, make_agent, fake_server, streaming
    ):
        agent = self.agent(make_agent, streaming)
        agent.run_turn("tool_todo")
        agent.run_turn("one turn")  # the first turn's tool work is dropped from now on
        agent.run_turn("another")

        *_, second, third = fake_server.requests
        # While the call is there, the list is not said twice.
        assert any(item.get("type") == "function_call" for item in second["input"])
        assert "[>] write it" not in second["instructions"]
        assert not any(item.get("type") == "function_call" for item in third["input"])
        assert "[>] write it\n[ ] test it" in third["instructions"]

    def test_a_call_that_was_refused_does_not_stand_for_the_list(
        self, make_agent, fake_server, streaming
    ):
        agent = self.agent(make_agent, streaming)
        call(agent.todos, ("kept step", "pending"))
        agent.run_turn("tool_todo_two_active")

        agent.run_turn("hi")

        assert "kept step" in fake_server.requests[-1]["instructions"]

    def test_the_output_of_another_tool_does_not_stand_for_the_list(
        self, make_agent, fake_server, streaming
    ):
        def says_todos(path: str) -> str:
            """Read a text file."""
            return "Todos are what this file lists"

        agent = make_agent(tools=[tool_with(says_todos)], STREAMING=streaming)
        call(agent.todos, ("kept step", "pending"))
        agent.run_turn("tool_call")

        agent.run_turn("hi")

        assert "kept step" in fake_server.requests[-1]["instructions"]

    def test_two_steps_in_progress_come_back_as_an_error_and_change_nothing(
        self, make_agent, fake_server, streaming
    ):
        agent = self.agent(make_agent, streaming)
        notices: list[str] = []

        agent.run_turn("tool_todo_two_active", on_notice=notices.append)

        output = fake_server.requests[1]["input"][-1]["output"]
        assert output.startswith("Error: ValueError: only one todo can be in_progress")
        assert agent.todos.items == []
        assert notices == []  # nothing changed, so nothing to show

    def test_arguments_that_do_not_fit_are_answered_without_running_it(
        self, make_agent, fake_server, streaming
    ):
        agent = self.agent(make_agent, streaming)

        agent.run_turn("tool_todo_bad_status")

        output = fake_server.requests[1]["input"][-1]["output"]
        assert output.startswith("Invalid arguments: todos.0.status")
        assert agent.todos.items == []

    def test_a_chat_with_no_tool_does_not_offer_it(
        self, make_agent, fake_server, streaming
    ):
        agent = make_agent(STREAMING=streaming)

        agent.run_turn("tool_todo")

        # The fake calls it anyway; the agent does not know the tool.
        output = fake_server.requests[1]["input"][-1]["output"]
        assert output == "Unknown tool: todo. Available tools: none."
        assert agent.todos.items == []


def test_the_parameter_and_each_field_of_a_step_are_described():
    # The model fills them from these words alone.
    schema = TodoList().tool().parameters

    assert schema["properties"]["todos"].get("description")
    for name, field in schema["$defs"]["TodoItem"]["properties"].items():
        assert field.get("description"), name
