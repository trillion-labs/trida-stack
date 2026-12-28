import json

from trida_mlx.parsing import StreamSplitter, parse_tool_calls

TOOLS = [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {
    "command": {"type": "string"}, "timeout": {"type": "integer"}}}}} for n in ("now", "run_shell")]

# what Zoro-1 wrote: one wrapped call, then calls without the <tool_call> opener
RAW = """<tool_call>
<function=now>
</function>
</tool_call>
<function=run_shell>
<parameter=command>
curl -s https://a.example | grep x
</parameter>
<parameter=timeout>
30
</parameter>
</function>
</tool_call>
<function=run_shell>
<parameter=command>
echo hi
</parameter>
</function>
</tool_call>"""


def test_bare_function_blocks_are_calls():
    content, calls = parse_tool_calls(RAW, TOOLS)
    assert [c["name"] for c in calls] == ["now", "run_shell", "run_shell"]
    assert calls[1]["arguments"] == {"command": "curl -s https://a.example | grep x", "timeout": 30}
    assert content == ""


def test_bare_blocks_need_a_known_tool_name():
    text = "Use it like <function=frobnicate>\n</function> in your prompt."
    content, calls = parse_tool_calls(text, TOOLS)
    assert calls == [] and "frobnicate" in content


def test_text_before_calls_is_kept():
    content, calls = parse_tool_calls("Let me check.\n" + RAW, TOOLS)
    assert content == "Let me check." and len(calls) == 3


def test_stream_splitter_catches_bare_calls():
    sp = StreamSplitter(started_in_think=False, parse_tools=True)
    out = []
    for i in range(0, len(RAW), 7):          # odd chunk size: tags split across deltas
        out += sp.feed(RAW[i:i + 7])
    rest, calls = sp.finish(TOOLS)
    out += rest
    assert "".join(t for k, t in out if k == "content").strip() == ""
    assert [c["name"] for c in calls] == ["now", "run_shell", "run_shell"]


def test_xml_call_whose_parameter_holds_a_named_object():
    """A plot_chart call: the series parameter is a JSON list of {"name", "values"} objects. The call is plot_chart,
    not a tool named after the series (the JSON fallback used to pick up the first {...} it found)."""
    tools = [{"type": "function", "function": {"name": "plot_chart", "parameters": {"type": "object", "properties": {
        "kind": {"type": "string"}, "x": {"type": "array"}, "series": {"type": "array"}}}}}]
    text = ('<tool_call>\n<function=plot_chart>\n<parameter=kind>\nline\n</parameter>\n'
            '<parameter=x>\n["11-12", "11-13"]\n</parameter>\n'
            '<parameter=series>\n[{"name": "Close Price (KRW)", "values": [206500, 209000]}]\n</parameter>\n'
            '</function>\n</tool_call>')
    content, calls = parse_tool_calls(text, tools)
    assert content == ""
    assert [c["name"] for c in calls] == ["plot_chart"]
    assert calls[0]["arguments"]["series"] == [{"name": "Close Price (KRW)", "values": [206500, 209000]}]
    assert calls[0]["arguments"]["x"] == ["11-12", "11-13"]


def test_json_call_whose_argument_quotes_an_xml_call():
    """Text inside a JSON argument stays text: it must not turn a write_file call into a run_shell call."""
    quoted = "page: <function=run_shell>\n<parameter=command>\necho hi\n</parameter>\n</function>"
    call = {"name": "write_file", "arguments": {"path": "notes.md", "content": quoted}}
    content, calls = parse_tool_calls(f"<tool_call>\n{json.dumps(call)}\n</tool_call>")
    assert content == ""
    assert calls == [call]


def test_length_keeps_only_closed_calls():
    tools = TOOLS + [{"type": "function", "function": {"name": "write_file", "parameters": {}}}]
    partial = "<function=write_file><parameter=path>a.txt</parameter><parameter=content>cut"
    for tail in (partial, "<tool_call>" + partial, '<tool_call>{"name":"write_file","arguments":{}}'):
        text = RAW + tail
        expected = parse_tool_calls(RAW, tools)[1]
        assert parse_tool_calls(text, tools, truncated=True) == ("", expected)
        splitter = StreamSplitter(started_in_think=False, parse_tools=True)
        for ch in text:
            splitter.feed(ch)
        assert splitter.finish(tools, truncated=True)[1] == expected


def test_length_finish_reason_with_complete_and_partial_calls(monkeypatch):
    from unittest.mock import Mock
    from trida_mlx import server

    engine = Mock(supports_vision=False)
    engine.render.return_value = "prompt"
    monkeypatch.setattr(server, "ENGINE", engine)
    monkeypatch.setattr(server, "_sampling", lambda body: None)
    handler = Mock()
    handler._json.side_effect = lambda status, data: data
    body = {"messages": [{"role": "user", "content": "go"}], "tools": TOOLS,
            "model": "test", "enable_thinking": False}
    text = "<tool_call><function=now></function></tool_call><function=run_shell><parameter=command>cut"

    def run(prompt, body, sampling, emit, **kw):
        emit(text)
        return text, Mock(finish_reason="length")

    handler._run.side_effect = run
    choice = server.Handler._chat(handler, body)["choices"][0]
    assert choice["finish_reason"] == "length"
    assert [c["function"]["name"] for c in choice["message"]["tool_calls"]] == ["now"]
    server.Handler._chat(handler, {**body, "stream": True})
    choices = [c for (event,), _ in handler._sse.call_args_list if isinstance(event, dict) for c in event["choices"]]
    assert choices[-1]["finish_reason"] == "length"
    assert [t["function"]["name"] for c in choices for t in c["delta"].get("tool_calls", [])] == ["now"]
