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
