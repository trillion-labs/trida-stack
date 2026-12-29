"""Exercise the result file boundary without BFCL, a checkpoint or a server."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def handler(monkeypatch):
    class QwenFCHandler:
        def inference(self, test_entry, include_input_log, exclude_state_log):
            return test_entry["response"], {"latency": 1}

    monkeypatch.setitem(sys.modules, "bfcl_eval.model_handler.local_inference.qwen_fc",
                        SimpleNamespace(QwenFCHandler=QwenFCHandler))
    monkeypatch.setitem(sys.modules, "overrides", SimpleNamespace(override=lambda f: f))
    spec = importlib.util.spec_from_file_location("trida_handler", Path(__file__).with_name("trida_handler.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return object.__new__(module.TridaFCHandler)


def tool(name, **types):
    return {"name": name, "parameters": {"properties": {k: {"type": v} for k, v in types.items()}}}


def generate(handler, text, *tools):
    result, metadata = handler.inference({"response": text, "function": tools}, False, False)
    assert metadata == {"latency": 1}
    return json.loads(json.dumps(result))


CALL = "<tool_call><function=find><parameter=zip>94103</parameter></function></tool_call>"


def test_types_survive_separate_generation_and_evaluation(handler):
    text = generate(handler, CALL, tool("find", zip="string"))
    number = generate(handler, CALL, tool("find", zip="integer"))
    evaluator = object.__new__(type(handler))
    assert evaluator.decode_ast(number, "python", False) == [{"find": {"zip": 94103}}]
    assert evaluator.decode_ast(text, "python", False) == [{"find": {"zip": "94103"}}]
    assert evaluator.decode_ast(CALL, "python", False) == [{"find": {"zip": 94103}}]


@pytest.mark.parametrize("value,kind,expected", [
    ("true", "string", "true"), ("null", ["string", "null"], "null"),
    ("[1]", "string", "[1]"), ("2.5", "number", 2.5), ("true", "boolean", True),
    ("[1, 2]", "array", [1, 2]), ('{"a": 1}', "object", {"a": 1}),
    ("{'a': True}", "dict", {"a": True}), ("true", "integer", "true"),
])
def test_python_xml_values(handler, value, kind, expected):
    xml = CALL.replace("94103", value)
    result = generate(handler, xml, tool("find", zip=kind))
    actual = handler.decode_ast(result, "python", False)[0]["find"]["zip"]
    assert type(actual) is type(expected) and actual == expected
    assert handler.decode_ast(result, "java", False) == [{"find": {"zip": value}}]
    assert handler.decode_ast(result, "javascript", False) == [{"find": {"zip": value}}]


@pytest.mark.parametrize("value,expected", [
    ("94103", 94103), ("true", True), ("[1, 2]", [1, 2]), ('{"a": 1}', {"a": 1}), ("text", "text"),
])
def test_untyped_parameters_use_literal_inference(handler, value, expected):
    xml = CALL.replace("94103", value)
    result = generate(handler, xml, tool("find"))
    assert result == xml
    assert handler.decode_ast(result, "python", False) == [{"find": {"zip": expected}}]


def test_each_call_uses_its_own_schema_and_missing_types_keep_the_fallback(handler):
    xml = CALL + CALL.replace("find", "other") + CALL.replace("find", "unknown")
    result = generate(handler, xml, tool("find", zip="string"), tool("other", zip="integer"))
    assert handler.decode_ast(result, "python", False) == [
        {"find": {"zip": "94103"}}, {"other": {"zip": 94103}}, {"unknown": {"zip": 94103}}]


def test_json_and_multi_turn_results_are_unchanged(handler):
    text = '<tool_call>{"name":"find","arguments":{"zip":94103}}</tool_call>'
    for response in (text, text.replace("94103", '"<function=x>"'), [[CALL]]):
        assert generate(handler, response, tool("find", zip="string")) == response
    assert handler.decode_ast(text, "python", False) == [{"find": {"zip": 94103}}]
