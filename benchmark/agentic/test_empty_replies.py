"""empty_replies.py's sorting of raw replies, on hand-written texts: no server or logs needed."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("empty_replies", Path(__file__).with_name("empty_replies.py"))
empty_replies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(empty_replies)


@pytest.mark.parametrize("raw, want", [
    (None, "raw text not found in request_logs"),
    ("still thinking", "reasoning never closed (all output went to reasoning)"),
    ("done</think>\n\n", "nothing after the reasoning"),
    ('</think><tool_call>\n{"name": "ls", "arguments": {}}\n</tool_call>',
     "tool call written as JSON (parser expects <function=...> XML)"),
    ("</think><tool_call>\n<function=ls>\n</function>\n</tool_call>", "XML tool call the parser could not read"),
    ("</think><tool_call>\nls\n</tool_call>", "garbled tool call"),
    ("</think>Here is the answer.", "other"),
])
def test_classify(raw, want):
    assert empty_replies.classify(raw) == want
