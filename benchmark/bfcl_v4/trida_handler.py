"""BFCL v4 model handler for Trida-7B.

Trida accepts Qwen JSON calls and Qwen3 Coder XML calls. XML parameters are text on the wire,
so single-turn XML results carry their declared argument types into the separate evaluation run.

Generation itself is done by our OpenAI-compatible server (`serve_trida_openai.py`) over
`/v1/completions`; this handler only formats prompts and parses text (BFCL prompting path).

Symlinked into the BFCL package as `bfcl_eval/model_handler/local_inference/trida.py` by
`register_bfcl.sh`, and registered in `model_config.py`.
"""
import ast
import json
import os
import re
import sys

from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from overrides import override

# make the repo importable from the BFCL venv (for an optional inference.bd_generate). realpath resolves
# the symlink register_bfcl.sh puts into the BFCL package back to benchmark/bfcl_v4/ in this repo.
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)


class TridaFCHandler(QwenFCHandler):
    _trida_tok = None  # cached tokenizer of the ACTUAL served checkpoint (not the released Trida-7B)

    def _trida_tokenizer(self):
        if TridaFCHandler._trida_tok is None:
            ckpt = os.environ.get("TRIDA_CKPT") or os.environ.get("CKPT")
            if not ckpt:
                raise RuntimeError("TRIDA_CKPT/CKPT env not set; needed to load the served model's template")
            try:
                from inference.bd_generate import load_tokenizer_compat
                TridaFCHandler._trida_tok = load_tokenizer_compat(ckpt)
            except ImportError:
                # inference.bd_generate is not part of this repo. Without this fallback every prompt
                # silently fell back to the QwenFC JSON format, which is off-distribution for Qwen3.5
                # (its template emits XML <function=...> tool calls).
                from transformers import AutoTokenizer
                TridaFCHandler._trida_tok = AutoTokenizer.from_pretrained(ckpt)
        return TridaFCHandler._trida_tok

    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        dtype="bfloat16",
        **kwargs,
    ) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, dtype=dtype, **kwargs)
        # Trida uses the same tool/tokenizer format as Qwen; keep the HF name for tokenizer loading.
        self.model_name_huggingface = model_name
        # Optional sampling override, e.g. TRIDA_BFCL_SAMPLING='{"temperature": 1.0, "top_k": 20, "top_p": 0.95}'
        # to score at the self-spec config's settings (BFCL itself always requests temperature 0.001).
        self._sampling = json.loads(os.environ.get("TRIDA_BFCL_SAMPLING") or "{}")
        if "temperature" in self._sampling:
            self.temperature = self._sampling["temperature"]

    @override
    def _query_prompting(self, inference_data):
        extra = {k: v for k, v in self._sampling.items() if k != "temperature"}
        if extra and not getattr(self.client.completions, "_trida_patched", False):
            create = self.client.completions.create

            def create_with_sampling(**kw):
                kw["extra_body"] = {**(kw.get("extra_body") or {}), **extra}
                return create(**kw)

            self.client.completions.create = create_with_sampling
            self.client.completions._trida_patched = True
        return super()._query_prompting(inference_data)

    @override
    def _format_prompt(self, messages, function):
        # Render with the ACTUAL served checkpoint's chat template + tools — i.e. exactly the format
        # the model trained on (build_sample -> apply_chat_template(messages, tools=...)). The stock
        # QwenFCHandler format is off-distribution for this block-diffusion checkpoint and makes the
        # decode collapse into repetition (BFCL scored 0 across the board); this fixes that. The
        # trailing "<think>\n" anchors the reasoning start (same prefill the chat route/GSM8K use).
        try:
            tok = self._trida_tokenizer()
            tools = [{"type": "function", "function": f} for f in function] if function else None
            prompt = tok.apply_chat_template(
                messages, tools=tools, add_generation_prompt=True, tokenize=False)
            # the Qwen3.5 template already opens the reasoning block; don't add a second one
            head = prompt.rstrip()
            return head + "\n" if head.endswith("<think>") else prompt + "<think>\n"
        except Exception as e:
            print(f"[trida_handler] apply_chat_template failed ({e}); falling back to QwenFC format", flush=True)
            return super()._format_prompt(messages, function)

    @staticmethod
    def _loads_balanced(s):
        """json.loads tolerant of the model's common malformed-JSON artifact: a spurious extra
        trailing brace (e.g. ``{"name": ..., "arguments": {...}}}``). Falls back to extracting the
        first COMPLETE balanced ``{...}`` object (ignoring any trailing junk) when a strict parse
        fails. Returns the parsed object or ``None``."""
        s = s.strip()
        try:
            return json.loads(s)
        except Exception:
            pass
        depth = start = 0
        in_str = esc = False
        start = None
        for i, ch in enumerate(s):
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start is not None:
                        try:
                            return json.loads(s[start:i + 1])
                        except Exception:
                            return None
        return None

    @override
    def inference(self, test_entry, include_input_log, exclude_state_log):
        result, metadata = super().inference(test_entry, include_input_log, exclude_state_log)
        # BFCL shares a handler across workers and later evaluates the saved results in a new process.
        # Keep the raw text and just the types together per example. Multi-turn results are lists.
        if isinstance(result, str) and re.search(r"<tool_call>\s*<function=", result):
            types = {}
            for fn in test_entry["function"]:
                props = (fn.get("parameters") or {}).get("properties") or {}
                declared = {k: p["type"] for k, p in props.items() if isinstance(p, dict) and p.get("type")}
                if declared:
                    types[fn["name"]] = declared
            if types:
                result = {"text": result, "parameter_types": types}
        return result, metadata

    @staticmethod
    def _xml_value(v, language="python", declared=None):
        kinds = declared if isinstance(declared, list) else [declared]
        if language != "python" or "string" in kinds:
            return v
        try:
            value = json.loads(v)
        except Exception:
            try:
                value = ast.literal_eval(v)
            except Exception:
                return v
        if not declared or "any" in kinds:
            return value
        # Don't turn an incompatible literal into a valid argument, e.g. True into integer 1.
        accepted = {
            int: ("integer", "number", "float"), float: ("float", "number"), bool: ("boolean",),
            list: ("array", "list", "tuple"), tuple: ("tuple",), dict: ("object", "dict"), type(None): ("null",),
        }
        return value if any(t in accepted.get(type(value), ()) for t in kinds) else v

    @override
    def decode_ast(self, result, language, has_tool_call_tag):
        # QwenFCHandler.decode_ast, with the test language passed down to the parser.
        lang = getattr(language, "value", str(language)).lower()
        types = None
        if isinstance(result, dict) and "parameter_types" in result:
            result, types = result["text"], result["parameter_types"]
        return [{c["name"]: dict(c["arguments"])} for c in self._extract_tool_calls(result, lang, types)]

    @staticmethod
    @override
    def _extract_tool_calls(input_string, language="python", types=None):
        """Robust superset of Qwen's `<tool_call>` parser. Beyond the inherited normalization
        (missing ``arguments`` / ``arguments`` as a JSON string), this re-parses each
        ``<tool_call>`` block with a brace-balancing loader so the model's frequent extra-trailing-
        brace artifact (``...}}}``) — which a strict ``json.loads`` drops, silently zeroing the
        call — is recovered. Normalizes every call to ``{"name": str, "arguments": dict}``."""
        raw = []
        for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", input_string, re.DOTALL):
            # An XML parameter can itself contain a JSON object. It isn't the outer call.
            obj = None if block.startswith("<function=") else TridaFCHandler._loads_balanced(block)
            if isinstance(obj, dict):
                raw.append(obj); continue
            # qwen3_coder XML: <function=NAME><parameter=K>V</parameter>...</function>
            for fm in re.finditer(r"<function=([^>\s]+)\s*>(.*?)</function>", block, re.DOTALL):
                a = {}
                params = (types or {}).get(fm.group(1), {})
                for k, v in re.findall(r"<parameter=([^>]+?)\s*>\s*(.*?)\s*</parameter>", fm.group(2), re.DOTALL):
                    a[k.strip()] = TridaFCHandler._xml_value(v.strip(), language, params.get(k.strip()))
                raw.append({"name": fm.group(1).strip(), "arguments": a})
        if not raw:  # no tag-wrapped calls parsed -> defer to the inherited extractor
            raw = QwenFCHandler._extract_tool_calls(input_string)
        out = []
        for c in raw:
            if not isinstance(c, dict) or "name" not in c:
                continue
            args = c.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            out.append({"name": c["name"], "arguments": args})
        return out
