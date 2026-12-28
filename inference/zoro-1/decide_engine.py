"""One engine for a decision checkpoint: decide, reason then decide, and generate, from one copy of the weights.

    from decide_engine import DecideEngine
    eng = DecideEngine("/path/to/checkpoint")           # in-process SGLang engine (stock SGLang >= 0.5.22)
    eng.decide({"state": ..., "questions": {...}})        # {"answers": {qid: answer}, "timing_ms": ...}
    eng.decide(request, reasoning=True)                   # writes its reasoning first, then decides with it
    eng.chat([{"role": "user", "content": "..."}])        # one assistant turn (thinking, then reply / tool call)
    eng.chat_stream(messages)                             # the same, streamed
    await eng.adecide(...), eng.achat(...), ...           # async versions on eng.loop: concurrent calls batch

A decision checkpoint is a Trida checkpoint plus `decision_head.pt` (or `jev_head.pt`, the name training writes):
a small pointer head that scores each option of a typed question against the question (MODEL_CONTRACT.md). It reads the last-layer hidden states at each option's end
and at `<decide>` in a causal token row (decide_request.py).

How this runs on a stock generation engine: the row is causal, so the hidden state at an option equals the last
hidden state of the row cut off there. Each question with K options becomes K+1 prefix prompts, sent in one batched
call with `return_hidden_states="last"`; the engine's prefix cache shares the work, and the head runs here. Checked
against a transformers implementation of the same head on 200 held-out decision records: accuracy 0.878 vs 0.881,
log loss 0.316 vs 0.315, mean absolute probability difference 0.1%.

Images: SGLang's Qwen-VL processor expands one `<|image_pad|>` into the image's tokens itself, so an image row's run of
image tokens is collapsed to one placeholder (option positions shift with it) and the image is resized to exactly the
size the training-time processor picked, so the engine sees the same image tokens.

The engine runs in-process because SGLang's HTTP front end (0.5.22) rejects `return_hidden_states="last"`.
Generation here is causal decoding on stock SGLang (Apache-2.0); the two-stream diffusion / self-spec decoders are in
serve.py's noncommercial backend (COMPLIANCE.md section 1b) and are not used.
"""
import json
import math
import os
import threading
import time

import torch
import torch.nn as nn

from decide_request import (RequestError, MAX_IMAGE_PIXELS, VISION, MAX_STATE, MAX_BRANCH, fit_reasoning,
                            head_file, is_finite_number, short_repr, validate_decision_limits, image_input,
                            parse, prompt, rows_tokens, with_reasoning, to_answer)

END_THINK = "</think>"
# Serving temperatures: logits are divided by T before the softmax. Fit T per checkpoint on held-out calibration
# data and put it in the checkpoint's temperature.json ({"text": T, "image": T}); these are the fallback.
DEFAULT_TEXT_T, DEFAULT_IMAGE_T = 1.0, 1.0


def _strip_end(text, strip=True):
    for t in ("<|im_end|>", "<|endoftext|>"):
        text = text.replace(t, "")
    return text.strip() if strip else text


class PointerHead(nn.Module):
    """Scores each option against its question: logit = <k(h_option), q(h_decide)> / sqrt(head_dim)."""

    def __init__(self, d, dp=256):
        super().__init__()
        self.q, self.k = nn.Linear(d, dp), nn.Linear(d, dp)
        self.scale = 1 / math.sqrt(dp)

    def forward(self, h_decide, h_opts, owner):   # [Q, d], [sum K, d], question index of each option -> [sum K]
        return (self.k(h_opts) * self.q(h_decide)[owner]).sum(-1) * self.scale


def serving_temperatures(ckpt):
    """(text, image) temperatures from the checkpoint's temperature.json, else the defaults."""
    path = os.path.join(ckpt, "temperature.json")
    if not os.path.exists(path):
        return DEFAULT_TEXT_T, DEFAULT_IMAGE_T
    t = json.load(open(path))
    return float(t.get("text", DEFAULT_TEXT_T)), float(t.get("image", DEFAULT_IMAGE_T))


def load_image_processor(path):
    """The checkpoint's image processor on the PIL backend, as in training (the fast backend resizes slightly
    differently); None for a text-only checkpoint."""
    if not os.path.exists(os.path.join(path, "preprocessor_config.json")):
        return None
    try:
        from transformers import AutoImageProcessor
        return AutoImageProcessor.from_pretrained(path, backend="pil")
    except ImportError:   # transformers gates AutoImageProcessor itself on torchvision
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
        return Qwen2VLImageProcessorPil.from_pretrained(path)


def prefix_prompts(enc, image_pad):
    """Encoded rows -> (prompts, spans): one prompt per option end and per <decide>, each the row cut off there; spans
    give each row's (start, count) in the list. Image rows get their run of image tokens collapsed to one."""
    prompts, spans = [], []
    for r in enc.rows:
        ids, pos = list(r["ids"]), list(r["opts"]) + [r["decide"]]
        if enc.has_image:
            first = ids.index(image_pad)
            n = sum(1 for t in ids if t == image_pad)
            ids = ids[:first + 1] + ids[first + n:]
            pos = [p - (n - 1) if p > first else p for p in pos]
        spans.append((len(prompts), len(pos)))
        prompts += [ids[:p + 1] for p in pos]
    return prompts, spans


def _chat_messages(messages):
    """Adapt OpenAI roles and function arguments without changing the caller's history."""
    leading, turns = [], []
    for message in messages:
        m = dict(message)
        if m.get("role") in ("system", "developer"):
            content = m.get("content") or ""
            if isinstance(content, list):
                content = "".join(part.get("text") or "" for part in content)
            if not turns:
                leading.append(content)
                continue
            m = {"role": "user", "content": f"[System note]\n{content}"}
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls = []
            for call in m["tool_calls"]:
                fn = dict(call.get("function", call))
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError as exc:
                        raise RequestError("tool call arguments must be valid JSON") from exc
                if not isinstance(args, dict):
                    raise RequestError("tool call arguments must be a JSON object")
                calls.append({**call, "function": {**fn, "arguments": args}})
            m["tool_calls"] = calls
        turns.append(m)
    if leading:
        turns.insert(0, {"role": "system", "content": "\n\n".join(filter(None, leading))})
    return turns


class DecideEngine:
    """Decisions, reasoned decisions and generation on one in-process SGLang engine.

    The async methods (adecide, achat, achat_stream, ...) run on the engine's own event loop (`self.loop`); concurrent
    calls are batched by the engine, as in SGLang's server. serve_decide.py runs its HTTP server on that loop. The sync
    methods are for scripts and notebooks: each runs its coroutine to completion under a lock, so they are thread-safe
    but serialised."""

    def __init__(self, ckpt, mem_fraction_static=0.8, context_length=16384, reasoning_temperature=0.6,
                 decision_max_state=MAX_STATE, decision_max_row=MAX_BRANCH, reasoning_token_limit=4096, **engine_kw):
        validate_decision_limits(decision_max_state, decision_max_row, context_length, reasoning_token_limit)
        os.environ.setdefault("SGLANG_ENABLE_JIT_DEEPGEMM", "0")   # FP8 GEMMs: not needed for a bf16 model
        os.environ.setdefault("SGLANG_DEEPGEMM_PDL", "0")
        import sglang as sgl
        from transformers import AutoTokenizer
        self.ckpt, self.reasoning_temperature = ckpt, reasoning_temperature
        self.context_length = context_length
        self.decision_max_state, self.decision_max_row = decision_max_state, decision_max_row
        self.reasoning_token_limit = reasoning_token_limit
        self.tok = AutoTokenizer.from_pretrained(ckpt)
        self.proc = load_image_processor(ckpt)
        saved = torch.load(head_file(ckpt), map_location="cpu", weights_only=True)
        self.head = PointerHead(saved["head"]["q.weight"].shape[1], saved["head_dim"]).eval()
        self.head.load_state_dict(saved["head"])
        self.text_T, self.image_T = serving_temperatures(ckpt)
        self.image_pad = self.tok.convert_tokens_to_ids(VISION[1])
        self._stops = [self.tok.convert_tokens_to_ids(t) for t in (END_THINK, "<|im_end|>")]
        self._lock = threading.Lock()
        engine_kw.setdefault("sampling_backend", "pytorch")
        self.engine = sgl.Engine(model_path=ckpt, return_hidden_states_mode="last", mem_fraction_static=mem_fraction_static,
                                 context_length=context_length, log_level="warning", **engine_kw)
        self.loop = self.engine.loop

    # ---- sync wrappers ------------------------------------------------------------------------------

    def _run(self, coro):
        with self._lock:
            return self.loop.run_until_complete(coro)

    def _iterate(self, agen):
        while True:
            with self._lock:   # per item, never across a yield
                try:
                    item = self.loop.run_until_complete(agen.__anext__())
                except StopAsyncIteration:
                    return
            yield item

    def decide(self, request, image=None, temperature=None, reasoning=False, max_reasoning_tokens=None):
        return self._run(self.adecide(request, image, temperature, reasoning, max_reasoning_tokens))

    def logits(self, enc, image=None):
        return self._run(self.alogits(enc, image))

    def think_stream(self, request, max_new_tokens=768, image=None):
        return self._iterate(self.athink_stream(request, max_new_tokens, image))

    def chat(self, messages, **kw):
        return self._run(self.achat(messages, **kw))

    def chat_stream(self, messages, **kw):
        return self._iterate(self.achat_stream(messages, **kw))

    # ---- decisions ----------------------------------------------------------------------------------

    async def adecide(self, request, image=None, temperature=None, reasoning=False, max_reasoning_tokens=None):
        """-> {"answers": {qid: answer}, "usage", "timing_ms"} (+ "reasoning", "reasoning_ms" when reasoning=True).
        usage: input_tokens = the decision rows scored, output_tokens = the reasoning generated."""
        if temperature is not None and (not is_finite_number(temperature) or temperature <= 0):
            raise RequestError(f"temperature must be a finite number above 0, got {short_repr(temperature)}")
        if max_reasoning_tokens is None:
            max_reasoning_tokens = self.reasoning_token_limit
        t0 = time.perf_counter()
        extra = {}
        req = parse(request, image)
        enc = req.encode(self.tok, self.proc, max_state=self.decision_max_state, max_branch=self.decision_max_row)
        if reasoning:
            pieces, stats = [], {}
            async for part in self._athink_events(request, max_reasoning_tokens, image=req.image):
                if isinstance(part, dict):
                    stats = part
                else:
                    pieces.append(part)
            text = "".join(pieces).strip()
            extra = {"reasoning": text, "reasoning_stats": stats,
                     "reasoning_ms": round((time.perf_counter() - t0) * 1000, 1)}
            if stats.get("finish_reason") != "stop":   # out of budget ("length"), aborted, or no finish reported
                extra["cut"] = "length"
            elif not text:
                extra["cut"] = "empty"
            else:
                image_tokens = int(enc.grid.prod(-1)[0]) // self.proc.merge_size ** 2 if enc.has_image else 0
                fitted = fit_reasoning(request, text, self.tok, image_tokens, max_state=self.decision_max_state,
                                       max_branch=self.decision_max_row)
                extra["reasoning_trimmed"] = fitted != text
                if not fitted:
                    extra["cut"] = "state_limit"
                else:
                    req = parse(with_reasoning(request, fitted), req.image)
                    enc = req.encode(self.tok, self.proc, max_state=self.decision_max_state, max_branch=self.decision_max_row)
            extra["answers_source"] = "direct" if "cut" in extra else "reasoned"
        T = temperature or (self.image_T if enc.has_image else self.text_T)
        z = await self.alogits(enc, self._sized(req.image, enc.grid) if enc.has_image else None)
        answers = {q.qid: to_answer(q, torch.softmax(zq / T, -1).tolist()) for q, zq in zip(req.questions, z)}
        # The shared state counts once; add each question's branch and the reasoning prompt when reasoning runs.
        usage = {"input_tokens": rows_tokens(enc.rows) + extra.get("reasoning_stats", {}).get("prompt_tokens", 0),
                 "output_tokens": extra.get("reasoning_stats", {}).get("completion_tokens", 0)}
        return {"answers": answers, "usage": usage, "timing_ms": round((time.perf_counter() - t0) * 1000, 1), **extra}

    def _sized(self, image, grid):
        """The image at exactly the size the processor encodes it at (grid = patches high x wide)."""
        from PIL import Image
        ps = self.proc.patch_size
        h, w = int(grid[0][1]) * ps, int(grid[0][2]) * ps
        return image if image.size == (w, h) else image.resize((w, h), Image.BICUBIC)

    async def alogits(self, enc, image=None):
        """Encoded -> option logits per question, from "last" hidden states of the rows' prefix prompts."""
        if enc.has_image and image is None:
            raise ValueError("an image request needs its (sized) image")
        prompts, spans = prefix_prompts(enc, self.image_pad)
        kw = {"image_data": [image] * len(prompts)} if image is not None else {}
        outs = await self.engine.async_generate(input_ids=prompts,
                                                sampling_params={"max_new_tokens": 1, "temperature": 0},
                                                return_hidden_states="last", **kw)
        h = torch.tensor([o["meta_info"]["hidden_states"] for o in outs], dtype=torch.float32)
        out = []
        with torch.no_grad():
            for start, n in spans:
                hr = h[start:start + n]
                out.append(self.head(hr[-1:], hr[:-1], torch.zeros(n - 1, dtype=torch.long)))
        return out

    # ---- generation ---------------------------------------------------------------------------------

    async def _astream(self, ids, params, **kw):
        """Engine stream -> (text piece, meta) pairs; chunks may carry cumulative or incremental text."""
        seen = ""
        async for chunk in await self.engine.async_generate(input_ids=ids, sampling_params=params, stream=True, **kw):
            t = chunk["text"]
            piece = t[len(seen):] if t.startswith(seen) else t
            seen = t if t.startswith(seen) else seen + t
            yield piece, chunk.get("meta_info", {})

    async def athink_stream(self, request, max_new_tokens=768, image=None):
        """The model's reasoning text, streamed; stops at </think>."""
        async for part in self._athink_events(request, max_new_tokens, image):
            if isinstance(part, str):
                yield part

    async def _athink_events(self, request, max_new_tokens=768, image=None):
        """Reasoning text followed by finish metadata; no shared per-request state."""
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= self.reasoning_token_limit:
            raise RequestError(f"max_reasoning_tokens must be between 1 and {self.reasoning_token_limit}")
        image_tokens = 0
        if image is None:
            text = self.tok.apply_chat_template([{"role": "user", "content": prompt(request)}], tokenize=False,
                                                add_generation_prompt=True)
            kw = {}
        else:   # the image first, one placeholder, which the engine expands
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt(request)}]}]
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            _, grid, image_tokens = image_input(image, self.proc, MAX_IMAGE_PIXELS, None)
            kw = {"image_data": self._sized(image, grid)}
        params = {"max_new_tokens": max_new_tokens, "temperature": self.reasoning_temperature, "top_p": 0.95,
                  "top_k": 20, "stop_token_ids": self._stops}
        ids = self.tok(text).input_ids
        prompt_tokens = len(ids) + max(0, image_tokens - 1)
        if prompt_tokens + max_new_tokens > self.context_length:
            raise RequestError(f"reasoning prompt ({prompt_tokens} tokens) plus max_reasoning_tokens "
                               f"({max_new_tokens}) exceeds context length {self.context_length}")
        meta = {}
        async for piece, meta in self._astream(ids, params, **kw):
            piece = piece.replace(END_THINK, "")
            if piece:
                yield piece
        # The raw finish type, not _finish() (which folds everything but "length" into "stop"): an "abort", or no
        # finish reported at all, leaves the reasoning as unfinished as running out of budget.
        f = meta.get("finish_reason") or {}
        finish = (f.get("type") if isinstance(f, dict) else f) or "unknown"
        yield {"finish_reason": finish, "prompt_tokens": prompt_tokens,
               "completion_tokens": meta.get("completion_tokens", 0)}

    def _chat_request(self, messages, tools, max_new_tokens, temperature, top_p, top_k, presence_penalty,
                      enable_thinking):
        kw = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
        from jinja2 import TemplateError

        try:
            text = self.tok.apply_chat_template(_chat_messages(messages), tools=tools, tokenize=False,
                                                add_generation_prompt=True, **kw)
        except RequestError:
            raise
        except (TemplateError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
            raise RequestError(f"Invalid chat messages: {exc}") from exc
        ids = self.tok(text).input_ids
        if len(ids) >= self.context_length:
            raise RequestError(f"Chat prompt ({len(ids)} tokens) must be shorter than context length "
                               f"{self.context_length}")
        remaining = self.context_length - len(ids)
        if max_new_tokens is None:
            max_new_tokens = min(2048, remaining)
        elif not 1 <= max_new_tokens <= remaining:
            raise RequestError(f"max_tokens must be between 1 and {remaining} for a {len(ids)}-token "
                               f"prompt and context length {self.context_length}")
        params = {"max_new_tokens": max_new_tokens, "temperature": temperature, "top_p": top_p, "top_k": top_k,
                  "presence_penalty": presence_penalty, "skip_special_tokens": False,
                  "stop_token_ids": [self.tok.convert_tokens_to_ids("<|im_end|>")]}
        return ids, params

    @staticmethod
    def _finish(meta):
        f = meta.get("finish_reason") or {}
        return "length" if (f.get("type") if isinstance(f, dict) else f) == "length" else "stop"

    async def achat(self, messages, tools=None, max_new_tokens=None, temperature=0.6, top_p=0.95, top_k=20,
                    presence_penalty=0.0, enable_thinking=None):
        """One assistant turn for OpenAI-style messages and tool schemas -> {"text", "prompt_tokens",
        "completion_tokens", "finish_reason"}. `text` is the raw turn (thinking, then `</think>`, then the reply or a
        `<tool_call>` block), without the end-of-turn token; finish_reason is "length" when max_new_tokens cut it."""
        ids, params = self._chat_request(messages, tools, max_new_tokens, temperature, top_p, top_k,
                                         presence_penalty, enable_thinking)
        out = await self.engine.async_generate(input_ids=ids, sampling_params=params)
        meta = out["meta_info"]
        return {"text": _strip_end(out["text"]), "prompt_tokens": len(ids),
                "completion_tokens": meta.get("completion_tokens", 0), "finish_reason": self._finish(meta)}

    def achat_stream(self, messages, tools=None, max_new_tokens=None, temperature=0.6, top_p=0.95, top_k=20,
                     presence_penalty=0.0, enable_thinking=None):
        """As achat(), streamed: yields text pieces of the raw turn, then one final dict (prompt_tokens,
        completion_tokens, finish_reason)."""
        ids, params = self._chat_request(messages, tools, max_new_tokens, temperature, top_p, top_k,
                                         presence_penalty, enable_thinking)
        # Render before the HTTP route commits streaming headers.
        return self._chat_chunks(ids, params)

    async def _chat_chunks(self, ids, params):
        meta = {}
        async for piece, meta in self._astream(ids, params):
            piece = _strip_end(piece, strip=False)
            if piece:
                yield piece
        yield {"prompt_tokens": len(ids), "completion_tokens": meta.get("completion_tokens", 0),
               "finish_reason": self._finish(meta)}

    def shutdown(self):
        self.engine.shutdown()
