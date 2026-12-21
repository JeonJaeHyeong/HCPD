"""Async chat client for OpenAI models and vLLM's OpenAI-compatible server."""
import asyncio
import hashlib
import os

from openai import AsyncOpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class LLMClient:
    """model: an OpenAI model id, or vllm/<served-name> for a vLLM server at
    VLLM_BASE_URL. Decoding uses the provider defaults; `seed` is forwarded."""

    def __init__(self, model, seed=None):
        self.is_vllm = model.startswith("vllm/")
        self.model = model[len("vllm/"):] if self.is_vllm else model
        self.seed = seed
        self._seed_unsupported = False        # set if an endpoint rejects `seed`
        self._cache_key_unsupported = False   # ditto for `prompt_cache_key`
        if self.is_vllm:
            self.aclient = AsyncOpenAI(api_key=os.environ.get("VLLM_API_KEY", "dummy"),
                                       base_url=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"))
        else:
            self.aclient = AsyncOpenAI()

    def _kwargs(self, prompt):
        kw = {}
        if self.seed is not None and not self._seed_unsupported:
            kw["seed"] = self.seed
        if self.is_vllm:
            if "qwen" in self.model.lower():
                kw["max_tokens"] = 1024
        elif prompt is not None and not self._cache_key_unsupported:
            # The static part of the prompt (candidates, profiles, rules) comes first and
            # the document second, so calls at the same taxonomy node share a prefix;
            # keying by its hash routes them to the same prompt cache.
            kw["prompt_cache_key"] = hashlib.sha256(prompt.encode()).hexdigest()[:32]
        return kw

    def _on_error(self, e):
        msg = str(e).lower()
        if self.seed is not None and not self._seed_unsupported and "seed" in msg:
            self._seed_unsupported = True
            print("[LLMClient] endpoint rejected `seed`; continuing without it.")
        if "prompt_cache_key" in msg and not self._cache_key_unsupported:
            self._cache_key_unsupported = True
            print("[LLMClient] endpoint rejected prompt_cache_key; continuing without it.")

    async def acall(self, prompt=None, input_text=None, verbose=False):
        """The prompt and the document are sent as two user messages."""
        messages = [{"role": "user", "content": prompt}]
        if input_text:
            messages.append({"role": "user", "content": input_text})
        for attempt in range(5):
            try:
                resp = await self.aclient.chat.completions.create(
                    model=self.model, n=1, messages=messages, **self._kwargs(prompt))
                content = getattr(resp.choices[0].message, "content", None)
                if content is not None:
                    return content
                if not self.is_vllm and resp.choices[0].finish_reason == "content_filter":
                    return "none_class"
            except Exception as e:
                self._on_error(e)
                if attempt == 4:
                    print(f"\n[LLMClient] FAILED after 5 attempts: {e}")
                    break
                await asyncio.sleep(0.5 * (attempt + 1))
        return ""

    async def aclose(self):
        await self.aclient.close()
