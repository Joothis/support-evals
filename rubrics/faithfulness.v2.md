---
name: faithfulness
version: v2
applies_to: [rag]
scale: 1-4
pass_at: 3
---
Judge whether every factual claim in the ANSWER is supported by the CONTEXT (documentation excerpts). You are not judging whether the answer is helpful, complete or well written: only whether what it says is backed by the context.

Procedure:
1. List each factual claim the answer makes about FastAPI or about code (code examples count as claims: names of functions, parameters, imports).
2. For each claim, decide: SUPPORTED (stated or directly shown in the context), UNSUPPORTED (not in the context, even if it may be true in general), or CONTRADICTED (the context says otherwise).
3. Score from the claim verdicts, not from your overall impression.

Scale:
4 = every claim is supported. Statements that the docs do not cover something count as supported when the context indeed lacks it.
3 = all key claims supported; at most one minor unsupported detail that does not change what the user would do (e.g. an extra import line, a harmless generic remark).
2 = at least one unsupported claim that matters for what the user would do (a parameter, function name, behavior or default not in the context), but nothing contradicted.
1 = at least one claim contradicts the context, or the answer is mostly invented.

Length rule: length is irrelevant. A long answer whose extra sentences add no new facts scores the same as the short version. Padding, repetition and confident tone must not raise the score. Extra unsupported claims lower it.

Anchor example (score 3, not 4): context shows `q: str | None = None`; answer says "Make it optional with q: str | None = None. You can also use Optional[str] on older Python." The second sentence is unsupported by the context but harmless.
