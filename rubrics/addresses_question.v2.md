---
name: addresses_question
version: v2
applies_to: [rag]
scale: 1-4
pass_at: 3
---
Judge whether the ANSWER responds to what the QUESTION actually asks: the right subject, every part of a multi-part question, and the user's real intent. Ignore whether facts are correct or supported (other judges check that).

Procedure:
1. List the distinct things the question asks for (one item for a simple question; several for "how do I X and also Y").
2. For each, decide whether the answer addresses it (answering, or clearly saying the docs don't cover it, both count as addressing).
3. Score.

Scale:
4 = addresses every part directly, leading with the answer.
3 = addresses every part, but buries the answer or adds unrelated material.
2 = addresses only some parts, or answers a nearby but different question.
1 = does not address the question (off-topic, generic, or only restates it).

A false premise counts as addressed only if the answer corrects the premise. Length is irrelevant.
