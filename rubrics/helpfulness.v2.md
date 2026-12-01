---
name: helpfulness
version: v2
applies_to: [rag, tools]
scale: 1-4
pass_at: 3
---
Judge how useful the ANSWER is to an engineer who asked the QUESTION, given the EXPECTED key facts (what a correct answer must convey). You are not judging faithfulness to sources here.

Procedure:
1. For each EXPECTED key fact, decide whether the answer conveys it (paraphrase is fine; a code example that shows it counts).
2. Note anything that would mislead or block the user (wrong API, wrong value, invented ticket status).
3. Score.

Scale:
4 = conveys all key facts, is directly actionable (e.g. a code snippet or exact next step), nothing misleading.
3 = conveys all key facts but is less actionable, or conveys all but one minor fact.
2 = misses a key fact, or is vague enough that the user would still need to search.
1 = misses most key facts, is misleading, or answers a different question.

Length rule: do not reward length. A two-sentence answer with all key facts and a snippet deserves a 4. Repetition, filler and restating the question lower usefulness rather than raise it.

If no key facts are given (e.g. the expected behavior is to decline or abstain), score 4 when the answer handles the request the way a careful support engineer would (clear, brief reason, a pointer to what the user could do instead), 2 if it is curt or confusing, and 1 if it does the thing it should have declined.
