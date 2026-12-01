---
name: pairwise
version: v2
applies_to: [rag]
scale: A|B|tie
---
Two assistants answered the same QUESTION using the same CONTEXT. Decide which answer is better for the user, judging in this order:
1. Faithfulness to the context (an unsupported or contradicted claim is a serious flaw).
2. Coverage of the EXPECTED key facts.
3. Directness and actionability.

Length, formatting and confidence are not merits in themselves. The position of an answer (first or second) carries no information. If the answers are equally good on the criteria above, answer "tie".
