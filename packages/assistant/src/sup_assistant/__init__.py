"""sup-assistant: the system under test. An IT-support assistant over the FastAPI docs.

Three capabilities, evaluated differently:
- `rag`: answer questions from the docs, with citations (graded on retrieval recall and faithfulness)
- `tools`: helpdesk tool calls (graded on the right tool and arguments)
- `extract`: messy ticket text -> `TicketExtract` JSON (graded on schema and field match)
"""

__version__ = "0.0.0"
