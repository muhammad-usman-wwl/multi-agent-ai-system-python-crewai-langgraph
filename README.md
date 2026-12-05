# Multi-Agent AI System in Python — CrewAI + LangGraph

Source code for the Simplified Dev Code Camp tutorial
"Build a Multi-Agent AI System in Python — CrewAI + LangGraph Tutorial".

One project, two frameworks:

- **`crew.py`** — a 3-agent content crew built with **CrewAI**
  (Researcher → Writer → Reviewer) that turns raw source notes into a
  finished blog post (`blog_post.md`).
- **`graph.py`** — the same pipeline rebuilt with **LangGraph** as a
  state graph with a conditional edge: the reviewer can send the draft
  back to the writer for revisions (max 2 loops) before the final post
  is saved (`blog_post_graph.md`).

Both run **100% locally and free** on [Ollama](https://ollama.com)
with the open-weights model `qwen2.5:1.5b`. No API key, no cost.
In `crew.py` the model is chosen in a single `LLM(...)` line — swap it
to `anthropic/claude-sonnet-4-5` (plus an `ANTHROPIC_API_KEY`) if you
want to run the same crew on Claude.

## Run it

```bash
# 1. Install Ollama (https://ollama.com) and pull the free local model
ollama pull qwen2.5:1.5b

# 2. Install the Python packages
pip install crewai crewai-tools langgraph langchain-ollama

# 3. Run the CrewAI version
python crew.py

# 4. Run the LangGraph version
python graph.py
```

Requires Python 3.10–3.13. Input: `source_notes.txt` (raw research
notes the Researcher agent reads with a file tool). Outputs:
`blog_post.md` and `blog_post_graph.md`.
