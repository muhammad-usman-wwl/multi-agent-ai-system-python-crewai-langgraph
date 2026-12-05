"""The same pipeline as a LangGraph state graph.

CrewAI gave us a team and a fixed order. LangGraph gives us a
graph: nodes, edges, shared state - and one thing a sequential
crew cannot do: a LOOP. Here the reviewer can send the draft
back to the writer until it is good enough (max 2 revisions).

Same local model, same source notes, same goal:
a finished blog post, saved to blog_post_graph.md.
"""

from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

llm = ChatOllama(model="qwen2.5:1.5b", temperature=0.3, num_predict=1200)

MAX_LOOPS = 2


# --- Shared state: everything the graph knows lives here ---
class PostState(TypedDict):
    notes: str
    outline: str
    draft: str
    feedback: str
    verdict: str
    loops: int
    final: str


# --- Nodes: one function per agent job ---
def research(state: PostState):
    print("\n===== NODE: research =====")
    prompt = (
        "You are a tech researcher. Read these source notes and "
        "return a bullet list of the key facts, then an outline "
        "with a title and one heading per main point. Plain "
        "text bullets only: no Markdown headings, no code "
        "fences, no tables, and do not use the words 'Key "
        "Facts', 'Outline' or 'Style Notes'.\n\n"
        + state["notes"]
    )
    reply = llm.invoke(prompt)
    return {"outline": reply.content}


def write(state: PostState):
    print(f"\n===== NODE: write (pass {state['loops'] + 1}) =====")
    prompt = (
        "You are a technical writer. Write a blog post in "
        "Markdown, about 300 words and never more than 350, "
        "from this outline. Short intro, one section per "
        "heading, example commands in code blocks. Write a "
        "finished article for "
        "readers: your only headings are the title line and "
        "one heading per Docker command - no 'Key Facts', "
        "'Outline' or 'Style Notes' sections.\n\nOUTLINE:\n" + state["outline"]
    )
    if state["feedback"]:
        prompt += (
            "\n\nA reviewer asked for these fixes - apply "
            "every one of them:\n" + state["feedback"]
        )
    reply = llm.invoke(prompt)
    return {"draft": reply.content, "loops": state["loops"] + 1}


def review(state: PostState):
    print("\n===== NODE: review =====")
    prompt = (
        "You are a strict editor with a checklist the writer "
        "has never seen. Run these four tests on the draft: "
        "(1) every claim matches the source notes, (2) there "
        "is one section per Docker command, (3) search the "
        "draft for the exact heading '## Quick reference' - "
        "the post must END with that Markdown table, two "
        "columns: Command and What it does, (4) search the "
        "draft for a code fence: a line with three backticks "
        "- every example command must sit inside one, and "
        "the post must start with a '# ' title line. If the "
        "exact text '## Quick reference' does not appear in "
        "the draft, test (3) FAILS. If no line contains "
        "three backticks, test (4) FAILS. If ANY test "
        "fails, your verdict MUST be REVISE - no exceptions "
        "for good writing. First line of "
        "your reply must be exactly 'VERDICT: APPROVED' if "
        "all four hold, or 'VERDICT: REVISE' if anything "
        "fails. After that line, give one short line of "
        "feedback naming what to fix.\n\nSOURCE NOTES:\n"
        + state["notes"] + "\n\nDRAFT:\n" + state["draft"]
    )
    reply = llm.invoke(prompt)
    lines = reply.content.strip().splitlines()
    verdict = "APPROVED" if "APPROVED" in lines[0].upper() else "REVISE"
    feedback = lines[1] if len(lines) > 1 else ""
    print(f"Reviewer verdict: {verdict}")
    update = {"verdict": verdict, "feedback": feedback}
    if verdict == "APPROVED":
        update["final"] = state["draft"]
    return update


# --- The routing decision: loop back or finish ---
def route(state: PostState):
    if state["verdict"] == "REVISE" and state["loops"] <= MAX_LOOPS:
        return "write"
    return END


# --- Wire the graph together ---
builder = StateGraph(PostState)
builder.add_node("research", research)
builder.add_node("write", write)
builder.add_node("review", review)

builder.add_edge(START, "research")
builder.add_edge("research", "write")
builder.add_edge("write", "review")
builder.add_conditional_edges("review", route)

app = builder.compile()

if __name__ == "__main__":
    notes = open("source_notes.txt").read()
    result = app.invoke(
        {
            "notes": notes,
            "outline": "",
            "draft": "",
            "feedback": "",
            "verdict": "",
            "loops": 0,
            "final": "",
        }
    )
    post = result["final"] or result["draft"]
    with open("blog_post_graph.md", "w") as f:
        f.write(post)
    print("\n===== FINAL POST SAVED TO blog_post_graph.md =====")
    print(f"Write passes used: {result['loops']}")
    print(post[:300])
