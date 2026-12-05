"""Content Crew - a multi-agent system built with CrewAI.

Three agents work like a small editorial team:
  Researcher -> Writer -> Reviewer
They turn raw source notes into a finished blog post.

Runs 100% locally on Ollama - no API key, no cost.
Want Claude instead? Change ONE line below:
    llm = LLM(model="anthropic/claude-sonnet-4-5")
and put your ANTHROPIC_API_KEY in a .env file. Everything else
in this file stays exactly the same.
"""

import os

os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"

from crewai import LLM, Agent, Crew, Process, Task
from crewai_tools import FileReadTool

# --- The brain: one line picks the model for every agent ---
llm = LLM(model="ollama/qwen2.5:1.5b", base_url="http://localhost:11434", max_tokens=1200)

# --- A real tool: the researcher reads our notes file itself ---
read_notes = FileReadTool(file_path="source_notes.txt")

# --- The team: role, goal and backstory for every agent ---
researcher = Agent(
    role="Tech Researcher",
    goal="Extract the key facts and a clear outline "
    "from the raw source notes",
    backstory="You are a careful researcher. You read source "
    "material closely and never invent facts that are not in it.",
    tools=[read_notes],
    llm=llm,
    verbose=True,
)

writer = Agent(
    role="Technical Writer",
    goal="Turn the research outline into an engaging, "
    "accurate blog post in Markdown",
    backstory="You write friendly, practical tutorials for "
    "developers. Short paragraphs, real examples, no fluff.",
    llm=llm,
    verbose=True,
)

reviewer = Agent(
    role="Editor and Quality Reviewer",
    goal="Polish the draft and make sure every claim in it "
    "matches the source notes",
    backstory="You are a strict editor. You fix mistakes, "
    "tighten the language and cut anything the source "
    "material does not support.",
    llm=llm,
    verbose=True,
)

# --- The work: one task per agent, in order ---
research_task = Task(
    description="Read the file source_notes.txt with your file "
    "tool - the ENTIRE file in one call, without start_line "
    "or line_count. Pull out the key facts about the topic "
    "'{topic}' and turn them into a clear outline "
    "for a blog post: a title idea, an intro angle, "
    "and one section per main point. Keep it compact: "
    "short bullets only, no explanations.",
    expected_output="A bullet list of the key facts, followed "
    "by a blog post outline with a title and "
    "one heading per section.",
    agent=researcher,
)

writing_task = Task(
    description="Write the full blog post from the research "
    "outline. Markdown format, about 300 words and "
    "never more than 350. Start with a '# ' title "
    "line, then a short intro, one section per heading "
    "with each example command in a fenced code block "
    "(triple backticks), and a one-line encouraging "
    "closing. Write a finished article for readers - "
    "no sections called 'Key Facts', 'Outline' or "
    "'Style Notes', and no 'Why it is useful' "
    "subsections - keep one section per command.",
    expected_output="A complete blog post in Markdown, ready "
    "to publish after review.",
    agent=writer,
)

review_task = Task(
    description="Review the draft blog post against the "
    "original source notes. You receive two earlier "
    "results: the research outline and the writer's "
    "draft. Work ONLY on the writer's draft - the blog "
    "post with the title and the command sections. "
    "Never return the research material instead of the "
    "post. Fix anything inaccurate, "
    "tighten the language, keep the Markdown format "
    "and the code blocks. Make sure the post starts "
    "with a '# ' title line and every example command "
    "sits in a fenced code block - fix the format if "
    "it does not. Return the post itself - never wrap "
    "the whole post in a code fence, and do not add "
    "sections called 'Key Facts', 'Outline' or 'Style "
    "Notes'. Return the final, polished "
    "post - nothing else.",
    expected_output="The final, publication-ready blog post "
    "in Markdown.",
    agent=reviewer,
    output_file="blog_post.md",
)

# --- The crew: agents + tasks + a sequential process ---
crew = Crew(
    agents=[researcher, writer, reviewer],
    tasks=[research_task, writing_task, review_task],
    process=Process.sequential,
    verbose=True,
)

if __name__ == "__main__":
    result = crew.kickoff(
        inputs={"topic": "5 Docker Commands Every Developer Should Know"}
    )
    print("\n===== FINAL POST SAVED TO blog_post.md =====")
    print(result.raw[:300])
