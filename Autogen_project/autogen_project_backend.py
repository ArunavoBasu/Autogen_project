from __future__ import annotations

import asyncio
import os
from dotenv import load_dotenv
from typing import AsyncGenerator, List, Dict

import arxiv     ##---> this library in python, searchs and gives us the result only for research papers and other study rerlated things.

from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.agents import AssistantAgent
from autogen_core.models import ModelFamily
from autogen_core.tools import FunctionTool
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat


## Loading the api key--------------------------------------
load_dotenv()
api_key = os.getenv('GROQ_API_KEY')

## If anyone is having an OpenAI api key then for them below is the format they can use-------
# model_client = OpenAIChatCompletionClient(
#     api_key=api_key,
#     model='gpt-4o-mini'
# )

## Initializing model client----------------------------------
custom_model_client = OpenAIChatCompletionClient(
    api_key=api_key,
    base_url= "https://api.groq.com/openai/v1",
    model="openai/gpt-oss-120b",
    # model= "llama-3.1-8b-instant",
    model_info={
                    "vision": True,
                    "function_calling": True,
                    "json_output": False,
                    "family": ModelFamily.R1,
                    "structured_output": True,
                },
)

#---------------------------------------------------------------------------------
# 1. Tool Definition
#---------------------------------------------------------------------------------
def arxiv_search(query: str, max_results: int )-> List[Dict]:
    """
    Returns a compact list of arXiv papers matching *query*

    Each element contains: ``authors``, ``title``, ``published``, ``summary`` and ``pdf_url``.
    The helper is wraped as an Autogen *FunctionTool* below so it can be invoked by the agents through the normal tool-use mechanism
    """
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    papers: List[Dict] = []
    for result in client.results(search):
        papers.append(
            {
                "title": result.title,
                "authors": [author.name for author in result.authors],
                "summary": result.summary,
                "pdf_url": result.pdf_url,
                "published": result.published.strftime("%Y-%m-%d")
            }
        )
    return papers

arxiv_tool = FunctionTool(
    arxiv_search,
    description="Searches arXiv and returns upto *max_results* papers, each containing, 'title', 'authors', 'publication date', 'summary' and 'pdf urls' "
)

#---------------------------------------------------------------------------------
# 2. Agent and team factory
#---------------------------------------------------------------------------------
def build_team()-> RoundRobinGroupChat:
    """Create and returns a two agent *RoundRobinChat* team"""

    ### Agent that only calls arXiv tools and forwards top-N papers
    search_agent = AssistantAgent(
        name='search_agent',
        description= "Crafts arXiv queries and retrieves candidate papers",
        system_message=(
            "Given an user topic, think of the best arXiv query and call the provided tool"
            "Always fetch five times the paper requested so that you can down select the most relevant ones"
            "When the tool returns, choose exactly the numbers of paper requested and pass as concise JSON to the summarizer"
        ),
        tools=[arxiv_tool],
        model_client=custom_model_client,
        reflect_on_tool_use=True
    )

    ### Agent that writes the final literature review
    summarizer = AssistantAgent(
        name="summarizer",
        description="Produces a small markdown review from provided papers.",
        system_message="You are an expert researcher. When you receive the JSON list of paper write a literatur report review in Markdown :\n"\
                        "1. Start with a 2-3 sentence introduction of the topic \n"\
                        "2. Then include one bullet per paper with: title (Markdown link), authors, the specific problems tackled, and it's key contribution.\n"\
                        "3. Close with a single sentence takeaway",
        model_client=custom_model_client
    )

    return RoundRobinGroupChat(
        participants=[search_agent, summarizer],
        max_turns=2
    )


#---------------------------------------------------------------------------------
# 3. Orchestrator
#---------------------------------------------------------------------------------
async def run_literature_review(
        topic: str,
        num_of_papers: int
)-> AsyncGenerator[str, None]:
    """Yield strings representing the the conversation in real time"""

    team = build_team()
    task_prompt = f"Conduct a literature review on the topic = {topic} and return exactly {num_of_papers} papers"

    async for msg in team.run_stream(task=task_prompt):
        if isinstance(msg, TextMessage):
            yield f"{msg}\n\n\n{msg.source}: {msg.content}"


#---------------------------------------------------------------------------------
# 4. CLI testing
#---------------------------------------------------------------------------------
if __name__ == "__main__":
    async def demo()-> None:
        async for line in run_literature_review(topic="Agentic AI in Banking domain", num_of_papers=5):
            print(line)

    asyncio.run(demo())