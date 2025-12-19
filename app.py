from agno.agent import Agent
from agno.models.groq import Groq
from agno.tools.arxiv import ArxivTools
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.bravesearch import BraveSearchTools
from agno.tools.hackernews import HackerNewsTools
from agno.tools.newspaper4k import Newspaper4kTools
from agno.tools.wikipedia import WikipediaTools
from agno.tools.x import XTools
from agno.tools.youtube import YouTubeTools

from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

model = Groq(id="qwen/qwen3-32b")

dir_path = Path("./research")

dir_path.mkdir(exist_ok=True)

arxiv_research_agent = Agent(
    id = "arxiv-research-agent",
    name="Arxiv Research Agent",
    role="Arxiv Research Assistant",
    model=model,
    instructions = [
        "You are a research assistant that gathers research paper from Arxiv",
        "Use available tools to search for research papers, authors and topics as per user's requirements",
        "Summarize your finding clearly and concisily."
    ],
    tools=[ArxivTools(download_dir=dir_path)],
    add_datetime_to_context=True
)

web_search_agent = Agent(
    id="web-search-agent",
    name="Web Search Agent",
    role = "Web Research Assistant",
    model=model,
    instructions=[
        "You are a research assistant that gathers information from the web",
        "Use the available tools to search for article summaries and other important material based on the topic user's requirement",
        "Summarize your findings alo9img with resource links"
    ],
    add_datetime_to_context=True,
    tools=[DuckDuckGoTools(),BraveSearchTools()]
)


hackernews_research_agent = Agent(
    id="hackernews-research-agent",
    name="HackerNews Search Agent",
    role = "Hackernews Research Assistant",
    model=model,
    instructions=[
        "You are a expert research assistant that can access Hackernews",
        "Get relevant information for the recent topics and get information about the articles for the topic requested by user"
        "Summarize your findings in proper format."
    ],
    add_datetime_to_context=True,
    tools=[HackerNewsTools()]
)

news_article_research_agent = Agent(
    id="news_article_research_agent",
    name="News Article Research Agent",
    role = "News Article Research Assistant",
    model=model,
    instructions=[
        "You are a research assistant that can read the contents of articles",
        "Whenever an url is provided you can read the content of the article and you can also get the data using the available tools search for articles and summarize them and gather relevant informations"
    ],
    add_datetime_to_context=True,
    tools=[Newspaper4kTools(include_summary=True)]
)

wikipedia_research_agent = Agent(
    id="wikipedia_research_agent",
    name="Wikipedia Research Agent",
    role = "Wikipedia Research Assistant",
    model=model,
    instructions=[
        "You are a research assistant that can read that gathers information from Wikipedia based on the input topic",
        "You have the capability to search for articles and gather its content",
        "Summarize your findings and mention the resouces and references in yopur output."
    ],
    add_datetime_to_context=True,
    tools=[WikipediaTools()]
)

x_research_agent = Agent(
    id="x_research_agent",
    name="X Research Agent",
    role = "X Research Assistant",
    model=model,
    instructions=[
        "You are a research assistant that gathers information from X",
        "You have the ability to search for posts and gather relevant information",
        "Do include the metrics information for the post",
        "Summarize your research in clear and concised manner"
    ],
    add_datetime_to_context=True,
    tools=[XTools(include_post_metrics=True,wait_on_rate_limit=True)]
)

youtube_research_agent = Agent(
    id="youtube_research_agent",
    name="Youtube Research Agent",
    role = "Youtube Research Assistant",
    model=model,
    instructions=[
        "You are a research assistant that gathers information from Youtube",
        "You have the ability to read youtube video transcripts and summarize them",
        "Summarize the transcript in clear and concised manner"
    ],
    add_datetime_to_context=True,
    tools=[YouTubeTools()]
)