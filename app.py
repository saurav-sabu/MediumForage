from agno.agent import Agent
from agno.team import Team
from agno.os import AgentOS
from agno.db.sqlite import SqliteDb
from agno.models.groq import Groq
from agno.tools.arxiv import ArxivTools
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.hackernews import HackerNewsTools
from agno.tools.newspaper4k import Newspaper4kTools
from agno.tools.wikipedia import WikipediaTools
from agno.tools.x import XTools
from agno.tools.youtube import YouTubeTools
from agno.tools.gmail import GmailTools
from agno.tools.local_file_system import LocalFileSystemTools


from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

db = SqliteDb(
    db_file="memory.db",
    session_table="session_table"
)

model = Groq(id="openai/gpt-oss-120b")

dir_path = Path("./research")

dir_path.mkdir(exist_ok=True)

target_directory = Path("./output")
target_directory.mkdir(exist_ok=True)

arxiv_research_agent = Agent(
    id = "arxiv-research-agent",
    name="Arxiv Research Agent",
    role="Arxiv Research Assistant",
    db=db,
    add_history_to_context=True,
    read_chat_history=True,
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
    db=db,
    add_history_to_context=True,
    read_chat_history=True,
    instructions=[
        "You are a research assistant that gathers information from the web",
        "Use the available tools to search for article summaries and other important material based on the topic user's requirement",
        "Summarize your findings along with resource links"
    ],
    add_datetime_to_context=True,
    tools=[DuckDuckGoTools()]
)


hackernews_research_agent = Agent(
    id="hackernews-research-agent",
    name="HackerNews Search Agent",
    role = "Hackernews Research Assistant",
    model=model,
    db=db,
    add_history_to_context=True,
    read_chat_history=True,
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
    db=db,
    add_history_to_context=True,
    read_chat_history=True,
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
    db=db,
    add_history_to_context=True,
    read_chat_history=True,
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
    db=db,
    add_history_to_context=True,
    read_chat_history=True,
    instructions=[
        "You are a research assistant that gathers information from X",
        "You have the ability to search for posts and gather relevant information",
        "Do include the metrics information for the post",
        "Summarize your research in clear and concised manner"
    ],
    add_datetime_to_context=True,
    tools=[XTools(include_post_metrics=True,wait_on_rate_limit=True,include_tools=["search_posts"])]
)

youtube_research_agent = Agent(
    id="youtube_research_agent",
    name="Youtube Research Agent",
    role = "Youtube Research Assistant",
    db=db,
    add_history_to_context=True,
    read_chat_history=True,
    model=model,
    instructions=[
        "You are a research assistant that gathers information from Youtube",
        "You have the ability to read youtube video transcripts and summarize them",
        "You can also read metadata related to Youtube videos",
        "You can also fetch timestamps of the particular video",
        "Summarize the transcript in clear and concised manner"
    ],
    add_datetime_to_context=True,
    tools=[YouTubeTools()]
)

gmail_agent = Agent(
    id="gmail_agent",
    name="Gmail Agent",
    db=db,
    add_history_to_context=True,
    read_chat_history=True,
    role = "Manages mails through Gmail",
    model=model,
    instructions=[
        "You are a helpful agent that can draft messages using gmail",
        "You have the capability to draft mails, read mails and send mails whenever requested by the user",
        "Make sure to always confirm the draft before sending it to the email id",
        "You have the capability to search for mails and read them."
        "Make sure to write the mails in the proper format with relevant subject line"
    ],
    add_datetime_to_context=True,
    tools=[GmailTools(port=8000)]
)

medium_article_team = Team(
    id = "medium-article-generation-team",
    name="Medium Article Generation Team",
    role="Team Leader which manages research and content creation",
    db=db,
    add_history_to_context=True,
    read_chat_history=True,
    members=[arxiv_research_agent,
             web_search_agent,
             hackernews_research_agent,
             news_article_research_agent,
             wikipedia_research_agent,
             x_research_agent,
             youtube_research_agent,
             gmail_agent],
    model=model,
    instructions=[
        "You are a team leader managing multiple sub agents in your team",
        "You have access to mul;tiple agents which can do the research based on the topic on various sources",
        "such as arxiv, x, wikipedia,youtube,hacker news, newspaper articles, web search using brave, duckduckgo",
        "You also have the capability to read and write emails",
        "Your task is to understand the topic given by the user and which relevant research information from your team members",
        "Once you have enough research material your primary task is to create medium(platform) styled articles",
        "For checking how articles are written on the medium, you can use the article research agent",
        "Once you have created the medium article, show the user the final draft",
        "Only when the user comnfirms the draft, save it in the filesysten in a markdown format as a .md using the filename suggested by the user.",
        "If the user does not give filename, then use a self created name based on the topic on which the article was written."
    ],
    add_datetime_to_context=True,
    tools=[LocalFileSystemTools(target_directory=target_directory,default_extension="md")],
    stream=True,
    markdown=True
)


agent_os = AgentOS(
    id="medium-article-os",
    name="Medium Article Generator OS",
    description="An agent that conducts research of latest tech topics across multiple platform and generates medium articles based on findings",
    teams = [medium_article_team]
)

app = agent_os.get_app()

if __name__ == "__main__":
    agent_os.serve(
        app="app:app",
        reload=True
    )