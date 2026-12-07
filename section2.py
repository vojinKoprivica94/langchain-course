from typing import List
from pydantic import BaseModel, Field


from dotenv import load_dotenv
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_anthropic import ChatAnthropic
from langchain_tavily import TavilySearch #langchain tool


class Source(BaseModel):
    """Schema for a source used by the agent"""
    
    url:str = Field(description="The URL of the source")
    
class AgentResponse(BaseModel):
    """Schema for agent reposne with answer and source"""
    
    answer:str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(default_factory=List, description="List of sources used to generate the answer")



load_dotenv()
# option without tavily SDK
from tavily import TavilyClient
tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool that searches over internet

    Args:
        query: The query to search for

    Returns:
        The search result
    """
    print(f"Searching for {query}")
    return tavily.search(query=query)




llm = ChatAnthropic(model="claude-haiku-5-5")
#tools = [TavilySearch()] #built in Tavily search based on Tavily SDK
tools = [search]
prompt = ChatPromptTemplate.from_messages(
    [
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)
agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools)
structured_llm = llm.with_structured_output(AgentResponse)


def main():
    response = agent_executor.invoke({"input": "search for 3 job postings for an ai engineer using langchain in Serbia"})
    print(response["output"][1]['text'])
    
    parsed = structured_llm.invoke(f"Convert the following answer into the {AgentResponse} schema:\n\n{response['output']}")
    print(parsed.model_dump())

if __name__ == "__main__":
    main()