import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field


load_dotenv()


class User(BaseModel):
    name: str = Field(description="The name of the user")
    age: int = Field(description="The age of the user")
    companies: list[str] = Field(
        description="The companies associated with the user")
    net_worth: str = Field(description="The net worth of the user")


class Agent:
    def __init__(self):
        self.llm = ChatGroq(model='openai/gpt-oss-20b', temperature=0.1)

    def chat(self):
        structured_llm = self.llm.with_structured_output(
            User, method='json_schema')

        response = structured_llm.invoke('Elon Reeve Musk (/ˈiːlɒn/ ⓘ EE-lon; born June 28, 1971) is a businessman, industrialist, and former public official who is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX. Musk has been the wealthiest person in the world since 2025, and briefly became the only trillionaire (in terms of US dollars) in June 2026; as of September 2026, Forbes estimates his net worth to be US$964 billion.')

        print(response)


def main():

    agent = Agent()
    agent.chat()


if __name__ == '__main__':
    main()


# def chat(self):
#         history = [
#             HumanMessage('I am tired'),
#             AIMessage('>>>Ich bin mude<<<'),
#             HumanMessage('I hate you'),
#             AIMessage('>>>Ich hasse dich<<<')
#         ]
#         prompt = ChatPromptTemplate.from_messages([
#             ('system', 'You are a translator from {origin} to {to}'),
#             MessagesPlaceholder(variable_name='history_variable'),
#             ('human', '{input}')
#         ])

#         chain = prompt | self.llm

#         response = chain.invoke({
#             'history_variable': history,
#             'origin': 'English',
#             'to': 'German',
#             'input': 'I am tired'
#         })

#         print(response.content)
