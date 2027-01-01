from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import Optional, Literal ,List
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()

model = ChatGroq(model ="qwen/qwen3.8-27b")

class Review(BaseModel):
    sentiment: Literal["positive", "neutral", "negative"] = Field(description="Sentiment of review")
    positive_points: List = Field(description= "Positive points of review")
    negative_points: List = Field(description= "negative points of review")

parser = PydanticOutputParser(pydantic_object= Review)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful assistant who analyze product reviews.\n {format_instruction}"),
    ("human", "{review}")
]).partial(format_instruction = parser.get_format_instructions())

chain = prompt | model | parser

result = chain.invoke({"review": "The laptop has good battery and performance but delivery was late and box is damaged"})

print(result)