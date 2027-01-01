from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from typing import Optional, List
load_dotenv()

model = ChatGroq(model ="qwen/qwen3.8-27b")

loader = PyPDFLoader("cv.pdf")
docs = loader.load()

class Experience(BaseModel):
    role: str = Field(description="job role in company")
    join_date: Optional[str] = Field(description="date of joining")
    end_date: Optional[str] = Field(description= "Job end date")

class Resume(BaseModel):
    experience: list[Experience] = Field(description= "List of all experience")
    sills: list[str] = Field(description= "List of all the skills. Do not include languages or other details")

parser = PydanticOutputParser(pydantic_object= Resume)

message1 = ChatPromptTemplate.from_messages([
    ("system", "You are helpful resume assistance who extract details from provided resume/CV text \n {format_instructions}"),
    ("human", "Extract details from following resume details: \n {cv_input}"),
]).partial(format_instructions = parser.get_format_instructions())

cvText = " "
for doc in docs:
    cvText = cvText + (doc.page_content)

chain1 = message1 | model | parser

resumeData = chain1.invoke({"cv_input": cvText})

message2 = ChatPromptTemplate.from_messages([
    ("system", "Be a hiring manager who checks the job details and provided CV/Resume details in json format and recommend if the applicant is good for job"),
    ("human", "Job description: {job_description} \n\n CV/Resume: {resume}")
])

job_description = "We’re hiring someone to respond to incoming inquiries fast, screen buyer/investor interest, and close property deals. You’ll follow up via phone, WhatsApp, and email, log and update CRM pipelines, book site visits or virtual tours, and guide qualified prospects through negotiation to closing. Ideal candidates have sharp communication skills, persistence in outbound/inbound follow-up, and prior real estate or inside-sales experience."

parser2 = StrOutputParser()

chain2 = message2 | model | parser2

final_result = chain2.invoke({"job_description": job_description, "resume": resumeData})

print(final_result)

