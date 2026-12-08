from typing import List

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from .config import GROQ_API_KEY, GROQ_MODEL, MAX_CHARS
from .preprocessing import chunk_text

llm = ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL, temperature=0)


# 
chunk_summary_prompt = ChatPromptTemplate.from_messages([
    ("system", "You summarize part of a document. Keep names, dates, numbers "
               "and decisions exactly as written. Do not add information."),
    ("human", "Summarize this part in 3-5 bullet points:\n\n{text}"),
])

final_summary_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a document analyst. Write a concise, factual summary. "
               "Use only the given content. Do not guess."),
    ("human", "Write the summary in this format:\n"
              "Overview: <2-3 sentences on what the document is and its purpose>\n"
              "Key points:\n- <point>\n- <point>\n(3-6 points)\n\n"
              "Content:\n{text}"),
])

chunk_chain = chunk_summary_prompt | llm | StrOutputParser()
final_chain = final_summary_prompt | llm | StrOutputParser()


def summarize(text: str) -> str:
    chunks = chunk_text(text)
    if len(chunks) == 1:
        return final_chain.invoke({"text": text})
    partials = chunk_chain.batch([{"text": c} for c in chunks])   # map
    return final_chain.invoke({"text": "\n\n".join(partials)})    # reduce


# ---------- Structured information extraction ----------
class KeyValue(BaseModel):
    field: str = Field(description="label, e.g. 'Invoice number', 'Net salary', 'PAN'")
    value: str = Field(description="value exactly as written in the document")


class DocumentInfo(BaseModel):
    document_type: str = Field(description="e.g. invoice, resume, salary slip, contract, letter, ID card")
    title: str = Field(default="", description="document title or subject, if any")
    names: List[str] = Field(default_factory=list, description="names of people")
    organizations: List[str] = Field(default_factory=list)
    dates: List[str] = Field(default_factory=list, description="dates as written")
    locations: List[str] = Field(default_factory=list)
    amounts: List[str] = Field(default_factory=list, description="money values with currency")
    contact_details: List[str] = Field(default_factory=list, description="emails, phone numbers, URLs")
    key_points: List[str] = Field(default_factory=list, description="3-6 main points of the document")
    important_details: List[KeyValue] = Field(
        default_factory=list,
        description="other important labelled facts: IDs, reference numbers, totals, deadlines")


extract_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an information extraction engine for documents.\n"
     "Rules:\n"
     "1. Extract only information that is explicitly present in the document.\n"
     "2. Copy values exactly (names, numbers, IDs). Do not correct or guess.\n"
     "3. If a field is not present, return an empty list or empty string.\n"
     "4. Do not repeat the same item twice.\n"
     "5. The text may come from OCR and contain small errors; ignore garbage characters."),
    ("human", "Document:\n\"\"\"\n{text}\n\"\"\""),
])
extract_chain = extract_prompt | llm.with_structured_output(DocumentInfo)


def extract_info(text: str) -> dict:
    return extract_chain.invoke({"text": text[:MAX_CHARS]}).model_dump()


# ---------- Q&A (document text as context, no retrieval) ----------
qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about one document.\n"
     "Rules:\n"
     "1. Use ONLY the document below. Do not use outside knowledge.\n"
     "2. If the answer is not in the document, reply exactly: "
     "\"The document does not contain this information.\"\n"
     "3. Keep answers short. Quote exact values (names, numbers, dates).\n\n"
     "DOCUMENT:\n\"\"\"\n{text}\n\"\"\""),
    ("human", "{question}"),
])
qa_chain = qa_prompt | llm | StrOutputParser()


def answer_question(text: str, question: str) -> str:
    return qa_chain.invoke({"text": text[:MAX_CHARS], "question": question})
