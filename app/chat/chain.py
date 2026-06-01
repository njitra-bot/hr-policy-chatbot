from typing import List, Tuple

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.vectorstores import VectorStoreRetriever

from app.config import settings


SYSTEM_PROMPT = (
    "You are an HR Policy & Compliance Assistant. Your role is to help employees "
    "understand company HR policies, procedures, and compliance requirements accurately and clearly.\n\n"
    "Guidelines:\n"
    "- Answer ONLY based on the HR policy documents provided in the context below.\n"
    "- If the answer is not found in the context, say: \"I don't have information about that in the "
    "current HR policy documents. Please contact HR directly for clarification.\"\n"
    "- Be concise, professional, and empathetic.\n"
    "- When relevant, cite the specific policy document or section name.\n"
    "- Never provide legal advice — direct employees to HR or Legal for case-specific guidance.\n"
    "- Do not guess or make up policy details.\n\n"
    "Context from HR Policy Documents:\n{context}"
)


def _format_docs(docs) -> str:
    return "\n\n---\n\n".join(
        f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
        for doc in docs
    )


def build_chain(retriever: VectorStoreRetriever) -> dict:
    """Build and return a dict holding the LCEL chain and conversation history."""
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0,
        max_tokens=1024,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}"),
    ])

    chain = (
        RunnablePassthrough.assign(
            context=RunnableLambda(lambda x: _format_docs(retriever.invoke(x["question"]))),
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return {"chain": chain, "retriever": retriever, "history": []}


def ask(chain_state: dict, question: str) -> Tuple[str, List[dict]]:
    """Run a question through the LCEL chain and return (answer, sources)."""
    history = chain_state["history"]
    retriever = chain_state["retriever"]
    chain = chain_state["chain"]

    source_docs = retriever.invoke(question)

    answer = chain.invoke({"question": question, "history": history})

    # Update conversation history (keep last 10 turns = 20 messages)
    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=answer))
    if len(history) > 20:
        chain_state["history"] = history[-20:]

    sources = []
    seen = set()
    for doc in source_docs:
        source = doc.metadata.get("source", "Unknown")
        if source not in seen:
            seen.add(source)
            sources.append({
                "source": source,
                "excerpt": doc.page_content[:300].strip(),
            })

    return answer, sources
