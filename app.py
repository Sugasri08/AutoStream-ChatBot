import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough


def build_rag_chain():
    # Load embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load FAISS vectorstore
    vectorstore = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Groq LLM
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")
    )

    # Prompt
    prompt = ChatPromptTemplate.from_template(
        """
You are a helpful support assistant for AutoStream.

Use the context below to answer the question.
If the answer is not in the context, say you don't know.

Context:
{context}
e
Question:
{question}

Answer:
"""
    )

    # Format docs
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Build RAG chain
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    return rag_chain


def main():
    print("AutoStream Support Bot (type 'exit' to quit)")
    print("-" * 45)

    chain = build_rag_chain()

    while True:
        query = input("You: ")

        if query.lower() in ["exit", "quit"]:
            print("Bot: Goodbye! 👋")
            break

        try:
            response = chain.invoke(query)
            print(f"Bot: {response.content}\n")

        except Exception as e:
            print("Bot: Something went wrong 😬")
            print("Error:", str(e))


if __name__ == "__main__":
    main()
