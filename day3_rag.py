# day3_rag.py
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.chat_models import ChatOllama


# -----------------------------
# load file and split into chunks
# -----------------------------
loader = TextLoader("data.txt")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)

print("chunks created:", len(chunks))


# -----------------------------
# create embeddings + store in chroma
# -----------------------------
embedding_model = OllamaEmbeddings(model="nomic-embed-text")

db = Chroma.from_documents(
    chunks,
    embedding_model,
    persist_directory="db"
)

print("stored in vector db")


# -----------------------------
# retriever
# -----------------------------
retriever = db.as_retriever(search_kwargs={"k": 3})


# -----------------------------
# llm
# -----------------------------
llm = ChatOllama(model="qwen2.5:1.5b")


# -----------------------------
# simple rag function
# -----------------------------
def ask_question(q):
    docs = retriever.invoke(q)

    context = ""
    for d in docs:
        context += d.page_content + "\n\n"

    prompt = f"""
Use the context below to answer the question.

Context:
{context}

Question:
{q}

Answer:
"""

    res = llm.invoke(prompt)

    return docs, res.content


# -----------------------------
# test questions
# -----------------------------
questions = [
    "what is this document about?",
    "explain the main idea",
    "give a short summary"
]

print("\n--- RAG OUTPUT ---\n")

for q in questions:
    print("Question:", q)

    retrieved, ans = ask_question(q)

    print("\nRetrieved chunks:")
    for i, r in enumerate(retrieved):
        print(f"\n{i+1}.", r.page_content)

    print("\nAnswer:")
    print(ans)

    print("\n----------------------\n")