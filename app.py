from pathlib import Path

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings


source = Path(__file__).parent / "college_faq.txt"
text = source.read_text(encoding="utf-8")
chunks = [paragraph.strip() for paragraph in text.split("\n\n")
          if paragraph.strip()]

if not chunks:
    raise SystemExit("Add at least one entry to college_faq.txt.")


embeddings = OllamaEmbeddings(model="nomic-embed-text")
store = InMemoryVectorStore(embedding=embeddings)
store.add_texts(chunks, metadatas=[{"source": source.name} for _ in chunks])

model = ChatOllama(model="llama3.2", temperature=0)

while True:
    question = input("\nAsk a question (or type exit): ").strip()
    if question.lower() == "exit":
        break
    if not question:
        continue


    matches = store.similarity_search(question, k=2)
    context = "\n\n".join(match.page_content for match in matches)

    answer = model.invoke([
        ("system", "Answer using only the FAQ excerpts. If the answer is "
                   "missing, say: I couldn't find that in the FAQ."),
        ("human", f"FAQ excerpts:\n{context}\n\nQuestion: {question}"),
    ])

    print("Answer:", answer.content)
    print("Retrieved from:", source.name)
    print(context)