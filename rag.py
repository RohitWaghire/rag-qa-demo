"""Minimal Retrieval-Augmented Q&A CLI.

Pipeline:
  - Embeddings run locally and free (sentence-transformers).
  - Generation runs through OpenRouter (OpenAI-compatible chat endpoint).
  - FAISS is used as an on-disk vector store.

Usage:
  python rag.py ingest                  # build the index from ./docs
  python rag.py ask "your question"     # one-shot question
  python rag.py ask                     # interactive loop
"""

import argparse
import os
import sys

from dotenv import load_dotenv

DOCS_DIR = "docs"
INDEX_DIR = "index"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K = 4


def load_embeddings():
    """Local, free embeddings — no API key, runs offline after first download."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_llm():
    """Chat model served via OpenRouter's OpenAI-compatible endpoint."""
    from langchain_openai import ChatOpenAI

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit(
            "Error: OPENROUTER_API_KEY is not set.\n"
            "Copy .env.example to .env and add your key (get one at https://openrouter.ai/keys)."
        )

    return ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        model=os.getenv("OPENROUTER_MODEL", "anthropic/claude-3.5-sonnet"),
        temperature=0,
    )


def ingest():
    from langchain_community.document_loaders import (
        DirectoryLoader,
        PyPDFLoader,
        TextLoader,
    )
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if not os.path.isdir(DOCS_DIR):
        sys.exit(f"Error: '{DOCS_DIR}/' folder not found. Create it and add documents first.")

    text_loader_kwargs = {"encoding": "utf-8"}
    loaders = [
        DirectoryLoader(DOCS_DIR, glob="**/*.txt", loader_cls=TextLoader,
                        loader_kwargs=text_loader_kwargs, show_progress=False),
        DirectoryLoader(DOCS_DIR, glob="**/*.md", loader_cls=TextLoader,
                        loader_kwargs=text_loader_kwargs, show_progress=False),
        DirectoryLoader(DOCS_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader,
                        show_progress=False),
    ]

    docs = []
    for loader in loaders:
        docs.extend(loader.load())

    if not docs:
        sys.exit(f"Error: no .txt/.md/.pdf files found in '{DOCS_DIR}/'. Add some and retry.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)

    print(f"Loaded {len(docs)} document(s) -> {len(chunks)} chunk(s). Embedding...")
    db = FAISS.from_documents(chunks, load_embeddings())
    db.save_local(INDEX_DIR)
    print(f"Index saved to '{INDEX_DIR}/'. Ready to ask.")


def load_index():
    from langchain_community.vectorstores import FAISS

    if not os.path.isdir(INDEX_DIR):
        sys.exit("Error: no index found. Run 'python rag.py ingest' first.")

    return FAISS.load_local(
        INDEX_DIR, load_embeddings(), allow_dangerous_deserialization=True
    )


def build_chain(db):
    """Modern LCEL pipeline: retrieve -> prompt -> LLM. Returns a callable that
    takes a question and returns {answer, source_documents}."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    retriever = db.as_retriever(search_kwargs={"k": TOP_K})
    prompt = ChatPromptTemplate.from_template(
        "Answer the question using only the context below. "
        "If the context does not contain the answer, say you don't know.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )
    generate = prompt | get_llm() | StrOutputParser()

    def run(question):
        docs = retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)
        answer = generate.invoke({"context": context, "question": question})
        return {"result": answer, "source_documents": docs}

    return run


def print_answer(result):
    print("\n" + result["result"].strip())

    sources = result.get("source_documents", [])
    if sources:
        print("\nSources:")
        for i, doc in enumerate(sources, 1):
            src = doc.metadata.get("source", "?")
            snippet = " ".join(doc.page_content.split())[:140]
            print(f"  [{i}] {src}\n      {snippet}...")


def ask(question):
    chain = build_chain(load_index())

    if question:
        print_answer(chain(question))
        return

    print("Interactive mode. Type a question (or 'exit' to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            print_answer(chain(q))


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Retrieval-augmented Q&A over your docs.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Build the index from the docs/ folder.")
    ask_p = sub.add_parser("ask", help="Ask a question (omit text for interactive mode).")
    ask_p.add_argument("question", nargs="?", default=None, help="Question to answer.")

    args = parser.parse_args()
    if args.command == "ingest":
        ingest()
    elif args.command == "ask":
        ask(args.question)


if __name__ == "__main__":
    main()
