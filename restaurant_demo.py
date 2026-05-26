import os
import json
import tempfile
import threading
import time

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import pandas as pd
import chromadb
import requests
import streamlit as st

from langgraph.graph import StateGraph, END

# CONFIG

API_HOST = "127.0.0.1"
API_PORT = 8000
API_URL = f"http://{API_HOST}:{API_PORT}"


############## FASTAPI + VECTOR DB ##############

def start_fastapi():

    app = FastAPI()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Vector DB
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection("knowledge_base")

    #################################################
    # Upload Documents
    #################################################

    @app.post("/upload/")
    async def upload(file: UploadFile = File(...)):

        ext = file.filename.split(".")[-1]

        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
            tmp.write(await file.read())
            fname = tmp.name

        try:

            if ext == "csv":
                df = pd.read_csv(fname)

            elif ext in ["txt", "do"]:
                df = pd.read_csv(fname, delimiter="|")

            else:
                return {"error": "Invalid file type"}

        except Exception as e:
            return {"error": f"File parse error: {e}"}

        # Store documents
        for idx, row in df.iterrows():

            try:

                doc = row.to_json()

                collection.add(
                    documents=[doc],
                    metadatas=[{
                        "title": str(row.get("title", f"doc_{idx}"))
                    }],
                    ids=[f"{idx}_{os.urandom(4).hex()}"]
                )

            except Exception:
                pass

        os.remove(fname)

        return {
            "success": True,
            "rows": len(df)
        }

    #################################################
    # Health Endpoint
    #################################################

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    #################################################
    # Process User Query
    #################################################

    @app.post("/process/")
    async def process(prompt: str = Form(...)):

        #################################################
        # NODE 1 - Intent Detection
        #################################################

        def determine_intent(state):

            text = state["user_input"].strip().lower()

            if any(x in text for x in ["find", "search", "what", "how"]):
                state["intent"] = "search"

            else:
                state["intent"] = "other"

            return state

        #################################################
        # NODE 2 - Semantic Search
        #################################################

        def search_db(state):

            q = state["user_input"]

            try:

                results = collection.query(
                    query_texts=[q],
                    n_results=3,
                    include=["documents", "metadatas"]
                )

                docs = results["documents"][0] if results["documents"] else []

                state["db_results"] = docs

            except Exception as e:

                state["db_results"] = []
                state["error"] = str(e)

            return state

        #################################################
        # NODE 3 - Generate Response
        #################################################

        def run_llm(state):

            if state.get("db_results") and len(state["db_results"]) > 0:

                try:

                    first_doc = json.loads(state["db_results"][0])

                    title = first_doc.get("title", "")
                    content = first_doc.get("content", "")

                    state["answer"] = f"{title}: {content}"

                except Exception:

                    state["answer"] = str(state["db_results"][0])

            else:

                state["answer"] = (
                    "I could not find enough information "
                    "in the knowledge base."
                )

            return state

        #################################################
        # Routing
        #################################################

        def intent_router(state):

            if state["intent"] == "search":
                return "search_db"

            return "llm"

        #################################################
        # LangGraph Workflow
        #################################################

        builder = StateGraph(dict)

        builder.add_node("intent", determine_intent)
        builder.add_node("search_db", search_db)
        builder.add_node("llm", run_llm)

        builder.set_entry_point("intent")

        builder.add_conditional_edges(
            "intent",
            intent_router,
            {
                "search_db": "search_db",
                "llm": "llm"
            }
        )

        builder.add_edge("search_db", "llm")
        builder.add_edge("llm", END)

        graph = builder.compile()

        #################################################
        # Execute Workflow
        #################################################

        state = {
            "user_input": prompt,
            "intent": "",
            "db_results": [],
            "answer": ""
        }

        final = graph.invoke(state)

        return {
            "response": final.get("answer", "")
        }

    #################################################
    # Start FastAPI
    #################################################

    uvicorn.run(app, host=API_HOST, port=API_PORT)


############## STREAMLIT UI ##############

def start_streamlit():

    st.set_page_config(
        page_title="GenAI RAG Assistant",
        layout="centered"
    )

    st.title("🤖 GenAI RAG Assistant")

    st.info(
        "Upload documents and ask questions using "
        "AI-powered Retrieval-Augmented Generation (RAG)."
    )

    #################################################
    # Upload Section
    #################################################

    with st.expander(
        "Upload knowledge base documents (.csv/.txt/.do)"
    ):

        uploaded = st.file_uploader(
            "Choose file",
            type=["csv", "txt", "do"]
        )

        if uploaded is not None:

            files = {
                "file": (
                    uploaded.name,
                    uploaded.read(),
                    uploaded.type
                )
            }

            with st.spinner("Uploading documents..."):

                resp = requests.post(
                    f"{API_URL}/upload/",
                    files=files
                )

            if resp.status_code == 200 and "rows" in resp.json():

                st.success(
                    f"Uploaded Successfully! "
                    f"Rows: {resp.json().get('rows', 0)}"
                )

            else:

                st.error("Upload failed.")

    st.divider()

    #################################################
    # Chat Section
    #################################################

    st.subheader("💬 Ask Questions")

    prompt = st.text_area(
        "Your Question:",
        placeholder=(
            "e.g., How do I reset password? "
            "What is refund policy?"
        ),
        height=100
    )

    if st.button("🚀 Ask GenAI Assistant"):

        if not prompt.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner("Thinking..."):

                    resp = requests.post(
                        f"{API_URL}/process/",
                        data={"prompt": prompt}
                    )

                if resp.status_code == 200:

                    response_text = resp.json().get(
                        "response",
                        "No answer found."
                    )

                    st.success("✅ AI Response")
                    st.write(response_text)

                else:

                    st.error("API error.")

            except Exception as e:

                st.error(f"Unexpected error: {e}")


############## MAIN ##############

def main():

    api_thread = threading.Thread(
        target=start_fastapi,
        daemon=True
    )

    api_thread.start()

    time.sleep(3)

    start_streamlit()


if __name__ == "__main__":
    main()