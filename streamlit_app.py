import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/rag"

st.set_page_config(page_title="IPC Legal Assistant", layout="wide")

st.title("📚 IPC Legal RAG Assistant")

query = st.text_input("Enter your legal question:")

top_k = st.slider("Top-K Sections", 1, 5, 2)

if st.button("Submit"):

    if query.strip() == "":
        st.warning("Please enter a query.")
    else:

        with st.spinner("Retrieving relevant IPC sections..."):

            response = requests.post(
                API_URL,
                json={"query": query, "top_k": top_k}
            )

            if response.status_code == 200:
                result = response.json()

                st.subheader("Answer")
                st.write(result["answer"])

                st.subheader("Cited Sections")
                for sec in result.get("citations", []):
                    st.markdown(f"- Section {sec}")


            else:
                st.error("API Error")
