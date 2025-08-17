# 📄 RAG Q&A with Astra DB and Groq

This is a **Streamlit-based web application** that enables **Question Answering (Q&A) over PDF documents** using a **Retrieval-Augmented Generation (RAG)** pipeline.  

The app integrates:
- **Groq LLMs** (`meta-llama/llama-4-maverick-17b-128e-instruct`)
- **Hugging Face embeddings** (`all-MiniLM-L6-v2`)
- **Astra DB (Cassandra) vector database** for storing and retrieving document embeddings

---

## 🚀 Features
- Upload multiple **PDF files** and process them for Q&A.
- Uses **Recursive Character Text Splitter** to chunk documents.
- Embeds chunks using Hugging Face embeddings.
- Stores embeddings in **Astra DB**.
- Query documents using **Groq-hosted LLM**.
- Clean, interactive **Streamlit UI**.

---

## 🛠️ Tech Stack
- **Python**
- **Streamlit** – frontend UI
- **LangChain** – document processing & RAG
- **Groq API** – LLM inference
- **Hugging Face** – embeddings
- **Astra DB (Cassandra)** – vector store

---

## 📂 Project Structure
├── app.py # Main Streamlit app
├── requirements.txt # Project dependencies (create this if missing)
├── .env # Environment variables (HF_TOKEN, Astra DB credentials, etc.)
└── README.md # Project documentation

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/your-username/rag-astra-groq.git
cd rag-astra-groq

2. Create & activate virtual environment
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows

3. Install dependencies
pip install -r requirements.txt

4. Configure environment variables

Create a .env file in the project root:
HF_TOKEN=your_huggingface_token
ASTRA_DB_APPLICATION_TOKEN=your_astra_token
ASTRA_DB_ID=your_astra_db_id

5. Run the app
streamlit run app.py
