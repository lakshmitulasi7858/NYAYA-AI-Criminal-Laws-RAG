# ⚖️ NYAYA AI – Indian Criminal Laws RAG System

## 📌 Project Overview

NYAYA AI is an AI-powered legal research assistant designed to help users search and understand Indian criminal laws easily.

Legal documents are lengthy and difficult to understand. Finding the correct legal section can take a lot of time.

To solve this problem, we developed NYAYA AI. Users can ask questions in simple English and receive answers based on legal documents stored in our knowledge base.

## 🎯 Problem Statement

Finding information in lengthy Indian criminal law documents is difficult and time-consuming. People may also get confused when identifying the corresponding sections in the new criminal laws.

Our goal is to make legal information easier to search and understand using Artificial Intelligence.

## 💡 Key Features

- **Legal Assistant:** Ask questions about Indian criminal laws and receive AI-generated answers.
- **Section Mapping:** Find corresponding sections between old and new criminal laws.
- **Document Vault:** Upload PDF documents and add their content to the knowledge base.
- **Hybrid Search:** Search using both meaning and exact keywords.
- **Command Centre:** View project information and knowledge base statistics.
- **System Architecture:** Understand how the application works.

## 📚 Legal Documents Used

Our knowledge base includes:

1. Bharatiya Nyaya Sanhita (BNS), 2023
2. Bharatiya Nagarik Suraksha Sanhita (BNSS), 2023
3. Bharatiya Sakshya Adhiniyam (BSA), 2023
4. BPR&D BNS Handbook

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | User interface |
| LangChain | RAG application integration |
| Docling | PDF text extraction |
| BGE-M3 | Text embeddings |
| BM25 | Keyword-based search |
| Qdrant | Vector database |
| Gemini | Answer generation |
| Cross-Encoder | Search result reranking |

## 🔍 How It Works

1. User enters a legal question.
2. The system searches the legal knowledge base.
3. Hybrid search finds relevant information using meaning and keywords.
4. Relevant results are ranked and selected.
5. Gemini generates an answer using the retrieved information.
6. The answer is displayed to the user.

## 🏗️ Project Structure

```text
NYAYA-AI-Criminal-Laws-RAG/
│
├── criminal_app.py
├── streamlit_app.py
├── app.py
├── query_router.py
├── requirements.txt
├── secrets.env
│
├── Data/
│   ├── Raw/
│   └── processed/
│       └── section_mappings.json
│
└── qdrant_db_cloud/
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/lakshmitulasi7858/NYAYA-AI-Criminal-Laws-RAG.git
```

### 2. Open the project folder

```bash
cd NYAYA-AI-Criminal-Laws-RAG
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install the required libraries

```bash
pip install -r requirements.txt
```

### 6. Configure the API key

Create a `secrets.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Add any other required credentials to this file as configured in your application.

**Important:** Never upload your actual API keys or secrets to GitHub.

### 7. Run the application

```bash
streamlit run criminal_app.py
```

## 🌐 Live Application

[NYAYA AI – Open Application](https://nyaya-ai-criminal-laws.streamlit.app/)

## 🚀 Future Improvements

- Add support for regional languages like Telugu and Hindi.
- Include more Indian legal documents.
- Improve answer accuracy through systematic evaluation.
- Provide more detailed legal references.
- Improve the user experience.

## 🎓 Learning Outcomes

Through this project, I learned about:

- Retrieval-Augmented Generation (RAG).
- Hybrid search techniques.
- Vector databases.
- AI application development.
- PDF processing.
- Building and deploying applications using Streamlit.

## ⚠️ Disclaimer

NYAYA AI is an educational and legal research assistant. It does not replace professional legal advice. Users should verify legal information with official sources or qualified legal professionals.

---

**Developed as an academic project to make Indian criminal law information easier to access and understand.**
