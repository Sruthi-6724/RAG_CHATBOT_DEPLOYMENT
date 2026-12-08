NovaTech Internal Assistant: RAG Chatbot

An AI chatbot that answers employee questions about company policies, products and procedures. It retrieves the relevant passages from internal documents and gives them to an LLM, so answers are based on the documents instead of the model's guesses.

Live Demo | Demo Video

https://www.youtube.com/watch?v=cQw1oTGnI5c&feature=youtu.be
<img width="1462" height="836" alt="Screenshot 2026-12-08 115714" src="https://github.com/user-attachments/assets/ef06c405-b68e-452c-9a63-fa37e7651eb5" />



What it does
Answers questions using only the content of the internal documents.
Shows the source documents behind each answer.
Keeps conversation history within a session.
Includes two retrieval versions (TF-IDF and ChromaDB) so they can be compared.
How it works
The user asks a question in the Streamlit app.
The documents in data/ are split into paragraphs.
The most relevant paragraphs are retrieved (TF-IDF vectors with cosine similarity).
The retrieved text and the question are sent to a Groq-hosted LLM (gpt-oss-120b) in an engineered prompt.
The app shows the answer along with its source documents.
Two retrieval approaches
	TF-IDF (streamlit_app_tfidf.py)	ChromaDB (streamlit_app.py)
Method	TF-IDF vectors + cosine similarity	Semantic similarity search
Setup	Lightweight, only scikit-learn	Needs ChromaDB
Used in live demo	Yes	No

I built both and compared them before choosing TF-IDF for the deployed version. ADD_ONE_OR_TWO_LINES_ON_WHY (for example: faster startup, fewer dependencies, and good results on this small, keyword-rich document set).

Tech stack

Python, Streamlit, Groq API (OpenAI-compatible SDK), scikit-learn, ChromaDB, python-dotenv

Project structure
text
RAG_CHATBOT_DEPLOYMENT/
├── data/
│   ├── company_policy.txt
│   ├── products.txt
│   └── procedures.txt
├── main.py
├── streamlit_app.py            # ChromaDB version
├── streamlit_app_tfidf.py      # TF-IDF version (deployed)
├── requirements.txt
├── Dockerfile
└── .gitignore
Run locally
bash
git clone https://github.com/Sruthi-6724/RAG_CHATBOT_DEPLOYMENT.git
cd RAG_CHATBOT_DEPLOYMENT
python -m venv venv
venv\Scripts\activate          # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

Create a .env file in the project folder:

env
GROQ_API_KEY=your_groq_api_key

Run the app:

bash
streamlit run streamlit_app_tfidf.py
Deployment

Deployed on Streamlit Community Cloud. The Groq key is stored in the app's Secrets settings (GROQ_API_KEY), not in the code. A Dockerfile is included for container-based hosting.

Limitations and future work
Works on plain text files only. PDF and DOCX support is planned.
Retrieval is paragraph-based; smarter chunking could improve answers on long documents.
Adding a systematic evaluation set for retrieval and answer quality.
User authentication for real internal use.
Author

Venkata Naga Sruthi Lakshmi Kola B.Tech, Computer Science & Artificial Intelligence LinkedIn | GitHub | sruthikola67@gmail.com
