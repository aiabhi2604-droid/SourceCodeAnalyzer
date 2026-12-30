# SourceCodeAnalyzer

STEPS:
Clone the repository

Project repo: https://github.com/

STEP 01- Create a conda environment after opening the repository
conda create -n source-code-analyzer python=3.12 -y
conda activate source-code-analyzer

STEP 02- install the requirements
pip install -r requirements.txt

## Run the web app

Set `OPENAI_API_KEY` in your environment or in the ignored `.env` file, then start
the Flask application:

```bash
python app.py
```

Open <http://127.0.0.1:5000>, enter a public GitHub repository URL, and ask
questions after indexing completes. The app indexes Python (`.py`) files and
uses OpenAI for embeddings and answers, which may incur API charges.

Repository indexes and chat history are held in the running app process. Restart
the app to clear them. The former notebook implementation has moved to
`app.py` and `src/helper.py`; `research/trials.ipynb` is retained as a pointer
to the web app.