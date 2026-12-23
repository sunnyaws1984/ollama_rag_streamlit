# Ask the Machine Learning Paper 🤖

Type a question and get an answer from the paper
[A Brief Introduction to Machine Learning for Engineers](https://arxiv.org/pdf/1709.02840).

This is called **RAG** (Retrieval-Augmented Generation): first look it up, then answer.
It is like an open-book exam.

## How it works

1. **Read:** load the PDF.
2. **Cut:** split it into small pieces.
3. **Save:** turn each piece into numbers and store it in Qdrant.
4. **Search:** find the 3 pieces closest in meaning to your question.
5. **Answer:** the AI reads those pieces and replies.

Steps 1 to 3 happen only the first time.

## Tools used

| Tool | What it does |
|---|---|
| Streamlit | Makes the web page |
| LangChain | Connects the steps |
| Hugging Face (`all-MiniLM-L6-v2`) | Turns text into numbers |
| Qdrant | Database that searches by meaning |
| Ollama (`llama3.2:1b`) | AI model that writes the answer |

## You need

- Python
- Docker with Docker Compose
- [Ollama](https://ollama.com)
- Internet for the first run (to download the models and the paper)

## Files

| File | Purpose |
|---|---|
| `app.py` | The application |
| `docker-compose.yml` | Starts Qdrant |
| `requirements.txt` | Python packages |

## Run it

```bash
docker compose up -d              # start Qdrant
pip install -r requirements.txt   # install packages
ollama pull llama3.2:1b                # download the AI model
streamlit run app.py              # start the app
```

- App: http://localhost:8501
- Qdrant dashboard: http://localhost:6333/dashboard

## If the paper changes

1. If the link is new, update `PDF_URL` in `app.py`.
2. Delete the `ml_paper` collection in the Qdrant dashboard.
3. Stop the app (`Ctrl+C`) and start it again.

## Stop

```bash
docker compose down       # stop Qdrant, keep the saved data
docker compose down -v    # stop Qdrant and erase the saved data
```

## Common problems

| Problem | What to do |
|---|---|
| Connection refused on port 6333 | Run `docker compose up -d` |
| Error when answering | Check that Ollama is running and `llama3.2:1b` is downloaded |
| Answers look incomplete or old | Delete the `ml_paper` collection and restart the app |

## Try it yourself

- Change `k=3` to `k=1`. Is the answer different?
- Change `chunk_size=800` to `300`, delete the collection and restart. What changes?
- Ask something the paper does not cover. What does the AI say?