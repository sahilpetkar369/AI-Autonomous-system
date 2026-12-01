# Luxion AI

Luxion is a local AI assistant that routes requests to specialist agents for data
analysis, coding, research, desktop automation, documents, and email/calendar
workflows.

## App link

[Open the local Luxion app](http://localhost:8000/)

This link works only on the computer running Luxion. The project is on
[GitHub](https://github.com/sahilpetkar369/AI-Autonomous-system), but it is not
hosted publicly. Replace the local link with a hosting URL if the app is deployed
to a public host.

## Run locally

Requirements: Python 3.12, Ollama, and Docker Desktop. n8n is required for
email/calendar actions.

1. Start Ollama and install the models:

   ```powershell
   ollama pull llama3.1:8b
   ollama pull qwen2.5-coder:7b
   ollama pull nomic-embed-text
   ```

2. Set up Python and the restricted script sandbox:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   docker build -t luxion-sandbox:latest .\sandbox
   ```

3. Configure local settings:

   ```powershell
   Copy-Item .env.example .env
   ```

   Set `N8N_WEBHOOK_AUTH_HEADER` and `N8N_WEBHOOK_AUTH_TOKEN` in `.env` to match
   the Header Auth credential in n8n. Keep `.env` private; it is ignored by Git.
   `OLLAMA_NUM_GPU=0` uses CPU inference; set it to `auto` to let Ollama select
   its default GPU backend.

4. Start the app:

   ```powershell
   chainlit run app.py -w
   ```

   Then open [http://localhost:8000/](http://localhost:8000/).

Generated code requires explicit approval and runs in a Docker sandbox with no
network access. Email actions create drafts only; Luxion does not send email.

See [chainlit.md](./chainlit.md) for detailed setup and troubleshooting.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
