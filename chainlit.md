# Luxion AI

Luxion routes requests to local coding, research, data, desktop, document, and
email/calendar agents. Generated Python scripts run only after approval and inside
a Docker container with no network access. Email actions create drafts only; they
never send email.

## Quick start

Requirements: Python 3.12.10, Ollama, Docker Desktop, and n8n for email/calendar.

1. Start Ollama in one terminal and leave it running:

   ```powershell
   ollama serve
   ```

2. In another terminal, pull the models used by Luxion:

   ```powershell
   ollama pull llama3.1:8b
   ollama pull qwen2.5-coder:7b
   ollama pull nomic-embed-text
   ```

3. Create and activate a virtual environment, then install dependencies:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

4. Build the restricted script-runner image:

   ```powershell
   docker build -t luxion-sandbox:latest .\sandbox
   ```

5. Copy `.env.example` to `.env`. Set `N8N_WEBHOOK_AUTH_HEADER` and
   `N8N_WEBHOOK_AUTH_TOKEN` to the exact Header Auth name and value configured in
   n8n. `OLLAMA_NUM_GPU=0` keeps inference on CPU; set it to `auto` to let Ollama
   select its default GPU backend after GPU troubleshooting. The default webhook
   URL is `http://localhost:5678/webhook/luxion`.

6. Start n8n, import `My workflow.json`, select your Gmail and Google Calendar
   credentials, and activate the workflow. The exported file describes the
   intended active state; activating the workflow still requires valid credentials
   in your n8n instance.

7. Start the chat app:

   ```powershell
   chainlit run app.py -w
   ```

Put documents in `workspace/docs` and CSV/XLSX data in `workspace/data`.
Document indexing runs when a chat session starts and when you explicitly ask to
index documents. Data-analysis results are written under `workspace/data/outputs`;
other generated Python output files go to `workspace/projects/output`.

## n8n API bridge (optional)

The bridge accepts only `research` and `review_paper` routes because coding,
data-analysis, email/calendar, and desktop actions require interactive approval.
Set a random token in `.env` as `LUXION_BRIDGE_TOKEN` (generate one with
`python -c "import secrets; print(secrets.token_urlsafe(32))"`), then start the
bridge from the project root:

```powershell
uvicorn api_bridge:api --host 0.0.0.0 --port 8001
```

In an n8n HTTP Request node, use `POST` to
`http://host.docker.internal:8001/luxion/run`, set the `x-luxion-token` header
to the same token, and send JSON such as `{"prompt":"Search ArXiv for recent papers on FlashAttention and summarize three."}`.
The response contains `route` and `response`. Keep port 8001 restricted by
Windows Firewall; the token is required even on a private network.

## Troubleshooting

- **Ollama is unavailable:** confirm `ollama serve` is running and reachable at
  `http://localhost:11434`.
- **Model not found:** run the three `ollama pull` commands above and verify the
  exact model tags.
- **Docker sandbox image missing:** run the `docker build` command above and
  check `docker image ls`.
- **Docker is unavailable:** approved generated Python scripts cannot run; install
  and start Docker Desktop. Luxion does not fall back to unsandboxed execution.
- **n8n action fails:** check that n8n is running, the workflow is active, both
  Google credentials are selected, and the Header Auth secret matches `.env`.
- **Webhook returns 404:** use the production `/webhook/luxion` URL, not
  `/webhook-test/luxion`, and confirm the workflow is active.
- **Document indexing fails:** confirm Ollama is running and
  `nomic-embed-text` is installed. Indexing errors are reported rather than
  silently ignored.
