# Space Weather & Asteroid AI Assistant 🛰️

A beginner-friendly Python project that combines live **NASA Open APIs**, a **LangGraph + Gemini** tool-calling agent, and an interactive **Streamlit + Plotly** dashboard.

## Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Near-Earth Asteroids
![Asteroids](screenshots/asteroids.png)

### AI Agent Chat
![Agent chat](screenshots/agent-chat.png)

Ask questions like:
> *"Is anything dangerous for satellites this week?"*

and the agent fetches real solar flare and asteroid data from NASA before explaining the results clearly.

---

## Project Structure

| File | Purpose |
| --- | --- |
| `nasa_client.py` | Calls NASA **DONKI (`ccmc.gsfc.nasa.gov`, no key)** solar flares and **NeoWs (`api.nasa.gov`, API key)** asteroids APIs and cleans the data. |
| `tools.py` | Wraps NASA functions as LangChain `@tool` functions with summaries and satellite risk notes. |
| `agent.py` | Builds a LangGraph `StateGraph` agent powered by Google Gemini with conversation memory. |
| `app.py` | Streamlit dashboard with KPI cards, Plotly charts, data tables, and a chat interface. |
| `requirements.txt` | Python dependencies. |
| `.env.example` | Template for your API keys (copy this to `.env`). |
| `.gitignore` | Prevents secrets (`.env`), `.venv/`, and cache files from being committed to Git. |
| `README.md` | This setup guide. |

---

## 1. Prerequisites

- **Python 3.10+** installed (this project was set up with Python 3.13).
- A free **NASA API key** from [api.nasa.gov](https://api.nasa.gov/) for **NeoWs** asteroid data *(optional to start—`DEMO_KEY` works, though it has stricter hourly limits. DONKI solar flares use `https://ccmc.gsfc.nasa.gov/DONKI/WS/get/FLR` and need no API key)*.
- A free **Gemini API key** from [Google AI Studio](https://aistudio.google.com/).

---

## 2. Setup (Windows PowerShell)

If `.venv` is already created, activate it directly. Otherwise, create and install:

```powershell
# Create a virtual environment
python -m venv .venv

# Activate it
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

> **Tip:** If PowerShell blocks activation with an execution policy error, run:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

---

## 3. Configure Your `.env` File

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Open `.env` in your editor and fill in your keys:

```env
NASA_API_KEY=your_nasa_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

- **Never commit `.env` to Git** — it is already listed in `.gitignore`.
- You can change `GEMINI_MODEL` to any Flash model available to your key in Google AI Studio.

---

## 4. Run the Dashboard

With your virtual environment active:

```powershell
streamlit run app.py
```

Your browser will open automatically (usually at `http://localhost:8501`).

### Optional: Test the Agent in the Terminal

```powershell
python agent.py
```

---

## Example Questions to Ask

- *"Is anything dangerous for satellites this week?"*
- *"Show me the strongest solar flares in the past 7 days."*
- *"Are there any potentially hazardous asteroids approaching soon?"*
- *"What is the closest asteroid to Earth this week, and how far away is it compared to the Moon?"*
- *"Explain the difference between C, M, and X-class solar flares."*

---

## Troubleshooting

- **HTTP 429 from NASA (NeoWs):** You hit the `DEMO_KEY` rate limit for asteroid calls on `api.nasa.gov`. Add a free personal key from [api.nasa.gov](https://api.nasa.gov/) to `.env` and click **Refresh NASA Data**.
- **No solar flares showing:** Solar activity varies day to day. Try selecting a wider date range in the sidebar. (DONKI data is fetched from `https://ccmc.gsfc.nasa.gov/DONKI/WS/get/FLR` and does not require an API key.)
- **Gemini model not found:** Open Google AI Studio, check the current Flash model name available for your account, and update `GEMINI_MODEL` in `.env`.
