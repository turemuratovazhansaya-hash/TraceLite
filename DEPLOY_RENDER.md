# TRACE Lite: deployment on Render

1. Push the project to GitHub. Do not commit `.env`; `.gitignore` excludes it. Keep `render.yaml`, `requirements.txt`, `ui_part.py`, `engine_part.py`, and `auth_store.py` in the repository.
2. In Render, create a **Blueprint** and connect the GitHub repository. Render reads `render.yaml`, then creates the Streamlit web service and PostgreSQL database.
3. During Blueprint setup, provide `GEMINI_API_KEY` when prompted. You can also add or change it later in the web service's Environment settings. Never add it to GitHub.
4. Deploy. Render wires `DATABASE_URL` to the PostgreSQL database. User accounts and reports are stored there, not on the web service's temporary disk.
5. Open the public `onrender.com` URL, create an account, and upload a CSV. Each uploaded analysis is saved to that account's report archive.

The repository currently contains two Blueprint files for the two likely GitHub layouts:
- If the GitHub repository contains this folder and its inner `trace_lite_final` folder, use the outer `render.yaml` (it sets `rootDir: trace_lite_final`).
- If the GitHub repository root is the contents of this folder, Render can use the inner `render.yaml` (no `rootDir`).

The included Blueprint selects Render's free web and Postgres plans. Free web services can sleep after inactivity, so the first page load may take longer. Render's free Postgres database expires after 30 days; upgrade it before then or export the data if the account/report history must remain available longer.

Local development keeps using SQLite in `trace_lite.db`; it is ignored by Git. The first cloud deployment starts with an empty PostgreSQL database; local accounts and saved reports are not copied automatically.

The public landing page offers a no-account demo. Demo uploads and generated graph previews stay in the current app session and do not create saved report records. Account mode writes reports to PostgreSQL on Render.
