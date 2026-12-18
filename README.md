# Missing Person CCTV Search

A local, human-reviewed computer vision prototype for searching authorized CCTV recordings using a missing-person reference photo. Built with Python, Streamlit, OpenCV, Ultralytics YOLO (person detection), and OpenCLIP (visual similarity ranking).

## What it does

- Collects a case reference, reviewer name, reference photo, and one or more CCTV video files.
- Detects and tracks people in sampled video frames, then ranks person crops by visual similarity to the reference photo.
- Groups nearby detections into candidate events and displays the source video timestamp, preview, and an 8-second review clip for each candidate.
- Exports a CSV containing the case reference, reviewer, source video, elapsed timestamp, tracker ID, and similarity score for review documentation.
- Lets the reviewer mark each candidate as pending, potential match for verification, no match observed, or inconclusive, with optional notes included in the CSV.
- Runs locally. Uploaded files and generated clips are held temporarily in the app process and temporary files are removed after processing.

The case reference and reviewer name are currently displayed with search results; this prototype does not create a secure case database, contact law enforcement, or establish that a match is the missing person.

## Run from Visual Studio Code

1. Install Python 3.10 or newer and open this folder in VS Code.
2. Create and activate a virtual environment in the VS Code terminal:

   ```bash
   python -m venv .venv
   # macOS / Linux
   source .venv/bin/activate
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

   Or choose **Run Missing Person CCTV Search** in VS Code's Run and Debug panel.

The first run downloads YOLO and OpenCLIP model weights. A CUDA-enabled PyTorch installation and NVIDIA GPU can improve throughput; CPU inference works but can be slow. Searching long or high-resolution recordings may take substantial time.

## Local login

Before the first run, create a local login from the VS Code terminal:

```bash
python setup_login.py
```

Choose a username and a password of at least 12 characters. The script stores a salted PBKDF2 password hash in `.streamlit/secrets.toml`; the password itself is not saved, and that secrets file is excluded by `.gitignore`. Restart Streamlit and sign in on the app's login screen. Use **Log out** in the sidebar to end the current session and clear its case data from session memory.

This is a single-user local prototype. It has no account recovery, rate limiting, administrator controls, multi-user session management, or audit logging. Do not expose it to a network or use it as production police case-management software.

## Search steps

1. Enter the police case/report reference and authorized reviewer.
2. Upload a recent, clear reference photo and authorized CCTV recordings.
3. Optionally label the camera/location and video time zone. Timestamps in results are elapsed seconds from the start of each uploaded file.
4. Adjust frame sampling and similarity cutoff. Lower cutoffs show more candidates, including false matches.
5. Review the source timestamp and short clip for every candidate. Treat all results as investigative leads and verify using approved procedures.

## Important limitations

- CLIP similarity measures visual resemblance; it is not a calibrated identity probability or biometric verification system. Clothing, camera angle, image quality, lighting, occlusion, and age changes can affect results.
- A result or no-result is not proof that a person is or is not in the footage. Human review is required.
- This starter has no user authentication, audit log, encryption-at-rest, case retention policy, or secure evidence chain. Do not use it with real sensitive footage until those controls and applicable police/legal approvals are in place.
- It samples frames, so a brief appearance can be missed. The source video is never modified.

## Project files

- `app.py` — Streamlit interface and video search workflow
- `requirements.txt` — Python dependencies
- `.vscode/launch.json` — VS Code Run and Debug configuration
