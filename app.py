from __future__ import annotations

import csv
import hashlib
import hmac
import io
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open_clip
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Missing Person CCTV Search", page_icon="🔎", layout="wide")


def verify_password(username: str, password: str) -> bool:
    try:
        record = st.secrets.get("users", {}).get(username)
        if not record:
            return False
        expected = record["password_hash"]
        salt = bytes.fromhex(record["salt"])
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310_000).hex()
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


if "authenticated_user" not in st.session_state:
    st.markdown("""<style>
    .block-container {padding-top: 3rem; max-width: 1100px;}
    div[data-testid="stForm"] {background: rgba(255,255,255,.035); padding: 1.4rem 1.5rem 1rem; border: 1px solid rgba(128,128,128,.28); border-radius: 16px;}
    </style>""", unsafe_allow_html=True)
    _, login_panel, _ = st.columns([1.1, 1.3, 1.1])
    with login_panel:
        st.markdown("### MISSING PERSON CASEWORK")
        st.title("Authorized Officer Sign In")
        st.caption("Sign in to search authorized CCTV footage and review possible matches.")
        st.divider()
        try:
            users = st.secrets.get("users", {})
        except Exception:
            users = {}
        if not users:
            st.warning("Login is not configured on this computer yet.")
            st.code("python setup_login.py", language="bash")
            st.caption("Run this command in the project folder, create your local account, then restart the app.")
            st.stop()
        with st.form("login"):
            username = st.text_input("Officer username", placeholder="Enter your username", autocomplete="username")
            password = st.text_input("Password", type="password", placeholder="Enter your password", autocomplete="current-password")
            submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        if submitted:
            if verify_password(username.strip(), password):
                st.session_state["authenticated_user"] = username.strip()
                st.rerun()
            st.error("Username or password is incorrect.")
        st.caption("Authorized casework only · Possible matches require human verification.")
    st.stop()


@dataclass
class Candidate:
    video: str
    seconds: float
    score: float
    track_id: str
    frame: np.ndarray
    box: tuple[int, int, int, int]


@st.cache_resource(show_spinner="Loading CV models…")
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = YOLO("yolov8n.pt")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
    )
    model.eval()
    return detector, model, preprocess, device


def embed(image: Image.Image, model, preprocess, device: str) -> torch.Tensor:
    tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        vector = model.encode_image(tensor)
        vector = vector / vector.norm(dim=-1, keepdim=True)
    return vector


def scan_video(path: Path, video_name: str, reference: torch.Tensor, detector,
               model, preprocess, device: str, sample_n: int, cutoff: float,
               progress) -> list[Candidate]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("OpenCV could not read this video. Try MP4 (H.264) or AVI.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_num = 0
    found: list[Candidate] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_num % sample_n == 0:
                result = detector.track(frame, classes=[0], conf=0.25, persist=True,
                                        tracker="bytetrack.yaml", verbose=False)[0]
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    crop = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
                    if crop.size == 0:
                        continue
                    person = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    vector = embed(person, model, preprocess, device)
                    score = float((vector @ reference.T).item())
                    if score >= cutoff:
                        tid = str(int(box.id.item())) if box.id is not None else "untracked"
                        found.append(Candidate(video_name, frame_num / fps, score, tid,
                                               frame.copy(), (x1, y1, x2, y2)))
            frame_num += 1
            if frame_total and frame_num % 120 == 0:
                progress(min(frame_num / frame_total, 1.0))
    finally:
        cap.release()
    progress(1.0)
    return found


def extract_clip(video_bytes: bytes, suffix: str, center: float, duration: float) -> bytes | None:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(video_bytes)
        source = Path(f.name)
    output = None
    try:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            cap.release()
            return None
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            output = Path(f.name)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, center - duration / 2) * 1000)
        end = center + duration / 2
        while cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 < end:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
        cap.release()
        writer.release()
        return output.read_bytes()
    finally:
        source.unlink(missing_ok=True)
        if output:
            output.unlink(missing_ok=True)


st.title("Missing Person CCTV Search")
st.caption("Authorized casework prototype · computer vision returns leads for human review")
with st.sidebar:
    st.header("Casework guide")
    st.info("Process only footage you are authorized to review. This app does not contact police or provide a secure case database.")
    st.caption("Visual similarity is not identity confirmation. Review each candidate against the original footage.")
    st.divider()
    st.write(f"Signed in as **{st.session_state['authenticated_user']}**")
    if st.button("Log out"):
        st.session_state.clear()
        st.rerun()

with st.form("case_search"):
    st.subheader("Case details")
    a, b, c = st.columns(3)
    with a:
        case_id = st.text_input("Police case / report reference *")
    with b:
        reviewer = st.text_input("Reviewing officer / authorized user *", value=st.session_state["authenticated_user"])
    with c:
        agency = st.text_input("Police unit / organization (optional)")
    d, e, f = st.columns(3)
    with d:
        last_seen = st.text_input("Last-seen location (optional)")
    with e:
        clothing = st.text_input("Clothing / description (optional)")
    with f:
        camera = st.text_input("Camera ID / location (optional)")
    g, h = st.columns(2)
    with g:
        photo = st.file_uploader("Missing-person reference photo *", type=["jpg", "jpeg", "png"])
    with h:
        videos = st.file_uploader("Authorized CCTV videos *", type=["mp4", "avi", "mov", "mkv"], accept_multiple_files=True)
    with st.expander("Advanced search settings"):
        x, y, z = st.columns(3)
        with x:
            sample_n = st.slider("Analyze every Nth frame", 1, 30, 8)
        with y:
            cutoff = st.slider("Similarity cutoff", 0.10, 0.50, 0.24, 0.01)
        with z:
            clip_length = st.slider("Review clip length (seconds)", 4, 20, 8)
    authorized = st.checkbox("I confirm I am authorized to process these videos for this case. *")
    search = st.form_submit_button("Search CCTV videos", type="primary")

if search:
    if not (case_id.strip() and reviewer.strip() and photo and videos and authorized):
        st.error("Complete the required case fields, upload a photo and video, and confirm authorization.")
    else:
        try:
            with st.spinner("Loading person detector and visual encoder; first run downloads model weights…"):
                detector, model, preprocess, device = load_models()
                reference = embed(Image.open(photo), model, preprocess, device)
            matches: list[Candidate] = []
            source_videos: dict[str, bytes] = {}
            for uploaded in videos:
                source_videos[uploaded.name] = uploaded.getvalue()
                suffix = Path(uploaded.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                    f.write(source_videos[uploaded.name])
                    video_path = Path(f.name)
                try:
                    st.write(f"Scanning **{uploaded.name}**")
                    progress = st.progress(0.0)
                    matches.extend(scan_video(video_path, uploaded.name, reference, detector,
                                              model, preprocess, device, sample_n, cutoff,
                                              progress.progress))
                finally:
                    video_path.unlink(missing_ok=True)
            matches.sort(key=lambda item: item.score, reverse=True)
            unique: list[Candidate] = []
            for item in matches:
                if any(old.video == item.video and abs(old.seconds - item.seconds) < 3 for old in unique):
                    continue
                unique.append(item)
            unique.sort(key=lambda item: (item.video, item.seconds))
            st.session_state["case_results"] = unique
            st.session_state["source_videos"] = source_videos
            st.session_state["case_metadata"] = {
                "case_id": case_id, "reviewer": reviewer, "agency": agency,
                "last_seen": last_seen, "clothing": clothing, "camera": camera,
                "clip_length": float(clip_length), "review_key": uuid.uuid4().hex,
            }
        except Exception as exc:
            st.error(f"Search could not be completed: {exc}")

if "case_results" in st.session_state:
    results = st.session_state["case_results"]
    sources = st.session_state["source_videos"]
    meta = st.session_state["case_metadata"]
    key_prefix = meta["review_key"]
    st.subheader(f"Possible matches for case {meta['case_id']} ({len(results)})")
    if not results:
        st.info("No candidates passed the selected cutoff. This does not prove the person is absent from the footage.")
    rows = []
    for i, item in enumerate(results, start=1):
        left, right = st.columns([1, 2])
        with left:
            frame = item.frame.copy()
            cv2.rectangle(frame, item.box[:2], item.box[2:], (0, 220, 80), 2)
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=f"Candidate {i}")
        with right:
            st.markdown(f"**Video:** {item.video}  ·  **Timestamp:** {item.seconds:.2f}s  ·  **Track:** {item.track_id}  ·  **Similarity:** {item.score:.3f}")
            decision = st.selectbox("Human review", ["Pending review", "Potential match — refer for verification", "No match observed", "Inconclusive"], key=f"decision_{key_prefix}_{i}")
            notes = st.text_area("Review notes (optional)", key=f"notes_{key_prefix}_{i}", height=68)
            suffix = Path(item.video).suffix or ".mp4"
            clip = extract_clip(sources[item.video], suffix, item.seconds, meta["clip_length"])
            if clip:
                st.video(clip)
                st.download_button("Download review clip", clip, f"candidate_{i}.mp4", "video/mp4", key=f"clip_{key_prefix}_{i}", on_click="ignore")
            st.caption("Verify the timestamp in the source recording. Similarity is not an identity probability.")
        rows.append([meta["case_id"], meta["reviewer"], meta["agency"], meta["last_seen"],
                     meta["clothing"], meta["camera"], item.video, f"{item.seconds:.2f}",
                     item.track_id, f"{item.score:.4f}", decision, notes])
    if results:
        report = io.StringIO()
        writer = csv.writer(report)
        writer.writerow(["case_reference", "reviewer", "agency", "last_seen_location", "clothing_description",
                         "camera", "video_file", "timestamp_seconds", "tracker_id", "visual_similarity",
                         "human_review", "review_notes"])
        writer.writerows(rows)
        st.download_button("Download review report (CSV)", report.getvalue(),
                           "cctv_review_report.csv", "text/csv", on_click="ignore")
