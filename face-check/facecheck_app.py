"""
Streamlit tester for FaceCheck.ID reverse face search API.

Request flow matches the official Python example (see main.py in this repo):
upload multipart with `images` + `id_search: None`, then poll POST /api/search.

Docs: https://facecheck.id/en/Face-Search/API
Run: streamlit run facecheck_app.py

Token: FACECHECK_API_TOKEN in .env (load_dotenv) or environment.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from typing import Any, Callable

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

DEFAULT_BASE = "https://facecheck.id"


def _decode_thumbnail(b64_field: str) -> bytes | None:
    """API returns base64; may include a data-URL prefix (e.g. webp)."""
    if not b64_field:
        return None
    raw = b64_field.strip()
    if "," in raw and "base64" in raw.split(",", 1)[0].lower():
        raw = raw.split(",", 1)[1]
    try:
        return base64.b64decode(raw, validate=False)
    except Exception:
        return None


def search_by_face(
    site: str,
    apitoken: str,
    filename: str,
    image_bytes: bytes,
    content_type: str | None,
    *,
    testing_mode: bool,
    poll_interval_sec: float,
    max_wait_sec: int,
    status_callback: Callable[[str], None],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None, str | None]:
    """
    Port of main.py `search_by_face`: same headers, multipart `files`, json_data,
    and loop conditions. Uses in-memory bytes instead of a disk path.

    Returns (last_json, items_or_none, error_message_or_none).
    """
    site = site.rstrip("/")

    if testing_mode:
        status_callback(
            "****** TESTING MODE search, results are inacurate, and queue wait is long, "
            "but credits are NOT deducted ******"
        )

    headers = {"accept": "application/json", "Authorization": apitoken}
    mime = content_type or "application/octet-stream"
    # main.py: files = {'images': open(image_file, 'rb'), 'id_search': None}
    files: dict[str, Any] = {
        "images": (filename, io.BytesIO(image_bytes), mime),
        "id_search": None,
    }

    try:
        response = requests.post(
            site + "/api/upload_pic", headers=headers, files=files, timeout=120
        ).json()
    except requests.RequestException as e:
        return None, None, f"Upload request failed: {e}"

    if response["error"]:
        return None, None, f"{response['error']} ({response['code']})"

    id_search = response["id_search"]
    status_callback(response["message"] + " id_search=" + id_search)
    json_data = {
        "id_search": id_search,
        "with_progress": True,
        "status_only": False,
        "demo": testing_mode,
    }

    deadline = time.monotonic() + max_wait_sec
    last: dict[str, Any] | None = None

    while time.monotonic() < deadline:
        try:
            response = requests.post(
                site + "/api/search", headers=headers, json=json_data, timeout=120
            ).json()
        except requests.RequestException as e:
            return last, None, f"Search request failed: {e}"

        last = response

        if response["error"]:
            return last, None, f"{response['error']} ({response['code']})"

        if response["output"]:
            return last, response["output"]["items"], None

        status_callback(f'{response["message"]} progress: {response["progress"]}%')
        time.sleep(poll_interval_sec)

    return last, None, f"Timed out after {max_wait_sec}s (search still running on server)."


def main() -> None:
    st.set_page_config(
        page_title="FaceCheck API Tester",
        page_icon="🔎",
        layout="wide",
    )

    st.title("FaceCheck.ID API tester")
    st.caption(
        "Upload a face image, call the documented REST flow (upload → poll search), "
        "and inspect structured results. Official docs: https://facecheck.id/en/Face-Search/API"
    )

    with st.sidebar:
        st.subheader("Options")

        base_url = st.text_input("API base URL", value=DEFAULT_BASE)

        testing_mode = st.toggle("Testing mode (demo)", value=True)

        poll_interval_sec = st.slider("Poll interval (seconds)", 0.5, 5.0, 1.0, 0.5)

        max_wait_sec = st.number_input("Max wait (seconds)", 30, 900, 300, 30)
        api_token = os.environ.get("FACECHECK_API_TOKEN", "")

    uploaded = st.file_uploader(
        "Image to search",
        type=["jpg", "jpeg", "png", "webp", "gif"],
        help="Use a clear frontal face for meaningful matches.",
    )

    col_run, _ = st.columns([1, 4])
    run = col_run.button("Run FaceCheck search", type="primary", disabled=not uploaded or not api_token.strip())

    if not api_token:
        st.error("API key not found. Please set FACECHECK_API_TOKEN in .env file.")
        st.stop()
    if run and uploaded:
        raw = uploaded.getvalue()
        fname = uploaded.name or "upload.jpg"
        ctype = uploaded.type

        log_lines: list[str] = []

        def append_log(line: str) -> None:
            log_lines.append(line)

        with st.status("Calling FaceCheck API…", expanded=True) as status:
            placeholder = st.empty()
            last_json, items, err = search_by_face(
                base_url.strip(),
                api_token,
                fname,
                raw,
                ctype,
                testing_mode=testing_mode,
                poll_interval_sec=float(poll_interval_sec),
                max_wait_sec=int(max_wait_sec),
                status_callback=lambda m: append_log(m),
            )
            for line in log_lines:
                placeholder.write(line)
            if err:
                status.update(label="Finished with error", state="error")
                st.error(err)
            elif items is not None:
                status.update(label="Search complete", state="complete")
            else:
                status.update(label="Incomplete", state="error")

        if last_json is not None:
            with st.expander("Last API JSON (raw)", expanded=False):
                st.code(json.dumps(last_json, indent=2, default=str), language="json")

        if err:
            return

        if items is None:
            st.warning("No result items returned.")
            return

        st.subheader(f"Matches ({len(items)})")
        for i, im in enumerate(items):
            if not isinstance(im, dict):
                st.write(im)
                continue
            score = im.get("score", "—")
            url = im.get("url") or ""
            b64 = im.get("base64") or ""
            guid = im.get("guid", "")
            idx = im.get("index", i)

            with st.container(border=True):
                c1, c2 = st.columns([1, 3])
                with c1:
                    data = _decode_thumbnail(str(b64)) if b64 else None
                    if data:
                        st.image(data, caption="Thumbnail")
                    else:
                        st.caption("No thumbnail")
                with c2:
                    st.metric("Match score", f"{score}" + (" / 100" if isinstance(score, int) else ""))
                    if url:
                        st.markdown(f"[Open source page]({url})")
                    if guid:
                        st.caption(f"guid: `{guid}` · index: {idx}")


if __name__ == "__main__":
    main()
