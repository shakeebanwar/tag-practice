
import os
import io
import json
import streamlit as st
from google.cloud import vision
from urllib.parse import urlparse
from collections import Counter

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Korrald Vision Scout",
    page_icon="🔍",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
}

h1 {
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 700;
    font-size: 2.5rem !important;
}

.result-card {
    background: rgba(255,255,255,0.06);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 10px;
    transition: all 0.2s ease;
}

.result-card:hover {
    background: rgba(255,255,255,0.10);
    border-color: rgba(167,139,250,0.5);
    transform: translateY(-1px);
}

.result-card a {
    color: #a78bfa;
    text-decoration: none;
    font-weight: 600;
    word-break: break-all;
}

.result-card .title {
    color: #e2e8f0;
    font-size: 0.85rem;
    margin-top: 4px;
}

.result-card img {
    border-radius: 8px;
    max-width: 100%;
    max-height: 140px;
    object-fit: cover;
    margin-top: 8px;
}

.pill {
    display: inline-block;
    background: rgba(167,139,250,0.2);
    color: #a78bfa;
    border-radius: 999px;
    padding: 2px 12px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-bottom: 6px;
}

.stat-box {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 14px 18px;
    text-align: center;
}

.stat-box .num {
    font-size: 2rem;
    font-weight: 700;
    color: #a78bfa;
}

.stat-box .label {
    font-size: 0.78rem;
    color: #94a3b8;
    margin-top: 2px;
}

.stTabs [data-baseweb="tab"] {
    color: #94a3b8 !important;
    font-weight: 500;
}

.stTabs [aria-selected="true"] {
    color: #a78bfa !important;
    border-bottom: 2px solid #a78bfa !important;
}

.nested-img {
    background: rgba(255,255,255,0.04);
    border-radius: 8px;
    padding: 8px 12px;
    margin: 4px 0;
    font-size: 0.78rem;
    color: #7dd3fc;
    word-break: break-all;
}

.domain-box {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(167,139,250,0.3);
    border-left: 4px solid #a78bfa;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 12px;
    transition: all 0.2s ease;
}
.domain-box:hover {
    background: rgba(255,255,255,0.08);
}
.domain-box .domain-name {
    font-size: 0.85rem;
    color: #94a3b8;
    word-break: break-all;
}
.domain-box .domain-count {
    font-size: 1.25rem;
    font-weight: 700;
    color: #e2e8f0;
    margin-top: 4px;
}
</style>
""", unsafe_allow_html=True)


# ── Helper: Extract & Count Domains ────────────────────────────────────────────
def get_domain_counts(result_dict):
    all_urls = []
    
    # Collect all image matching URLs
    for key in ["exact_image_matches", "partial_matching_images", "visually_similar_images"]:
        for item in result_dict.get(key, []):
            all_urls.append(item.get("url", ""))
            
    # Collect all page URLs and their nested image URLs
    for page in result_dict.get("pages_with_matching_images", []):
        all_urls.append(page.get("url", ""))
        for img in page.get("full_matching_images", []):
            all_urls.append(img.get("url", ""))
        for img in page.get("partial_matching_images", []):
            all_urls.append(img.get("url", ""))
            
    # Parse URLs to get domains, ignoring empty ones and cleaning 'www.'
    domains = [urlparse(url).netloc.replace("www.", "") for url in all_urls if url]
    
    return dict(Counter(domains))


# ── Core Function ──────────────────────────────────────────────────────────────
def run_vision_detection(image_bytes: bytes) -> dict:
    client = vision.ImageAnnotatorClient()
    image = vision.Image(content=image_bytes)

    try:
        response = client.web_detection(image=image)
        annotations = response.web_detection

        if response.error.message:
            return {"status": "error", "message": response.error.message}

        results = {
            "status": "success",
            "exact_image_matches": [],
            "partial_matching_images": [],
            "visually_similar_images": [],
            "pages_with_matching_images": [],
            "web_entities": [],
            "best_guess_labels": [],
            "match_verdict": "",
        }

        if annotations.full_matching_images:
            results["exact_image_matches"] = [
                {"url": img.url} for img in annotations.full_matching_images
            ]

        if annotations.partial_matching_images:
            results["partial_matching_images"] = [
                {"url": img.url} for img in annotations.partial_matching_images
            ]

        if annotations.visually_similar_images:
            results["visually_similar_images"] = [
                {"url": img.url} for img in annotations.visually_similar_images
            ]

        if annotations.pages_with_matching_images:
            for page in annotations.pages_with_matching_images:
                page_data = {
                    "url": page.url,
                    "title": page.page_title,
                    "full_matching_images": [
                        {"url": img.url} for img in page.full_matching_images
                    ],
                    "partial_matching_images": [
                        {"url": img.url} for img in page.partial_matching_images
                    ],
                }
                results["pages_with_matching_images"].append(page_data)

        if annotations.web_entities:
            results["web_entities"] = [
                {
                    "entity_id": entity.entity_id,
                    "description": entity.description,
                    "score": entity.score,
                }
                for entity in annotations.web_entities
            ]

        if annotations.best_guess_labels:
            results["best_guess_labels"] = [
                {"label": item.label, "language_code": item.language_code}
                for item in annotations.best_guess_labels
            ]

        exact_count = len(results["exact_image_matches"])
        partial_count = len(results["partial_matching_images"])
        similar_count = len(results["visually_similar_images"])
        if exact_count > 0:
            results["match_verdict"] = "Exact copy detected (strongest evidence)."
        elif partial_count > 0:
            results["match_verdict"] = (
                "No exact copy found, but partial matches exist "
                "(likely cropped/edited/recompressed variant)."
            )
        elif similar_count > 0:
            results["match_verdict"] = (
                "No exact/partial match found, only visually similar images."
            )
        else:
            results["match_verdict"] = "No web matches found for this image."

        return results

    except Exception as e:
        return {"status": "internal_error", "message": str(e)}


# ── Helper: render a simple URL card ──────────────────────────────────────────
def url_card(url, title=None, show_preview=False):
    preview_html = ""
    if show_preview:
        preview_html = f'<br><img src="{url}" onerror="this.style.display=\'none\'">'
    title_html = f'<div class="title">{title}</div>' if title else ""
    st.markdown(
        f'<div class="result-card"><a href="{url}" target="_blank">{url}</a>'
        f'{title_html}{preview_html}</div>',
        unsafe_allow_html=True,
    )


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("<h1>🔍 Korrald Vision Scout</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='color:#94a3b8;margin-top:-10px;'>Google Cloud Vision — Web Detection | "
    "Upload an image to find where it appears on the internet.</p>",
    unsafe_allow_html=True,
)
st.divider()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    cred_file = st.file_uploader(
        "Google Credentials JSON",
        type=["json"],
        help="Upload your service account key file",
    )
    if cred_file:
        cred_path = f"/tmp/{cred_file.name}"
        with open(cred_path, "wb") as f:
            f.write(cred_file.read())
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = cred_path
        st.success("✅ Credentials loaded")
    else:
        # Fallback to default key if present
        default_key = "korrald-vision-search-7fc7f5743f03.json"
        if os.path.exists(default_key):
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = default_key
            st.info(f"Using default key: `{default_key}`")
        else:
            st.warning("⚠️ No credentials found")

    st.markdown("---")
    show_previews = st.toggle("Show image previews", value=True)
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b;font-size:0.75rem;'>Powered by Google Cloud Vision API</p>", unsafe_allow_html=True)

# ── Main Upload Area ───────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload an image to scan",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    label_visibility="collapsed",
)

if uploaded_file:
    col_img, col_btn = st.columns([3, 1])
    with col_img:
        st.image(uploaded_file, caption=uploaded_file.name, use_container_width=True)
    with col_btn:
        st.markdown("<br><br>", unsafe_allow_html=True)
        scan_btn = st.button("🚀 Run Scan", use_container_width=True, type="primary")

    if scan_btn:
        image_bytes = uploaded_file.read()

        with st.spinner("🔎 Scanning image via Google Vision..."):
            result = run_vision_detection(image_bytes)

        if result["status"] != "success":
            st.error(f"❌ Error: {result.get('message', 'Unknown error')}")
        else:
            # ── NEW: Total Match Banner ────────────────────────────────────────
            total_web_results = (
                len(result["exact_image_matches"]) +
                len(result["partial_matching_images"]) +
                len(result["visually_similar_images"]) +
                len(result["pages_with_matching_images"])
            )
            
            st.markdown(
                f"""
                <div style="background: linear-gradient(90deg, rgba(167,139,250,0.1), rgba(96,165,250,0.1)); 
                            border: 1px solid rgba(167,139,250,0.3); border-radius: 12px; 
                            padding: 15px 20px; text-align: center; margin-bottom: 20px;">
                    <h2 style="margin: 0; color: #e2e8f0; font-size: 1.8rem; font-weight: 700;">
                        🌍 Total <span style="color: #a78bfa;">{total_web_results}</span> Web Matches Found
                    </h2>
                </div>
                """, 
                unsafe_allow_html=True
            )

            # ── Stats Row ──────────────────────────────────────────────────────
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            stats = [
                ("exact_image_matches",     "🔴 Exact Matches"),
                ("partial_matching_images", "🟡 Partial Matches"),
                ("visually_similar_images", "🟢 Visual Similar"),
                ("pages_with_matching_images", "🌐 Source Pages"),
                ("web_entities", "🏷️ Web Entities"),
                ("best_guess_labels", "🧠 Best Guess"),
            ]
            for col, (key, label) in zip([c1, c2, c3, c4, c5, c6], stats):
                with col:
                    st.markdown(
                        f'<div class="stat-box"><div class="num">{len(result[key])}</div>'
                        f'<div class="label">{label}</div></div>',
                        unsafe_allow_html=True,
                    )

            st.markdown("<br>", unsafe_allow_html=True)
            st.info(f"📌 Verdict: {result['match_verdict']}")

            # ── Website Breakdown Section ──────────────────────────────────────
            st.markdown("<br><h3>📊 Website Breakdown</h3>", unsafe_allow_html=True)
            st.markdown("<p style='color:#94a3b8; font-size:0.9rem;'>Top domains where this image or similar matches were found:</p>", unsafe_allow_html=True)
            
            domain_stats = get_domain_counts(result)
            
            if domain_stats:
                # Sort domains by count (highest first)
                sorted_domains = dict(sorted(domain_stats.items(), key=lambda x: x[1], reverse=True))
                
                # Display in a grid format (3 columns)
                cols = st.columns(3)
                for i, (domain, count) in enumerate(sorted_domains.items()):
                    with cols[i % 3]:
                        st.markdown(
                            f"""
                            <div class="domain-box">
                                <div class="domain-name">{domain}</div>
                                <div class="domain-count">{count} Matches</div>
                            </div>
                            """, 
                            unsafe_allow_html=True
                        )
            else:
                st.info("No domain data available to display.")
                
            st.markdown("<br>", unsafe_allow_html=True)

            # ── Result Tabs (NEW: With Dynamic Counts) ─────────────────────────
            tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
                f"🌐 Source Pages ({len(result['pages_with_matching_images'])})",
                f"🟡 Partial Matches ({len(result['partial_matching_images'])})",
                f"🟢 Visual Similar ({len(result['visually_similar_images'])})",
                f"🔴 Exact Matches ({len(result['exact_image_matches'])})",
                f"🏷️ Web Entities ({len(result['web_entities'])})",
                f"🧠 Best Guess ({len(result['best_guess_labels'])})",
                "📄 Raw JSON",
            ])

            with tab1:
                pages = result["pages_with_matching_images"]
                if pages:
                    for page in pages:
                        nested = page.get("partial_matching_images", [])
                        nested_full = page.get("full_matching_images", [])
                        nested_full_html = "".join(
                            [f'<div class="nested-img">✅ Full: {img["url"]}</div>' for img in nested_full]
                        ) if nested_full else ""
                        nested_html = "".join(
                            [f'<div class="nested-img">↳ Partial: {img["url"]}</div>' for img in nested]
                        ) if nested else ""
                        st.markdown(
                            f'<div class="result-card">'
                            f'<a href="{page["url"]}" target="_blank">{page["url"]}</a>'
                            f'<div class="title">{page["title"]}</div>'
                            f'{nested_full_html}{nested_html}</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("No source pages found.")

            with tab2:
                items = result["partial_matching_images"]
                if items:
                    cols = st.columns(2)
                    for i, item in enumerate(items):
                        with cols[i % 2]:
                            url_card(item["url"], show_preview=show_previews)
                else:
                    st.info("No partial matches found.")

            with tab3:
                items = result["visually_similar_images"]
                if items:
                    cols = st.columns(2)
                    for i, item in enumerate(items):
                        with cols[i % 2]:
                            url_card(item["url"], show_preview=show_previews)
                else:
                    st.info("No visually similar images found.")

            with tab4:
                items = result["exact_image_matches"]
                if items:
                    for item in items:
                        url_card(item["url"], show_preview=show_previews)
                else:
                    st.info("No exact matches found.")

            with tab5:
                entities = result["web_entities"]
                if entities:
                    for entity in entities:
                        title = f'{entity["description"] or "Unknown"} | score: {entity["score"]:.3f}'
                        entity_url = f'https://kgsearch.google.com/{entity["entity_id"]}' if entity["entity_id"] else "https://google.com"
                        url_card(entity_url, title=title, show_preview=False)
                else:
                    st.info("No web entities found.")

            with tab6:
                labels = result["best_guess_labels"]
                if labels:
                    for item in labels:
                        st.markdown(
                            f'<div class="result-card"><span class="pill">{item["language_code"] or "und"}</span>'
                            f'<div class="title">{item["label"]}</div></div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("No best-guess labels found.")

            with tab7:
                st.json(result)

            # ── Download Button ────────────────────────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            st.download_button(
                label="⬇️ Download output.json",
                data=json.dumps(result, indent=2, ensure_ascii=False),
                file_name="output.json",
                mime="application/json",
                use_container_width=True,
            )

else:
    st.markdown(
        """
        <div style="text-align:center;padding:60px 20px;color:#475569;">
            <div style="font-size:4rem;">🖼️</div>
            <p style="font-size:1.1rem;margin-top:10px;">Upload an image above to start scanning</p>
            <p style="font-size:0.85rem;">Supported formats: JPG, PNG, WEBP, BMP</p>
        </div>
        """,
        unsafe_allow_html=True,
    )