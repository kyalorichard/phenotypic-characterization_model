"""Small typed-enough HTTP client for the Streamlit frontend."""
import os
import requests
import streamlit as st

DEFAULT_TIMEOUT = (5, 45)


def api_base_url():
    # Streamlit Community Cloud secrets are exposed through st.secrets,
    # not guaranteed to be present in os.environ.
    value = os.getenv("BODY_WEIGHT_API_URL", "").strip()
    if not value:
        try:
            value = str(st.secrets.get("BODY_WEIGHT_API_URL", "")).strip()
        except Exception:
            value = ""
    return value.rstrip("/")


def predict_via_api(species, variant, heart_girth_cm, rump_height_cm=None, withers_height_cm=None):
    base = api_base_url()
    if not base:
        raise RuntimeError("Body-weight API is not configured. Add BODY_WEIGHT_API_URL to Streamlit Cloud → App settings → Secrets.")
    payload = {"heart_girth_cm": float(heart_girth_cm)}
    if rump_height_cm is not None:
        payload["rump_height_cm"] = float(rump_height_cm)
    if withers_height_cm is not None:
        payload["withers_height_cm"] = float(withers_height_cm)
    response = requests.post(
        f"{base}/predict/{species.lower()}/{variant}",
        json=payload,
        timeout=DEFAULT_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def compare_via_api(species, heart_girth_cm, rump_height_cm, withers_height_cm):
    base = api_base_url()
    if not base:
        raise RuntimeError("Body-weight API is not configured. Add BODY_WEIGHT_API_URL to Streamlit Cloud → App settings → Secrets.")
    response = requests.post(
        f"{base}/predict/{species.lower()}/compare",
        json={
            "heart_girth_cm": float(heart_girth_cm),
            "rump_height_cm": float(rump_height_cm),
            "withers_height_cm": float(withers_height_cm),
        },
        timeout=DEFAULT_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=30, show_spinner=False)
def check_api_health():
    base = api_base_url()
    if not base:
        return {"status": "not-configured"}
    response = requests.get(f"{base}/health", timeout=(5, 10))
    response.raise_for_status()
    return response.json()
