"""Publish the selected model and Gradio Space after HF authentication."""

from __future__ import annotations

import io
import json
from pathlib import Path

from huggingface_hub import HfApi, SpaceHardware, get_token
from huggingface_hub.errors import HfHubHTTPError


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    token = get_token()
    if not token:
        raise SystemExit(
            "Hugging Face login is required. Run `.venv/Scripts/hf.exe auth login` "
            "or set HF_TOKEN, then rerun this script."
        )
    best = json.loads((ROOT / "results" / "best_model.json").read_text(encoding="utf-8"))
    if best["model"] != "classical_tfidf":
        raise SystemExit("This deployment helper currently packages the classical TF-IDF winner only.")

    api = HfApi(token=token)
    account = api.whoami()
    username = account["name"]
    model_repo = f"{username}/signal-desk-tfidf"
    space_repo = f"{username}/the-signal-desk"
    api.create_repo(model_repo, repo_type="model", private=False, exist_ok=True)
    api.upload_file(
        path_or_fileobj=ROOT / "models" / "classical_tfidf.joblib",
        path_in_repo="model.joblib",
        repo_id=model_repo,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj=ROOT / "model_card.md",
        path_in_repo="README.md",
        repo_id=model_repo,
        repo_type="model",
    )

    try:
        api.create_repo(
            space_repo,
            repo_type="space",
            space_sdk="gradio",
            space_hardware=SpaceHardware.ZERO_A10G,
            private=False,
            exist_ok=True,
        )
    except HfHubHTTPError as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status == 402:
            print(f"Model published: https://huggingface.co/{model_repo}")
            print("Space creation is blocked by the Hugging Face account eligibility or plan (HTTP 402).")
            raise SystemExit(2) from error
        raise
    uploads = (
        (ROOT / "app.py", "app.py"),
        (ROOT / "requirements-space.txt", "requirements.txt"),
        (ROOT / "README_space.md", "README.md"),
    )
    for local_path, path_in_repo in uploads:
        api.upload_file(path_or_fileobj=local_path, path_in_repo=path_in_repo, repo_id=space_repo, repo_type="space")
    api.upload_file(
        path_or_fileobj=io.BytesIO((model_repo + "\n").encode("utf-8")),
        path_in_repo="model_repo.txt",
        repo_id=space_repo,
        repo_type="space",
    )
    print(json.dumps({
        "model_repo": f"https://huggingface.co/{model_repo}",
        "space": f"https://huggingface.co/spaces/{space_repo}",
    }, indent=2))


if __name__ == "__main__":
    main()
