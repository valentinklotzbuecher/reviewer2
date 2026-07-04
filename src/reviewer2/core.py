"""Anthropic (Claude) API client with upload caching, retry logic, and PDF tools."""

from __future__ import annotations

import atexit
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime

from pathlib import Path

import anthropic
from pypdf import PdfReader, PdfWriter

from reviewer2.paths import prompts_dir

# Per-call usage records. Appended by call_claude, consumed by helpers.calculate_cost.
USAGE_LOG: list[dict] = []

# { local_file_path: anthropic_file_id }. Reset with cleanup_resources.
_FILE_CACHE: dict[str, str] = {}

# Model tiers. Stages ask for a tier; the tier decides cost/capability.
#   light    — metadata extraction, sanity checks, formatting glue
#   standard — compilers, extraction, fact checks
#   heavy    — red team, assessment, reviewer, writer mode
MODELS = {
    "light": "claude-haiku-4-5",
    "standard": "claude-sonnet-5",
    "heavy": "claude-opus-4-8",
}

# Files API beta — needed for uploading the PDF once and referencing it by id.
_BETAS = ["files-api-2025-04-14"]

# Effort is rejected by Haiku-tier models.
_EFFORT_MODELS = ("claude-opus", "claude-sonnet-5", "claude-fable")

_MAX_PAUSE_CONTINUATIONS = 5


def _client() -> anthropic.Anthropic:
    # The SDK resolves credentials itself (ANTHROPIC_API_KEY, auth token, or
    # an `ant auth login` profile), so no explicit key handling here.
    return anthropic.Anthropic(max_retries=3)


def get_or_upload_file(client, file_path, force_upload=False):
    """Upload a PDF to the Files API once per session; reuse the id after that."""
    global _FILE_CACHE

    if not force_upload and file_path in _FILE_CACHE:
        return _FILE_CACHE[file_path]

    print(f"    ↳ 📤 Uploading NEW file to Anthropic: {os.path.basename(file_path)}...")
    try:
        with open(file_path, "rb") as f:
            uploaded = client.beta.files.upload(
                file=(os.path.basename(file_path), f, "application/pdf"),
            )
        _FILE_CACHE[file_path] = uploaded.id
        print(f"    ✓ Upload complete: {uploaded.id} (Cached)")
        return uploaded.id
    except Exception as e:
        if file_path in _FILE_CACHE:
            del _FILE_CACHE[file_path]
        raise IOError(f"Error uploading PDF '{file_path}': {e}")


def cleanup_resources():
    """Delete every remote file uploaded during this session."""
    global _FILE_CACHE
    if not _FILE_CACHE:
        return

    print("\n🧹 Cleaning up Anthropic resources...")
    try:
        client = _client()
        for _path, file_id in list(_FILE_CACHE.items()):
            try:
                client.beta.files.delete(file_id)
                print(f"  ✓ Deleted remote file: {file_id}")
            except Exception as e:
                if "404" not in str(e):
                    print(f"  ⚠ Failed to delete {file_id}: {e}")
        _FILE_CACHE.clear()
    except Exception as e:
        print(f"  ⚠ Cleanup initialization failed: {e}")


atexit.register(cleanup_resources)


def _resolve_effort(thinking_level, thinking_budget):
    """Map legacy thinking knobs onto the effort parameter."""
    if thinking_level in ("low", "medium", "high"):
        return thinking_level
    if thinking_budget is None or thinking_budget == -1:
        return "high"
    if thinking_budget == 0:
        return "low"
    return "low" if thinking_budget <= 1000 else "medium"


def call_claude(
    prompt=None,
    pdf_file_path=None,
    model_type="light",
    temperature=None,  # accepted for call-site compatibility; not sent
    thinking_level=None,
    thinking_budget=None,
    media_resolution=None,  # Gemini-era knob; ignored
    system_instruction=None,
    max_retries=10,
    retry_forever_on_rate_limit=True,
    step=None,
    use_search=False,
    max_output_tokens=None,
):
    """Call Claude with retries, PDF caching, and effort-mapped thinking.

    ``ANTHROPIC_MODEL_OVERRIDE`` in the environment forces every call to a
    single model, useful for cheap smoke runs against Haiku.
    """
    override = os.environ.get("ANTHROPIC_MODEL_OVERRIDE")
    if override:
        model_name = MODELS.get(override, override)
    else:
        model_name = MODELS.get(model_type)
        if not model_name:
            print(f"  ⚠  Warning: Unknown model_type '{model_type}', falling back to light")
            model_name = MODELS["light"]

    client = _client()

    effort = _resolve_effort(thinking_level, thinking_budget)
    thinking_off = thinking_budget == 0

    request_kwargs: dict = {
        "model": model_name,
        "max_tokens": max_output_tokens or (8192 if model_name == MODELS["light"] else 32000),
        "betas": _BETAS,
    }
    if system_instruction:
        request_kwargs["system"] = system_instruction

    if model_name.startswith(_EFFORT_MODELS):
        request_kwargs["output_config"] = {"effort": effort}
        if model_name.startswith("claude-opus"):
            # Opus runs without thinking unless adaptive is set explicitly.
            if not thinking_off:
                request_kwargs["thinking"] = {"type": "adaptive"}
        else:
            # Sonnet 5 defaults to adaptive when the field is omitted.
            if thinking_off:
                request_kwargs["thinking"] = {"type": "disabled"}

    if use_search:
        # Haiku only supports the basic search variant.
        search_type = "web_search_20260209" if model_name.startswith(_EFFORT_MODELS) else "web_search_20250305"
        request_kwargs["tools"] = [
            {"type": search_type, "name": "web_search", "max_uses": 5}
        ]

    attempt = 0
    base_delay = 5
    max_delay = 300

    while True:
        attempt += 1

        content = []
        if pdf_file_path:
            try:
                file_id = get_or_upload_file(client, pdf_file_path)
                content.append({
                    "type": "document",
                    "source": {"type": "file", "file_id": file_id},
                    # The same PDF fronts nearly every stage: cache it so
                    # later stages read the prefix at ~0.1x price.
                    "cache_control": {"type": "ephemeral"},
                })
            except Exception as e:
                print(f"    ⚠  Upload failed inside retry loop: {e}")
                time.sleep(5)
                if attempt >= max_retries:
                    raise
                continue

        if prompt:
            content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]

        try:
            text_parts: list[str] = []
            continuations = 0
            while True:
                with client.beta.messages.stream(messages=messages, **request_kwargs) as stream:
                    response = stream.get_final_message()

                usage = getattr(response, "usage", None)
                if usage:
                    USAGE_LOG.append({
                        "model_name": model_name,
                        "input_tokens": getattr(usage, "input_tokens", 0) or 0,
                        "cache_read_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
                        "cache_write_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
                        "output_tokens": getattr(usage, "output_tokens", 0) or 0,
                        "timestamp": datetime.now().isoformat(),
                        "step": step or "unknown",
                    })

                if response.stop_reason == "refusal":
                    details = getattr(response, "stop_details", None)
                    raise RuntimeError(f"FATAL: Request refused by model. Details: {details}")

                for block in response.content:
                    if getattr(block, "type", None) == "text" and block.text:
                        text_parts.append(block.text)

                # Server-side tools (web search) can pause the turn; resume it.
                if response.stop_reason == "pause_turn":
                    continuations += 1
                    if continuations > _MAX_PAUSE_CONTINUATIONS:
                        break
                    messages = [
                        messages[0],
                        {"role": "assistant", "content": response.content},
                    ]
                    continue
                break

            result = "".join(text_parts).strip()
            if not result:
                raise ValueError("API returned empty text")
            return result

        except anthropic.RateLimitError as e:
            delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
            print(f"    ↳ Rate Limited (429) on attempt {attempt}. Waiting {delay}s...")
            time.sleep(delay)
            if not retry_forever_on_rate_limit and attempt >= max_retries:
                raise RuntimeError(f"Rate limit exceeded after {attempt} attempts: {e}")
            continue
        except anthropic.APIStatusError as e:
            if e.status_code >= 500:
                delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
                print(f"    ⚠  Server Error {e.status_code} (Attempt {attempt}). Waiting {delay}s...")
                time.sleep(delay)
                if attempt >= max_retries:
                    raise RuntimeError(f"Server error after {attempt} attempts: {e}")
                continue
            if e.status_code == 404 and pdf_file_path and pdf_file_path in _FILE_CACHE:
                # Remote file expired or was deleted: re-upload and retry.
                print("    ⚠  Remote file not found (404). Forcing re-upload on next attempt.")
                del _FILE_CACHE[pdf_file_path]
                if attempt >= max_retries:
                    raise RuntimeError(f"File access failed after {attempt} attempts: {e}")
                time.sleep(2)
                continue
            raise
        except anthropic.APIConnectionError as e:
            delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
            print(f"    ⚠  Network Error (Attempt {attempt}/{max_retries}). Retrying in {delay}s...")
            time.sleep(delay)
            if attempt >= max_retries:
                raise RuntimeError(f"Connection failed after {attempt} attempts: {e}")
            continue
        except Exception as e:
            err_str = str(e)
            if "FATAL" in err_str:
                raise
            delay = min(base_delay * (2 ** (attempt - 1)), 30)
            print(f"    ⚠  API Error (Attempt {attempt}/{max_retries}): {err_str[:200]}")
            time.sleep(delay)
            if attempt >= max_retries:
                raise RuntimeError(f"Claude API call failed after {attempt} attempts. Last error: {err_str}")


def save_output(content, filename, output_dir):
    if content is None:
        print(f"  ⚠  WARNING: content is None for {filename}. Creating empty file.")
        content = ""
    with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  ✓ Saved: {filename}")


def load_prompt(prompt_path):
    """Load a prompt file and inline the ``{{OUTPUT_FORMAT}}`` resource if referenced.

    A relative path of the form ``prompts/<name>`` resolves against the packaged
    prompts directory (overridable via ``REVIEWER2_PROMPTS_DIR``), so pipeline
    callers can keep using short literals regardless of cwd.
    """
    path = Path(prompt_path)
    if not path.is_absolute() and path.parts and path.parts[0] == "prompts":
        path = prompts_dir().joinpath(*path.parts[1:])

    if not path.exists():
        return f"[Error: Prompt file {path} missing]"

    text = path.read_text(encoding="utf-8")

    if "{{OUTPUT_FORMAT}}" in text:
        output_format_path = prompts_dir() / "resources" / "output_format.txt"
        if output_format_path.exists():
            text = text.replace("{{OUTPUT_FORMAT}}", output_format_path.read_text(encoding="utf-8"))
        else:
            text = text.replace("{{OUTPUT_FORMAT}}", "")
    return text


def sanitize_pdf_ghostscript(input_path):
    if os.path.getsize(input_path) == 0:
        return input_path

    fd, fixed_path = tempfile.mkstemp(suffix=".pdf", prefix="sanitized_")
    os.close(fd)

    gs_cmd = shutil.which("gs")
    if gs_cmd:
        cmd = [gs_cmd, "-o", fixed_path, "-sDEVICE=pdfwrite", "-dPDFSETTINGS=/prepress", "-dQUIET", input_path]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(fixed_path) and os.path.getsize(fixed_path) > 0:
                return fixed_path
        except subprocess.CalledProcessError:
            pass

    try:
        reader = PdfReader(input_path)
        writer = PdfWriter()
        for page in reader.pages:
            writer.add_page(page)
        writer.write(fixed_path)
        return fixed_path
    except Exception:
        pass

    return input_path


def merge_pdfs_python(main_pdf, supplement_source, output_dir=None):
    if output_dir:
        output_path = os.path.join(output_dir, os.path.basename(main_pdf))
    else:
        output_path = main_pdf

    temp_path = output_path + ".tmp_merging"

    writer = PdfWriter()
    page_info = {"pages": []}

    supplement_pdfs = []
    if isinstance(supplement_source, list):
        supplement_pdfs = supplement_source
    elif isinstance(supplement_source, str) and os.path.isdir(supplement_source):
        files = sorted(os.listdir(supplement_source))
        supplement_pdfs = [os.path.join(supplement_source, f) for f in files if f.lower().endswith(".pdf")]

    try:
        reader = PdfReader(main_pdf)
        main_page_count = len(reader.pages)
        for page in reader.pages:
            writer.add_page(page)
        page_info["pages"].append({
            "name": "Main document",
            "pages": main_page_count,
            "numbering": "See main text page numbers",
            "pdf_start": 1,
            "pdf_end": main_page_count,
        })
    except Exception as e:
        print(f"  ✗ Error merging main PDF: {e}")
        return main_pdf, page_info

    current_pdf_page = main_page_count + 1

    if supplement_pdfs:
        sep_path = prompts_dir() / "resources" / "separator_supp.pdf"
        if sep_path.exists():
            try:
                sep_reader = PdfReader(str(sep_path))
                sep_count = len(sep_reader.pages)
                for page in sep_reader.pages:
                    writer.add_page(page)
                current_pdf_page += sep_count
            except Exception as e:
                print(f"  ⚠ Warning: Could not merge separator: {e}")
        else:
            print(f"  ⚠ Warning: Separator file not found at {sep_path}")

    for _i, supp_pdf in enumerate(supplement_pdfs, 1):
        try:
            reader = PdfReader(supp_pdf)
            supp_page_count = len(reader.pages)
            for page in reader.pages:
                writer.add_page(page)

            first_page_text = ""
            try:
                first_page_text = reader.pages[0].extract_text()
            except Exception:
                pass

            numbering = "Unknown"
            if re.search(r"\bS\d+\b", first_page_text):
                numbering = "S-numbered"
            elif re.search(r"\bAppendix\s+[A-Z]\b", first_page_text, re.IGNORECASE):
                numbering = "Appendix-lettered"

            filename = os.path.basename(supp_pdf)
            display_name = re.sub(r"^\d+_\d+_", "", filename)
            page_info["pages"].append({
                "name": display_name,
                "pages": supp_page_count,
                "numbering": numbering,
                "pdf_start": current_pdf_page,
                "pdf_end": current_pdf_page + supp_page_count - 1,
            })
            current_pdf_page += supp_page_count
        except Exception as e:
            print(f"  ⚠  Skipped corrupt supplement {supp_pdf}: {e}")

    with open(temp_path, "wb") as f:
        writer.write(f)
    if os.path.exists(output_path):
        os.remove(output_path)
    shutil.move(temp_path, output_path)
    return output_path, page_info
