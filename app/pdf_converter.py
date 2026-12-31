"""PDF to Markdown, with a model-written description in place of each image."""

import logging
import os
from typing import Callable, Dict, Optional

import ollama
import pymupdf

log = logging.getLogger(__name__)

DEFAULT_VISION_MODEL = "gemma3:4b"      # OLLAMA_VISION_MODEL in .env chooses another
CONTEXT_CHARS = 200                     # how much text either side of an image the vision model is shown

_DESCRIBE = (
    "Provide a concise, one-sentence description for the following image or icon. "
    "If an image, the caption should describe what it shows and why it is important. "
    "If an icon, the caption should include what it is used for, not what it looks like."
)


def _block_text(block: dict) -> str:
    """The text of a text block, one line per line."""
    return "".join("".join(span["text"] for span in line["spans"]) + "\n" for line in block.get("lines", []))


def _describe_image(image: bytes, before: str, after: str) -> str:
    """What an image shows, from the local vision model, given the text around it."""
    prompt = _DESCRIBE
    if before or after:
        prompt += (" Choose either Before Context or After Context, but not both. "
                   f'Before Context: "{before}" After Context: "{after}"')
    reply = ollama.chat(model=os.getenv("OLLAMA_VISION_MODEL") or DEFAULT_VISION_MODEL,
                        messages=[{"role": "user", "content": prompt, "images": [image]}])
    return " ".join(reply["message"]["content"].split())


def markdown_name(pdf_name: str) -> str:
    """The name of the Markdown file a PDF is converted to."""
    return os.path.splitext(os.path.basename(pdf_name))[0] + ".md"


def pdf_to_markdown(pdf_path: str, output_dir: str = "files", checkpoint: Optional[Callable[[], None]] = None,
                    described: Optional[Dict[int, str]] = None) -> str:
    """
    Convert a PDF to Markdown. Images become a one-line description of what they show, when a vision model is
    available in Ollama; otherwise just their place in the document is kept.

    Args:
        pdf_path: Path to the PDF file to convert
        output_dir: Directory to write the Markdown to
        checkpoint: called before each page and image; it may raise to stop the conversion
        described: the descriptions of images, by their number in the document. Those in it aren't asked for again, and
            new ones are added, so a conversion that was stopped can go on without repeating them

    Returns:
        Path to the generated Markdown file

    Raises:
        ValueError: if the PDF is password-protected
    """
    parts = []
    images = 0
    checkpoint = checkpoint or (lambda: None)
    described = {} if described is None else described
    vision_works = True         # until it turns out there is no model to ask
    with pymupdf.open(pdf_path) as doc:
        if doc.needs_pass:
            raise ValueError(f"{os.path.basename(pdf_path)} is password-protected")
        for number, page in enumerate(doc, 1):
            checkpoint()
            parts.append(f"## Page {number}\n\n")
            blocks = page.get_text("dict", sort=True).get("blocks", [])
            for i, block in enumerate(blocks):
                if block["type"] == 0:
                    parts.append(_block_text(block) + "\n")
                    continue
                if block["type"] != 1:
                    continue
                images += 1
                name = f"image-{images}.{block.get('ext') or 'png'}"
                description = described.get(images, "")
                if vision_works and not description:
                    checkpoint()
                    before = "".join(_block_text(b) for b in blocks[:i] if b["type"] == 0).strip()[-CONTEXT_CHARS:]
                    after = "".join(_block_text(b) for b in blocks[i + 1:] if b["type"] == 0).strip()[:CONTEXT_CHARS]
                    try:
                        description = described[images] = _describe_image(block["image"], before, after)
                    except Exception as error:
                        # Ollama off, or without that model: every other image would fail the same way
                        vision_works = not isinstance(error, ConnectionError) and getattr(error, "status_code", 0) != 404
                        log.warning("couldn't describe image %d of %s: %s", images, os.path.basename(pdf_path), error)
                parts.append(f"![{description or name}]({name})\n\n")

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, markdown_name(pdf_path))
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    return output_path
