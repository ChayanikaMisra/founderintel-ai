import io

import pdfplumber


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract all text from a PDF given its raw bytes.
    Joins text from every page into one combined string.

    Why pdfplumber?
    It has a simple, readable API well-suited for text-based PDFs.
    Limitation: it cannot read scanned/image PDFs (those need OCR, a later step).

    Raises:
        ValueError:   PDF opened fine but contained no extractable text.
        RuntimeError: File could not be parsed as a PDF at all.
    """
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            pages_text = [
                page.extract_text().strip()
                for page in pdf.pages
                if page.extract_text()  # skip pages that return None or empty string
            ]

        combined = "\n\n".join(pages_text).strip()

        if not combined:
            raise ValueError(
                "No extractable text found in this PDF. "
                "The file may contain only scanned images. "
                "Text-based PDFs are required at this stage."
            )

        return combined

    except ValueError:
        raise  # re-raise our own message unchanged
    except Exception as e:
        raise RuntimeError(f"Could not parse the PDF file: {e}") from e
