"""fieldscan — extract typed fields from scanned documents.

The headline idea is in :mod:`fieldscan.ocr`: a field is accepted only
when several independent preparations of the same pixels read it the
same way. See the README for why that beats trying harder and taking
the best-looking answer.
"""

from .pipeline import DocumentResult, FieldResult, extract, extract_file, load_page
from .template import Template, load as load_template

__version__ = "0.1.0"

__all__ = [
    "DocumentResult",
    "FieldResult",
    "Template",
    "extract",
    "extract_file",
    "load_page",
    "load_template",
]
