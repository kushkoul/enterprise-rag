import io
from pathlib import Path
import zipfile

from defusedxml.ElementTree import fromstring as safe_xml_fromstring
from defusedxml.common import DefusedXmlException

from app.ingestion.loaders.base import BaseDocumentLoader, DocumentUnit, compute_sha256

# OpenXML XML Namespace
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W_BODY = f"{{{W_NS}}}body"
W_P = f"{{{W_NS}}}p"
W_PPR = f"{{{W_NS}}}pPr"
W_PSTYLE = f"{{{W_NS}}}pStyle"
W_R = f"{{{W_NS}}}r"
W_T = f"{{{W_NS}}}t"
W_TBL = f"{{{W_NS}}}tbl"
W_TR = f"{{{W_NS}}}tr"
W_TC = f"{{{W_NS}}}tc"
W_VAL = f"{{{W_NS}}}val"

# Security Limits
MAX_COMPRESSED_SIZE = 10 * 1024 * 1024       # 10 MB
MAX_UNCOMPRESSED_SIZE = 50 * 1024 * 1024     # 50 MB
MAX_ZIP_ENTRIES = 1000                        # Maximum number of files in ZIP
MAX_COMPRESSION_RATIO = 100.0                 # Max ratio per entry
MAX_XML_READ_BYTES = 25 * 1024 * 1024        # 25 MB max for word/document.xml

REQUIRED_PARTS = (
    "[Content_Types].xml",
    "_rels/.rels",
    "word/document.xml",
)


class DocxLoader(BaseDocumentLoader):
    """
    Secure OpenXML DOCX document loader.
    Parses strictly in-memory using defusedxml, enforcing ZIP bomb,
    compression ratio, DTD, and encryption protections.
    """

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        return (".docx",)

    def load(self, file_path: str | Path) -> list[DocumentUnit]:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"DOCX file not found: {file_path}")

        if path.suffix.lower() != ".docx":
            raise ValueError(f"The provided file is not a DOCX document: {path.name}")

        file_size = path.stat().st_size
        if file_size == 0:
            raise ValueError("Uploaded DOCX file is empty.")

        if file_size > MAX_COMPRESSED_SIZE:
            raise ValueError(
                f"DOCX file size ({file_size} bytes) exceeds limit of {MAX_COMPRESSED_SIZE} bytes."
            )

        document_hash = compute_sha256(path)

        # --------------------------------------------------
        # 1. In-memory ZIP structure validation & limits
        # --------------------------------------------------
        try:
            with path.open("rb") as f:
                raw_bytes = f.read()

            if not (raw_bytes.startswith(b"PK\x03\x04") or raw_bytes.startswith(b"PK\x05\x06") or raw_bytes.startswith(b"PK\x07\x08")):
                raise ValueError("File header does not match valid ZIP/DOCX signature.")

            zip_buffer = io.BytesIO(raw_bytes)
            zip_file = zipfile.ZipFile(zip_buffer, mode="r")
        except zipfile.BadZipFile as error:
            raise ValueError(f"Malformed or corrupt DOCX archive: {error}") from error
        except ValueError:
            raise
        except Exception as error:
            raise ValueError(f"Failed to open DOCX archive: {error}") from error

        try:
            entries = zip_file.infolist()

            if len(entries) > MAX_ZIP_ENTRIES:
                raise ValueError(
                    f"DOCX archive contains {len(entries)} entries, exceeding limit of {MAX_ZIP_ENTRIES}."
                )

            total_uncompressed = 0
            archive_names = set()

            for info in entries:
                archive_names.add(info.filename)

                # Check encryption flag bit 0
                if info.flag_bits & 0x1:
                    raise ValueError("Password-protected or encrypted DOCX archives are not supported.")

                total_uncompressed += info.file_size
                if total_uncompressed > MAX_UNCOMPRESSED_SIZE:
                    raise ValueError(
                        f"DOCX uncompressed size exceeds safety ceiling of {MAX_UNCOMPRESSED_SIZE} bytes."
                    )

                # Ratio validation (only for non-trivial entries)
                compressed = max(info.compress_size, 1)
                ratio = info.file_size / compressed
                if info.file_size > 1024 and ratio > MAX_COMPRESSION_RATIO:
                    raise ValueError(
                        f"DOCX entry '{info.filename}' has excessive compression ratio ({ratio:.1f}:1). "
                        "Potential Zip Bomb detected."
                    )

            # Check required package parts
            for required in REQUIRED_PARTS:
                if required not in archive_names:
                    raise ValueError(
                        f"DOCX package is missing required structural part: '{required}'."
                    )

            # --------------------------------------------------
            # 2. Extract and validate word/document.xml in memory
            # --------------------------------------------------
            doc_info = zip_file.getinfo("word/document.xml")
            if doc_info.file_size > MAX_XML_READ_BYTES:
                raise ValueError(
                    f"word/document.xml exceeds max parsing size of {MAX_XML_READ_BYTES} bytes."
                )

            xml_bytes = zip_file.read("word/document.xml")

            # Check for forbidden XML declarations (DTD / entity expansion attacks)
            if b"<!DOCTYPE" in xml_bytes or b"<!ENTITY" in xml_bytes:
                raise ValueError(
                    "DOCX document contains prohibited XML DTD or entity declarations."
                )

            # Parse with defusedxml (in-memory, safe from XXE & entity blowup)
            try:
                root = safe_xml_fromstring(xml_bytes)
            except DefusedXmlException as error:
                raise ValueError(f"DOCX XML failed security verification: {error}") from error
            except Exception as error:
                raise ValueError(f"Failed to parse DOCX XML structure: {error}") from error

        finally:
            zip_file.close()

        # --------------------------------------------------
        # 3. Extract text units preserving document reading order
        # --------------------------------------------------
        body = root.find(W_BODY)
        if body is None:
            raise ValueError("DOCX document.xml does not contain a <w:body> element.")

        units: list[DocumentUnit] = []
        current_heading = "General"
        unit_index = 0
        section_para_counter = 0
        table_counter = 0
        total_extracted_text = 0

        for element in body:
            if element.tag == W_P:
                # Check if this paragraph is a heading
                is_heading, heading_text = self._check_heading(element)
                para_text = self._extract_paragraph_text(element)

                if not para_text:
                    continue

                total_extracted_text += len(para_text)
                unit_index += 1

                if is_heading:
                    current_heading = heading_text if heading_text else para_text
                    section_para_counter = 0
                    location = f"Heading: {current_heading}"
                    unit: DocumentUnit = {
                        "source": path.name,
                        "text": para_text,
                        "location": location,
                        "doc_type": "docx",
                        "unit_index": unit_index,
                        "document_hash": document_hash,
                        "section": current_heading,
                        "element_type": "heading",
                    }
                else:
                    section_para_counter += 1
                    if current_heading != "General":
                        location = f"Section: {current_heading}, Para {section_para_counter}"
                    else:
                        location = f"Para {section_para_counter}"

                    unit: DocumentUnit = {
                        "source": path.name,
                        "text": para_text,
                        "location": location,
                        "doc_type": "docx",
                        "unit_index": unit_index,
                        "document_hash": document_hash,
                        "element_type": "paragraph",
                    }
                    if current_heading != "General":
                        unit["section"] = current_heading

                units.append(unit)

            elif element.tag == W_TBL:
                table_counter += 1
                row_counter = 0

                for row in element.findall(W_TR):
                    cell_texts = []
                    for cell in row.findall(W_TC):
                        cell_text = self._extract_cell_text(cell)
                        if cell_text:
                            cell_texts.append(cell_text)

                    if not cell_texts:
                        continue

                    row_text = " | ".join(cell_texts).strip()
                    if not row_text:
                        continue

                    row_counter += 1
                    total_extracted_text += len(row_text)
                    unit_index += 1

                    if current_heading != "General":
                        location = f"Section: {current_heading}, Table {table_counter}, Row {row_counter}"
                    else:
                        location = f"Table {table_counter}, Row {row_counter}"

                    table_unit: DocumentUnit = {
                        "source": path.name,
                        "text": row_text,
                        "location": location,
                        "doc_type": "docx",
                        "unit_index": unit_index,
                        "document_hash": document_hash,
                        "element_type": "table_row",
                        "table_index": table_counter,
                        "row_index": row_counter,
                    }
                    if current_heading != "General":
                        table_unit["section"] = current_heading

                    units.append(table_unit)

        if not units or total_extracted_text == 0:
            raise ValueError("The DOCX document contains no readable text.")

        return units

    def _check_heading(self, p_elem) -> tuple[bool, str]:
        """Check if paragraph has a Heading or Title style."""
        ppr = p_elem.find(W_PPR)
        if ppr is not None:
            pstyle = ppr.find(W_PSTYLE)
            if pstyle is not None:
                style_val = pstyle.attrib.get(W_VAL, pstyle.attrib.get("val", ""))
                if any(h in style_val.lower() for h in ("heading", "title")):
                    text = self._extract_paragraph_text(p_elem)
                    return True, text
        return False, ""

    def _extract_paragraph_text(self, p_elem) -> str:
        """Extract text from all text runs in a paragraph."""
        parts = []
        for elem in p_elem.iter(W_T):
            if elem.text:
                parts.append(elem.text)
        return "".join(parts).strip()

    def _extract_cell_text(self, cell_elem) -> str:
        """Extract text from paragraphs within a table cell."""
        paragraphs = []
        for p in cell_elem.findall(W_P):
            text = self._extract_paragraph_text(p)
            if text:
                paragraphs.append(text)
        return " ".join(paragraphs).strip()
