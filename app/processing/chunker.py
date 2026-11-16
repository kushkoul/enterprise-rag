from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    pages: list[dict[str, Any]],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[dict[str, Any]]:
    """
    Split extracted document units (pages, paragraphs, table rows, line blocks)
    into smaller chunks.

    Maintains 100% backward-compatible chunk IDs for PDF:
      {document_name}_page_{page_number}_chunk_{chunk_index}

    Applies deterministic, content-fingerprinted IDs for DOCX:
      {document_name}_docx_{document_hash}_u{unit_index}_chunk_{chunk_index}

    Applies deterministic, content-fingerprinted IDs for TXT:
      {document_name}_txt_{document_hash}_u{unit_index}_chunk_{chunk_index}
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )

    chunks: list[dict[str, Any]] = []

    for unit in pages:
        unit_text = unit.get("text", "").strip()

        if not unit_text:
            continue

        source = unit["source"]
        document_name = Path(source).stem

        # Determine doc_type (default to PDF for legacy callers)
        doc_type = unit.get("doc_type")
        if not doc_type:
            ext = Path(source).suffix.lower().lstrip(".")
            doc_type = ext if ext in ("pdf", "docx", "txt") else "pdf"

        unit_chunks = splitter.split_text(unit_text)

        for chunk_index, chunk_text in enumerate(unit_chunks, start=1):
            # --------------------------------------------------
            # Deterministic Chunk ID Generation
            # --------------------------------------------------
            doc_id = unit.get("document_id")
            doc_tag = f"_{doc_id}" if doc_id else ""
            version_number = unit.get("version_number", 1)
            v_prefix = f"_v{version_number}" if version_number and version_number > 1 else ""

            if doc_type == "pdf":
                # Preserve existing PDF chunk IDs exactly for legacy unversioned callers (doc_id is None)
                page_num = unit.get("page_number", 1)
                chunk_id = f"{document_name}{doc_tag}{v_prefix}_page_{page_num}_chunk_{chunk_index}"
            elif doc_type == "docx":
                doc_hash = unit.get("document_hash", "nohash")
                unit_idx = unit.get("unit_index", 1)
                chunk_id = f"{document_name}{doc_tag}{v_prefix}_docx_{doc_hash}_u{unit_idx}_chunk_{chunk_index}"
            elif doc_type == "txt":
                doc_hash = unit.get("document_hash", "nohash")
                unit_idx = unit.get("unit_index", 1)
                chunk_id = f"{document_name}{doc_tag}{v_prefix}_txt_{doc_hash}_u{unit_idx}_chunk_{chunk_index}"
            else:
                page_num = unit.get("page_number", 1)
                chunk_id = f"{document_name}{doc_tag}{v_prefix}_page_{page_num}_chunk_{chunk_index}"

            chunk_data: dict[str, Any] = {
                "chunk_id": chunk_id,
                "source": source,
                "text": chunk_text,
                "doc_type": doc_type,
            }

            # Propagate versioning fields
            if "document_id" in unit and unit["document_id"] is not None:
                chunk_data["document_id"] = unit["document_id"]
            if "version_id" in unit and unit["version_id"] is not None:
                chunk_data["version_id"] = unit["version_id"]
            if "version_number" in unit and unit["version_number"] is not None:
                chunk_data["version_number"] = unit["version_number"]
            if "is_current" in unit and unit["is_current"] is not None:
                chunk_data["is_current"] = unit["is_current"]
            if "status" in unit and unit["status"] is not None:
                chunk_data["status"] = unit["status"]

            # Propagate tenant and authorization fields
            if "tenant_id" in unit and unit["tenant_id"] is not None:
                chunk_data["tenant_id"] = str(unit["tenant_id"])
            if "owner_id" in unit and unit["owner_id"] is not None:
                chunk_data["owner_id"] = str(unit["owner_id"])
            if "is_tenant_wide" in unit and unit["is_tenant_wide"] is not None:
                chunk_data["is_tenant_wide"] = bool(unit["is_tenant_wide"])

            # Propagate location
            if "location" in unit and unit["location"]:
                chunk_data["location"] = unit["location"]
            elif "page_number" in unit and unit["page_number"] is not None and unit["page_number"] > 0:
                chunk_data["location"] = f"Page {unit['page_number']}"

            # Preserve page_number for PDF
            if unit.get("page_number") is not None and unit["page_number"] > 0:
                chunk_data["page_number"] = unit["page_number"]

            # Propagate document_hash
            if "document_hash" in unit and unit["document_hash"]:
                chunk_data["document_hash"] = unit["document_hash"]

            # Propagate unit_index
            if "unit_index" in unit and unit["unit_index"] is not None:
                chunk_data["unit_index"] = unit["unit_index"]

            # Optional format-specific and extraction fields
            for key in (
                "section",
                "element_type",
                "table_index",
                "row_index",
                "line_start",
                "line_end",
                "extraction_method",
                "is_ocr",
                "ocr_confidence",
            ):
                if unit.get(key) is not None:
                    chunk_data[key] = unit[key]

            chunks.append(chunk_data)

    return chunks
