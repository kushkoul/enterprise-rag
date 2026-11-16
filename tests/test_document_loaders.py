import hashlib
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

import pymupdf

from app.ingestion.loaders import (
    BaseDocumentLoader,
    DocxLoader,
    DocumentUnit,
    PDFLoader,
    TextLoader,
    compute_sha256,
    get_loader,
    get_supported_extensions,
)


def create_minimal_docx_bytes(body_xml_inner: str) -> bytes:
    """Helper to build a valid OpenXML DOCX byte stream in-memory."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '</Relationships>'
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{body_xml_inner}</w:body>'
        '</w:document>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


class TestPDFLoader(unittest.TestCase):
    """Tests for PDFLoader wrapping PyMuPDF."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        self.loader = PDFLoader()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_valid_pdf_extraction(self):
        pdf_file = self.temp_path / "sample.pdf"
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((50, 72), "Section 1: Annual leave entitlement is 21 working days per calendar year.")
        p2 = doc.new_page()
        p2.insert_text((50, 72), "Section 2: Maternity leave entitlement is 26 weeks for eligible staff.")
        doc.save(str(pdf_file))
        doc.close()

        units = self.loader.load(pdf_file)
        self.assertEqual(len(units), 2)

        # Page 1 validation
        self.assertEqual(units[0]["page_number"], 1)
        self.assertEqual(units[0]["location"], "Page 1")
        self.assertEqual(units[0]["doc_type"], "pdf")
        self.assertEqual(units[0]["unit_index"], 1)
        self.assertIn("Annual leave entitlement", units[0]["text"])

        # Page 2 validation
        self.assertEqual(units[1]["page_number"], 2)
        self.assertEqual(units[1]["location"], "Page 2")
        self.assertEqual(units[1]["unit_index"], 2)
        self.assertIn("Maternity leave entitlement", units[1]["text"])

        # SHA256 consistency
        expected_hash = hashlib.sha256(pdf_file.read_bytes()).hexdigest()
        self.assertEqual(units[0]["document_hash"], expected_hash)
        self.assertEqual(units[1]["document_hash"], expected_hash)

    def test_scanned_image_only_pdf_rejection(self):
        empty_pdf = self.temp_path / "scanned.pdf"
        doc = pymupdf.open()
        doc.new_page()  # Page with 0 text
        doc.save(str(empty_pdf))
        doc.close()

        with self.assertRaises(ValueError) as ctx:
            self.loader.load(empty_pdf)
        self.assertIn("scanned or image-only", str(ctx.exception).lower())

    def test_corrupt_pdf_rejection(self):
        corrupt_file = self.temp_path / "corrupt.pdf"
        corrupt_file.write_bytes(b"%PDF-1.4\nCorrupted binary junk \x00\xff")

        with self.assertRaises(ValueError) as ctx:
            self.loader.load(corrupt_file)
        self.assertIn("failed to parse pdf", str(ctx.exception).lower())

    def test_empty_pdf_rejection(self):
        empty_file = self.temp_path / "empty.pdf"
        empty_file.write_bytes(b"")

        with self.assertRaises(ValueError) as ctx:
            self.loader.load(empty_file)
        self.assertIn("empty", str(ctx.exception).lower())


class TestDocxLoader(unittest.TestCase):
    """Tests for DocxLoader security and extraction."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        self.loader = DocxLoader()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_valid_docx_paragraphs_and_headings(self):
        body_xml = (
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Leave Entitlement</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Full-time staff receive 21 days paid annual leave per year.</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Unused leave may be carried forward up to 10 days.</w:t></w:r></w:p>'
        )
        docx_file = self.temp_path / "policy.docx"
        docx_file.write_bytes(create_minimal_docx_bytes(body_xml))

        units = self.loader.load(docx_file)
        self.assertEqual(len(units), 3)

        # Unit 1: Heading
        self.assertEqual(units[0]["element_type"], "heading")
        self.assertEqual(units[0]["location"], "Heading: Leave Entitlement")
        self.assertEqual(units[0]["text"], "Leave Entitlement")
        self.assertEqual(units[0]["unit_index"], 1)

        # Unit 2: Paragraph 1
        self.assertEqual(units[1]["element_type"], "paragraph")
        self.assertEqual(units[1]["location"], "Section: Leave Entitlement, Para 1")
        self.assertEqual(units[1]["section"], "Leave Entitlement")
        self.assertEqual(units[1]["unit_index"], 2)

        # Unit 3: Paragraph 2
        self.assertEqual(units[2]["element_type"], "paragraph")
        self.assertEqual(units[2]["location"], "Section: Leave Entitlement, Para 2")
        self.assertEqual(units[2]["unit_index"], 3)

    def test_docx_table_extraction(self):
        body_xml = (
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Salary Bands</w:t></w:r></w:p>'
            '<w:tbl>'
            '  <w:tr>'
            '    <w:tc><w:p><w:r><w:t>Role</w:t></w:r></w:p></w:tc>'
            '    <w:tc><w:p><w:r><w:t>Base</w:t></w:r></w:p></w:tc>'
            '  </w:tr>'
            '  <w:tr>'
            '    <w:tc><w:p><w:r><w:t>Engineer</w:t></w:r></w:p></w:tc>'
            '    <w:tc><w:p><w:r><w:t>$120,000</w:t></w:r></w:p></w:tc>'
            '  </w:tr>'
            '</w:tbl>'
        )
        docx_file = self.temp_path / "compensation.docx"
        docx_file.write_bytes(create_minimal_docx_bytes(body_xml))

        units = self.loader.load(docx_file)
        self.assertEqual(len(units), 3)  # 1 heading + 2 table rows

        # Heading
        self.assertEqual(units[0]["location"], "Heading: Salary Bands")

        # Table Row 1
        self.assertEqual(units[1]["element_type"], "table_row")
        self.assertEqual(units[1]["location"], "Section: Salary Bands, Table 1, Row 1")
        self.assertEqual(units[1]["table_index"], 1)
        self.assertEqual(units[1]["row_index"], 1)
        self.assertEqual(units[1]["text"], "Role | Base")

        # Table Row 2
        self.assertEqual(units[2]["element_type"], "table_row")
        self.assertEqual(units[2]["location"], "Section: Salary Bands, Table 1, Row 2")
        self.assertEqual(units[2]["table_index"], 1)
        self.assertEqual(units[2]["row_index"], 2)
        self.assertEqual(units[2]["text"], "Engineer | $120,000")

    def test_docx_repeated_headings_produce_distinct_indices(self):
        body_xml = (
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Overview</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>First section content.</w:t></w:r></w:p>'
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Overview</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Second section content.</w:t></w:r></w:p>'
        )
        docx_file = self.temp_path / "repeated.docx"
        docx_file.write_bytes(create_minimal_docx_bytes(body_xml))

        units = self.loader.load(docx_file)
        self.assertEqual(len(units), 4)

        # Confirm strictly increasing, non-colliding unit indices
        indices = [u["unit_index"] for u in units]
        self.assertEqual(indices, [1, 2, 3, 4])

    def test_docx_malformed_zip_rejection(self):
        malformed_file = self.temp_path / "bad.docx"
        malformed_file.write_bytes(b"PK\x03\x04not-a-real-zip-archive-corrupt-data")

        with self.assertRaises(ValueError) as ctx:
            self.loader.load(malformed_file)
        self.assertIn("malformed or corrupt", str(ctx.exception).lower())

    def test_docx_missing_required_package_parts(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("[Content_Types].xml", "<Types/>")
            # Missing _rels/.rels and word/document.xml
        bad_pkg = self.temp_path / "missing_parts.docx"
        bad_pkg.write_bytes(buf.getvalue())

        with self.assertRaises(ValueError) as ctx:
            self.loader.load(bad_pkg)
        self.assertIn("missing required structural part", str(ctx.exception).lower())

    def test_docx_zip_entry_count_limit(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("[Content_Types].xml", "<Types/>")
            z.writestr("_rels/.rels", "<Rels/>")
            z.writestr("word/document.xml", "<Doc/>")
            for i in range(1005):
                z.writestr(f"word/media/image_{i}.png", b"x")
        bomb_file = self.temp_path / "entry_bomb.docx"
        bomb_file.write_bytes(buf.getvalue())

        with self.assertRaises(ValueError) as ctx:
            self.loader.load(bomb_file)
        self.assertIn("exceeding limit of 1000", str(ctx.exception).lower())

    def test_docx_uncompressed_size_limit(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", "<Types/>")
            z.writestr("_rels/.rels", "<Rels/>")
            # Write a single entry that exceeds 50 MB uncompressed (52 MB of zeros compresses to ~52 KB)
            z.writestr("word/document.xml", b"0" * (52 * 1024 * 1024))
        size_bomb = self.temp_path / "size_bomb.docx"
        size_bomb.write_bytes(buf.getvalue())

        with self.assertRaises(ValueError) as ctx:
            self.loader.load(size_bomb)
        self.assertTrue(
            "uncompressed size exceeds safety ceiling" in str(ctx.exception).lower()
            or "excessive compression ratio" in str(ctx.exception).lower()
        )

    def test_docx_prohibited_dtd_and_entity_rejection(self):
        body_with_dtd = (
            '<!DOCTYPE w:document [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<w:p><w:r><w:t>&xxe;</w:t></w:r></w:p>'
        )
        xxe_file = self.temp_path / "xxe.docx"
        xxe_file.write_bytes(create_minimal_docx_bytes(body_with_dtd))

        with self.assertRaises(ValueError) as ctx:
            self.loader.load(xxe_file)
        self.assertIn("prohibited xml dtd or entity declarations", str(ctx.exception).lower())

    def test_docx_encrypted_rejection(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("[Content_Types].xml", "<Types/>")
            z.writestr("_rels/.rels", "<Rels/>")
            z.writestr("word/document.xml", "<Doc/>")
        data = bytearray(buf.getvalue())
        # Set encryption bit flag_bits & 0x1 in central directory header (offset 8 in PK\x01\x02)
        idx_cd = data.find(b"PK\x01\x02")
        data[idx_cd + 8] |= 0x01

        enc_file = self.temp_path / "encrypted.docx"
        enc_file.write_bytes(bytes(data))

        with self.assertRaises(ValueError) as ctx:
            self.loader.load(enc_file)
        self.assertIn("password-protected or encrypted", str(ctx.exception).lower())


class TestTextLoader(unittest.TestCase):
    """Tests for TextLoader encoding, line numbers, and binary defense."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        self.loader = TextLoader()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_utf8_txt_extraction(self):
        txt_file = self.temp_path / "notes.txt"
        content = (
            "Line 1: Server Configuration\n"
            "Line 2: Host: 127.0.0.1\n"
            "\n"
            "Line 4: Port: 8000\n"
            "Line 5: Timeout: 120s\n"
        )
        txt_file.write_text(content, encoding="utf-8")

        units = self.loader.load(txt_file)
        self.assertEqual(len(units), 2)

        # Block 1
        self.assertEqual(units[0]["location"], "Lines 1-2")
        self.assertEqual(units[0]["line_start"], 1)
        self.assertEqual(units[0]["line_end"], 2)
        self.assertEqual(units[0]["unit_index"], 1)
        self.assertIn("Server Configuration", units[0]["text"])

        # Block 2
        self.assertEqual(units[1]["location"], "Lines 4-5")
        self.assertEqual(units[1]["line_start"], 4)
        self.assertEqual(units[1]["line_end"], 5)
        self.assertEqual(units[1]["unit_index"], 2)
        self.assertIn("Port: 8000", units[1]["text"])

    def test_utf8_bom_extraction(self):
        txt_file = self.temp_path / "bom.txt"
        content = "First line with BOM\nSecond line after BOM"
        txt_file.write_text(content, encoding="utf-8-sig")

        units = self.loader.load(txt_file)
        self.assertEqual(len(units), 1)
        self.assertEqual(units[0]["location"], "Lines 1-2")
        self.assertFalse(units[0]["text"].startswith("\ufeff"))  # BOM stripped cleanly
        self.assertIn("First line with BOM", units[0]["text"])

    def test_windows1252_fallback_extraction(self):
        txt_file = self.temp_path / "cp1252.txt"
        # 0x93 and 0x94 are CP1252 smart quotes (invalid in strict UTF-8)
        raw_cp1252 = b"Policy with \x93smart quotes\x94 and an em-dash \x97 confirmed."
        txt_file.write_bytes(raw_cp1252)

        units = self.loader.load(txt_file)
        self.assertEqual(len(units), 1)
        self.assertIn("smart quotes", units[0]["text"])

    def test_short_legitimate_text_accepted(self):
        txt_file = self.temp_path / "short.txt"
        txt_file.write_text("Office open.", encoding="utf-8")  # 12 characters (< 20)

        units = self.loader.load(txt_file)
        self.assertEqual(len(units), 1)
        self.assertEqual(units[0]["text"], "Office open.")
        self.assertEqual(units[0]["location"], "Line 1")

    def test_empty_and_whitespace_only_rejection(self):
        # 0 bytes
        empty_file = self.temp_path / "empty.txt"
        empty_file.write_bytes(b"")
        with self.assertRaises(ValueError) as ctx:
            self.loader.load(empty_file)
        self.assertIn("empty", str(ctx.exception).lower())

        # Whitespace only
        ws_file = self.temp_path / "ws.txt"
        ws_file.write_text("   \n\t  \r\n   ", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            self.loader.load(ws_file)
        self.assertIn("whitespace", str(ctx.exception).lower())

    def test_nul_byte_rejection(self):
        nul_file = self.temp_path / "binary.txt"
        nul_file.write_bytes(b"Valid text prefix \x00 corrupted binary")

        with self.assertRaises(ValueError) as ctx:
            self.loader.load(nul_file)
        self.assertIn("null bytes", str(ctx.exception).lower())

    def test_control_character_boundary(self):
        # 1,000 bytes with 5 control chars (ratio = 0.005 <= 0.005 and count <= 5) -> Accept
        valid_bytes = b"A" * 995 + b"\x01\x02\x03\x04\x05"
        f1 = self.temp_path / "valid_ctrl.txt"
        f1.write_bytes(valid_bytes)
        units = self.loader.load(f1)
        self.assertEqual(len(units), 1)

        # 1,000 bytes with 6 control chars (count > 5) -> Reject
        invalid_bytes = b"A" * 994 + b"\x01\x02\x03\x04\x05\x06"
        f2 = self.temp_path / "invalid_ctrl_count.txt"
        f2.write_bytes(invalid_bytes)
        with self.assertRaises(ValueError) as ctx:
            self.loader.load(f2)
        self.assertIn("control characters", str(ctx.exception).lower())

        # 100 bytes with 1 control char (ratio = 0.01 > 0.005) -> Reject
        high_ratio_bytes = b"A" * 99 + b"\x01"
        f3 = self.temp_path / "invalid_ctrl_ratio.txt"
        f3.write_bytes(high_ratio_bytes)
        with self.assertRaises(ValueError) as ctx:
            self.loader.load(f3)
        self.assertIn("control characters", str(ctx.exception).lower())


class TestLoaderFactory(unittest.TestCase):
    """Tests for get_loader factory function."""

    def test_factory_supported_formats(self):
        self.assertIsInstance(get_loader("doc.pdf"), PDFLoader)
        self.assertIsInstance(get_loader(Path("doc.docx")), DocxLoader)
        self.assertIsInstance(get_loader("doc.txt"), TextLoader)
        self.assertIsInstance(get_loader("DOC.PDF"), PDFLoader)  # Case insensitive

    def test_factory_unsupported_formats(self):
        for unsupported in ("table.xlsx", "data.csv", "image.png", "archive.zip"):
            with self.assertRaises(ValueError) as ctx:
                get_loader(unsupported)
            self.assertIn("unsupported file format", str(ctx.exception).lower())

    def test_factory_no_extension(self):
        with self.assertRaises(ValueError) as ctx:
            get_loader("filename_without_extension")
        self.assertIn("no file extension", str(ctx.exception).lower())

    def test_supported_extensions_tuple(self):
        exts = get_supported_extensions()
        self.assertEqual(exts, (".docx", ".pdf", ".txt"))


if __name__ == "__main__":
    unittest.main()
