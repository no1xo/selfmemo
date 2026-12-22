from __future__ import annotations
import io
import importlib.util
import shutil
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from selfmemo.document_ingestion import extract_document, MAX_FILE_BYTES
from selfmemo.web_console import ConsoleState

def _pdf_bytes(text: str | None = None) -> bytes:
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    if text:
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        resources = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): writer._add_object(font),
            }),
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
        page[NameObject("/Resources")] = resources
        page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class DocumentIngestionTests(unittest.TestCase):
    def test_plain_text_and_source_digest(self):
        result = extract_document("notes.txt", b"Turkish RAG document\nwith two lines")
        self.assertIn("Turkish RAG document", result.text)
        self.assertEqual(result.metadata["source_name"], "notes.txt")
        self.assertEqual(result.metadata["extraction_method"], "plain_text")
        self.assertEqual(len(result.metadata["source_sha256"]), 64)

    def test_html_omits_script_and_style(self):
        result = extract_document("page.html", b"<style>hidden-style</style><h1>Visible title</h1><script>secret</script><p>Visible body</p>")
        self.assertIn("Visible title", result.text)
        self.assertIn("Visible body", result.text)
        self.assertNotIn("hidden-style", result.text)
        self.assertNotIn("secret", result.text)

    def test_csv_extraction(self):
        result = extract_document("data.csv", b"name,value\nalpha,1\nbeta,2")
        self.assertIn("alpha | 1", result.text)

    def test_rejects_unsupported_empty_and_oversized_files(self):
        with self.assertRaisesRegex(ValueError, "unsupported file type"):
            extract_document("archive.exe", b"data")
        with self.assertRaisesRegex(ValueError, "empty"):
            extract_document("empty.txt", b"")
        with self.assertRaisesRegex(ValueError, "25 MiB"):
            extract_document("large.txt", b"x" * (MAX_FILE_BYTES + 1))

    @unittest.skipUnless(importlib.util.find_spec("pypdf"), "pypdf extra is not installed")
    def test_pdf_native_text_has_page_provenance(self):
        payload = _pdf_bytes("Selfmemo native PDF text extraction is available.")
        result = extract_document("spec.pdf", payload, ocr_enabled=False)
        self.assertIn("[Page 1]", result.text)
        self.assertIn("native PDF text extraction", result.text)
        self.assertEqual(result.metadata["page_count"], 1)

    @unittest.skipUnless(importlib.util.find_spec("pypdf") and importlib.util.find_spec("pypdfium2") and importlib.util.find_spec("PIL"), "PDF/OCR extras are not installed")
    def test_scanned_pdf_routes_page_to_ocr(self):
        payload = _pdf_bytes()
        with patch("selfmemo.document_ingestion._ocr_image", return_value="Recognized Turkish text"):
            result = extract_document("scan.pdf", payload, ocr_enabled=True)
        self.assertIn("Recognized Turkish text", result.text)
        self.assertEqual(result.metadata["ocr_pages"], [1])
        self.assertEqual(result.metadata["extraction_method"], "ocr")

    @unittest.skipUnless(importlib.util.find_spec("docx"), "python-docx extra is not installed")
    def test_docx_paragraphs_and_tables(self):
        from docx import Document
        doc = Document()
        doc.add_paragraph("Project specification paragraph")
        table = doc.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "field"
        table.cell(0, 1).text = "value"
        buffer = io.BytesIO()
        doc.save(buffer)
        result = extract_document("spec.docx", buffer.getvalue())
        self.assertIn("Project specification paragraph", result.text)
        self.assertIn("field | value", result.text)

    @unittest.skipUnless(importlib.util.find_spec("pytesseract") and shutil.which("tesseract"), "Tesseract OCR runtime is not installed")
    def test_tesseract_turkish_and_english_language_packs_are_available(self):
        import pytesseract
        languages = set(pytesseract.get_languages(config=""))
        self.assertTrue({"tur", "eng"}.issubset(languages), languages)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow extra is not installed")
    def test_image_ocr(self):
        from PIL import Image
        buffer = io.BytesIO()
        Image.new("RGB", (20, 20), "white").save(buffer, format="PNG")
        with patch("selfmemo.document_ingestion._ocr_image", return_value="image text"):
            result = extract_document("scan.png", buffer.getvalue())
        self.assertEqual(result.text, "image text")
        self.assertEqual(result.metadata["ocr_pages"], [1])

class RAGWorkspaceTests(unittest.TestCase):
    def test_text_and_file_ingestion_are_listed(self):
        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(directory)
            try:
                state.add_rag_text("Operator note", "A durable text note for RAG.")
                state.add_rag_file("manual.txt", b"An uploaded local document.")
                documents = state.list_rag_documents()
                self.assertEqual(len(documents), 2)
                self.assertEqual(documents[0]["metadata"]["source_type"], "uploaded_file")
                self.assertEqual(documents[1]["metadata"]["source_type"], "operator_text")
                self.assertTrue(all(item["chunk_count"] >= 1 for item in documents))
                stored_file = Path(directory) / documents[0]["metadata"]["stored_file"]
                self.assertTrue(stored_file.is_file())
                state.dispatch("rag.delete_document", {"document_id": documents[0]["id"]})
                self.assertFalse(stored_file.exists())
            finally:
                state.close()

    def test_delete_after_restart_removes_vectors_from_prior_embedding_spaces(self):
        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(directory)
            key, provider = state._register_fixture_embedding("delete-test", 64)
            state._activate_embedding_provider(key, provider)
            added = state.add_rag_file("persistent.txt", b"Persistent source content for vector cleanup.")
            document_id = added["report"].document_id
            state.close()

            reopened = ConsoleState(directory)
            try:
                deleted = reopened.dispatch("rag.delete_document", {"document_id": document_id})
                self.assertTrue(deleted["deleted"])
                query_vector = provider.embed(["persistent source content"])[0]
                remaining = reopened.vector_store.search_vectors(
                    query_vector, space=provider.space, limit=10,
                )
                self.assertFalse(any(item.document_id == document_id for item in remaining))
            finally:
                reopened.close()

    def test_loopback_http_upload_and_document_listing(self):
        import json
        from http.client import HTTPConnection
        from threading import Thread
        from selfmemo.web_console import _Server

        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(directory)
            server = _Server(("127.0.0.1", 0), state)
            server.timeout = 3
            port = server.server_port

            def exchange(method, path, body=None, content_type=None):
                responses = []
                def client():
                    connection = HTTPConnection("127.0.0.1", port, timeout=3)
                    headers = {"Host": f"127.0.0.1:{port}"}
                    if content_type:
                        headers["Content-Type"] = content_type
                    connection.request(method, path, body=body, headers=headers)
                    response = connection.getresponse()
                    raw = response.read()
                    responses.append((response.status, json.loads(raw) if raw else {}))
                    connection.close()
                worker = Thread(target=client)
                worker.start()
                server.handle_request()
                worker.join(timeout=3)
                self.assertFalse(worker.is_alive())
                self.assertEqual(len(responses), 1)
                return responses[0]

            try:
                boundary = "selfmemo-test-boundary"
                body = (
                    f"--{boundary}\r\n"
                    'Content-Disposition: form-data; name="ocr_enabled"\r\n\r\n'
                    "false\r\n"
                    f"--{boundary}\r\n"
                    'Content-Disposition: form-data; name="ocr_languages"\r\n\r\n'
                    "tur+eng\r\n"
                    f"--{boundary}\r\n"
                    'Content-Disposition: form-data; name="file"; filename="api-note.txt"\r\n'
                    "Content-Type: text/plain\r\n\r\n"
                    "Multipart upload reaches local RAG ingestion.\r\n"
                    f"--{boundary}--\r\n"
                ).encode()
                status, uploaded = exchange(
                    "POST", "/api/rag/upload", body,
                    f"multipart/form-data; boundary={boundary}",
                )
                self.assertEqual(status, 200, uploaded)
                self.assertEqual(uploaded["result"]["metadata"]["source_name"], "api-note.txt")
                status, listing = exchange("GET", "/api/rag/documents")
                self.assertEqual(status, 200)
                self.assertEqual(len(listing["documents"]), 1)
                self.assertEqual(listing["documents"][0]["metadata"]["source_type"], "uploaded_file")
            finally:
                server.server_close()
                state.close()

    def test_sample_vector_database_seeds_real_sqlite_vectors(self):
        with tempfile.TemporaryDirectory() as directory:
            state = ConsoleState(directory)
            try:
                key, provider = state._register_fixture_embedding("seed-test", 64)
                state._activate_embedding_provider(key, provider)
                result = state.seed_sample_vector_database()
                self.assertEqual(result["seeded"], 5)
                self.assertEqual(result["vectorized"], 5)
                self.assertTrue(result["vector_database"].endswith("vectors.sqlite3"))
                self.assertEqual(len(state.list_rag_documents()), 5)
                self.assertTrue(state.rag.search_semantic("Türkçe semantik arama"))
            finally:
                state.close()

if __name__ == "__main__":
    unittest.main()
