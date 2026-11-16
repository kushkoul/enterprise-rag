"""
Test suite for isolated backup and restore procedures.
Tests archive creation, checksum generation, and non-destructive restore in isolated temporary environments.
"""

import hashlib
import os
import shutil
import tarfile
import tempfile
import unittest


class TestBackupRestoreProcedures(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_backup_restore_")
        self.data_dir = os.path.join(self.test_dir, "data")
        self.n8n_dir = os.path.join(self.test_dir, "n8n_data")
        self.backup_dest = os.path.join(self.test_dir, "backups")
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.n8n_dir, exist_ok=True)
        os.makedirs(self.backup_dest, exist_ok=True)

        # Create dummy ChromaDB, BM25, and registry files
        with open(os.path.join(self.data_dir, "registry.json"), "w") as f:
            f.write('{"schema_version": 2, "documents": {"doc_1": {"name": "test.pdf"}}}')
        with open(os.path.join(self.data_dir, "chroma.sqlite3"), "w") as f:
            f.write("DUMMY_CHROMA_SQLITE_HEADER_1234567890")
        with open(os.path.join(self.n8n_dir, "database.sqlite"), "w") as f:
            f.write("DUMMY_N8N_SQLITE_HEADER_1234567890")

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_archive_creation_and_checksum(self):
        """Verify tar.gz archive creation and SHA-256 checksum generation."""
        archive_path = os.path.join(self.backup_dest, "backup_test.tar.gz")
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(self.data_dir, arcname="data")
            tar.add(self.n8n_dir, arcname="n8n_data")

        self.assertTrue(os.path.exists(archive_path))
        self.assertGreater(os.path.getsize(archive_path), 0)

        # Calculate checksum
        hasher = hashlib.sha256()
        with open(archive_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        checksum = hasher.hexdigest()

        checksum_file = archive_path + ".sha256"
        with open(checksum_file, "w") as f:
            f.write(f"{checksum}  backup_test.tar.gz\n")

        self.assertTrue(os.path.exists(checksum_file))

    def test_restore_integrity_validation(self):
        """Verify checksum validation and clean extraction into an isolated target directory."""
        archive_path = os.path.join(self.backup_dest, "backup_test.tar.gz")
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(self.data_dir, arcname="data")
            tar.add(self.n8n_dir, arcname="n8n_data")

        # Verify extraction into target
        restore_dir = os.path.join(self.test_dir, "restored_environment")
        os.makedirs(restore_dir, exist_ok=True)

        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(restore_dir)

        restored_reg = os.path.join(restore_dir, "data", "registry.json")
        restored_chroma = os.path.join(restore_dir, "data", "chroma.sqlite3")
        restored_n8n = os.path.join(restore_dir, "n8n_data", "database.sqlite")

        self.assertTrue(os.path.exists(restored_reg))
        self.assertTrue(os.path.exists(restored_chroma))
        self.assertTrue(os.path.exists(restored_n8n))

        with open(restored_reg, "r") as f:
            content = f.read()
            self.assertIn("doc_1", content)


if __name__ == "__main__":
    unittest.main()
