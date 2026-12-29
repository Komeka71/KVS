from pathlib import Path
import pytest
from nebula.pipeline import process_file

def test_missing_file():
    with pytest.raises(FileNotFoundError):
        process_file(Path("does-not-exist.jpeg"))

def test_unsupported_extension(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("hello")
    with pytest.raises(ValueError, match="Unsupported"):
        process_file(path)

def test_empty_image(tmp_path):
    path = tmp_path / "empty.jpeg"
    path.write_bytes(b"")
    with pytest.raises(ValueError):
        process_file(path)

def test_corrupted_pdf(tmp_path):
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"not a pdf")
    with pytest.raises(ValueError):
        process_file(path)
