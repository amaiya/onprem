"""Mocked unit tests for onprem.ingest (no models, no network, no Elasticsearch)."""

import os

import pytest
from langchain_core.documents import Document

from onprem.ingest import base, helpers
from onprem.ingest import (chunk_documents, load_documents, load_single_document,
                           load_spreadsheet_documents, load_web_document, process_folder)

pymupdf = pytest.importorskip("pymupdf")


# ---------------------------------------------------------------------------
# Sample-file fixtures (tiny files generated on the fly)
# ---------------------------------------------------------------------------

def make_pdf(path, pages):
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf.save(str(path))
    pdf.close()
    return str(path)


@pytest.fixture
def pdf_file(tmp_path):
    return make_pdf(tmp_path / "doc.pdf", ["First page about apples and oranges.",
                                           "Second page about bananas and grapes."])


@pytest.fixture
def text_file(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("Plain text content for testing.")
    return str(f)


@pytest.fixture
def mock_ocr(monkeypatch):
    """Replace the Tesseract OCR loader so tests never shell out to tesseract."""
    calls = []

    class FakeOCRLoader:
        def __init__(self, file_path, **kwargs):
            self.file_path = file_path
            calls.append(file_path)

        def load(self):
            return [Document(page_content="OCR extracted text", metadata={"page": 0})]

    monkeypatch.setitem(base.LOADER_MAPPING, base.PDFOCR, (FakeOCRLoader, {}))
    return calls


# ---------------------------------------------------------------------------
# load_single_document: loaders by file type
# ---------------------------------------------------------------------------

class TestLoaders:
    def test_txt(self, text_file):
        docs = load_single_document(text_file)
        assert len(docs) == 1
        assert docs[0].page_content == "Plain text content for testing."
        assert docs[0].metadata["extension"] == "txt"

    def test_txt_non_utf8_is_autodetected(self, tmp_path):
        f = tmp_path / "latin.txt"
        f.write_bytes("café crème brûlée".encode("latin-1"))
        assert "caf" in load_single_document(str(f))[0].page_content

    def test_markdown_kept_raw(self, tmp_path):
        f = tmp_path / "doc.md"
        f.write_text("# Title\n\n* item")
        assert load_single_document(str(f))[0].page_content == "# Title\n\n* item"

    def test_html_strips_scripts_and_tags(self, tmp_path):
        f = tmp_path / "page.html"
        f.write_text("<html><script>evil()</script><body><p>Hello</p><p>World</p></body></html>")
        assert load_single_document(str(f))[0].page_content == "Hello\nWorld"

    def test_csv_one_doc_per_row(self, tmp_path):
        f = tmp_path / "people.csv"
        f.write_text("name,age\nAda,36\nBob,40\n")
        docs = load_single_document(str(f))
        assert [d.page_content for d in docs] == ["name: Ada\nage: 36", "name: Bob\nage: 40"]

    def test_docx_paragraphs_and_tables(self, tmp_path):
        docx = pytest.importorskip("docx")
        d = docx.Document()
        d.add_paragraph("A paragraph.")
        table = d.add_table(rows=1, cols=2)
        table.cell(0, 0).text, table.cell(0, 1).text = "c1", "c2"
        d.save(str(tmp_path / "doc.docx"))
        assert load_single_document(str(tmp_path / "doc.docx"))[0].page_content == "A paragraph.\nc1\tc2"

    def test_pptx_slide_text(self, tmp_path):
        pptx = pytest.importorskip("pptx")
        prs = pptx.Presentation()
        prs.slides.add_slide(prs.slide_layouts[1]).shapes.title.text = "Slide title"
        prs.save(str(tmp_path / "deck.pptx"))
        assert "Slide title" in load_single_document(str(tmp_path / "deck.pptx"))[0].page_content

    def test_xlsx_one_doc_per_sheet(self, tmp_path):
        openpyxl = pytest.importorskip("openpyxl")
        wb = openpyxl.Workbook()
        wb.active.append(["a", "b"])
        wb.active.append([1, None])
        wb.create_sheet("Second").append(["x"])
        wb.save(str(tmp_path / "book.xlsx"))
        docs = load_single_document(str(tmp_path / "book.xlsx"))
        assert [d.page_content for d in docs] == ["a\tb\n1\t", "x"]

    def test_pdf_one_doc_per_page(self, pdf_file):
        docs = load_single_document(pdf_file)
        assert len(docs) == 2
        assert "apples" in docs[0].page_content and "bananas" in docs[1].page_content
        assert [d.metadata["page"] for d in docs] == [0, 1]
        assert docs[0].metadata["ocr"] is False

    def test_unsupported_extension_returns_none(self, tmp_path):
        f = tmp_path / "data.xyz"
        f.write_text("x")
        assert load_single_document(str(f)) is None

    def test_corrupt_file_is_skipped(self, tmp_path):
        f = tmp_path / "bad.docx"
        f.write_text("not really a docx")
        assert load_single_document(str(f)) is None

    def test_missing_optional_dependency_propagates(self, text_file, monkeypatch):
        class Boom:
            def __init__(self, *a, **kw): pass
            def load(self): raise ImportError("pip install onprem[docs]")
        monkeypatch.setitem(base.LOADER_MAPPING, "txt", (Boom, {}))
        with pytest.raises(ImportError, match="onprem\\[docs\\]"):
            load_single_document(text_file)


class TestPDFRouting:
    def test_scanned_pdf_falls_back_to_ocr(self, tmp_path, mock_ocr):
        blank = make_pdf(tmp_path / "scan.pdf", [""])
        docs = load_single_document(blank)
        assert mock_ocr == [os.path.abspath(blank)]
        assert docs[0].page_content == "OCR extracted text"
        assert docs[0].metadata["ocr"] is True
        assert docs[0].metadata["source"] == os.path.abspath(blank)

    def test_text_pdf_does_not_ocr(self, pdf_file, mock_ocr):
        load_single_document(pdf_file)
        assert mock_ocr == []

    @pytest.mark.parametrize("flag,ext", [
        ("pdf_markdown", base.PDFMD),
        ("pdf_unstructured", base.PDFUNSTRUCTURED),
        ("pdf_use_pdftotext", base.PDFTXT),
    ])
    def test_flags_select_loader(self, pdf_file, monkeypatch, flag, ext):
        used = []

        class Recorder:
            def __init__(self, file_path, **kwargs):
                used.append(kwargs)
            def load(self):
                return [Document(page_content="x" * 100, metadata={"source": pdf_file})]

        monkeypatch.setitem(base.LOADER_MAPPING, ext, (Recorder, {}))
        load_single_document(pdf_file, **{flag: True}, custom_opt=1)
        assert used and used[0]["custom_opt"] == 1  # PDF kwargs forwarded to loader

    @pytest.mark.parametrize("kwargs", [
        {"pdf_unstructured": True, "pdf_markdown": True},
        {"pdf_use_pdftotext": True, "pdf_markdown": True},
        {"pdf_use_pdftotext": True, "pdf_unstructured": True},
    ])
    def test_incompatible_flags(self, pdf_file, kwargs):
        with pytest.raises(ValueError):
            load_single_document(pdf_file, **kwargs)

    def test_pdf_kwargs_do_not_leak_between_calls(self, pdf_file, monkeypatch):
        seen = []

        class Recorder:
            def __init__(self, file_path, **kwargs):
                seen.append(dict(kwargs))
            def load(self):
                return [Document(page_content="x" * 100, metadata={"source": pdf_file})]

        monkeypatch.setitem(base.LOADER_MAPPING, base.PDF, (Recorder, {}))
        load_single_document(pdf_file, first_call_only=True)
        load_single_document(pdf_file)
        assert "first_call_only" not in seen[1]


# ---------------------------------------------------------------------------
# load_single_document: metadata options
# ---------------------------------------------------------------------------

class TestMetadata:
    def test_default_metadata_keys_present(self, text_file):
        meta = load_single_document(text_file)[0].metadata
        for key, default in helpers.METADATA.items():
            if key != "source":
                assert meta[key] == default
        assert meta["source"] == os.path.abspath(text_file)

    def test_unknown_loader_metadata_is_dropped(self, tmp_path):
        f = tmp_path / "people.csv"
        f.write_text("name\nAda\n")
        assert "row" not in load_single_document(str(f))[0].metadata

    def test_store_md5_mimetype_dates(self, text_file):
        meta = load_single_document(text_file, store_md5=True, store_mimetype=True,
                                    store_file_dates=True)[0].metadata
        assert meta["md5"] == helpers.md5sum(text_file)
        assert "text" in (meta["mimetype"] or "text")
        assert helpers.iso2date(meta["createdate"]) and helpers.iso2date(meta["modifydate"])

    def test_file_and_text_callables(self, text_file):
        meta = load_single_document(
            text_file,
            file_callables={"fname": os.path.basename},
            text_callables={"nwords": lambda t: len(t.split())},
        )[0].metadata
        assert meta["fname"] == "doc.txt"
        assert meta["nwords"] == 5

    def test_keep_full_document_concatenates_pages(self, pdf_file):
        docs = load_single_document(pdf_file, keep_full_document=True)
        assert len(docs) == 1
        assert "--- PAGE BREAK ---" in docs[0].page_content
        assert docs[0].metadata["page"] == -1
        assert docs[0].metadata["page_count"] == 2
        assert docs[0].metadata["concatenated"] is True

    def test_max_words_truncates(self, text_file):
        doc = load_single_document(text_file, max_words=2)[0]
        assert doc.page_content == "Plain text"
        assert doc.metadata["truncated"] is True
        assert doc.metadata["original_word_count"] == 5

    def test_path_is_normalized(self, tmp_path, text_file):
        messy = str(tmp_path / "sub" / ".." / "doc.txt")
        assert load_single_document(messy)[0].metadata["source"] == os.path.abspath(text_file)


class TestPageHelpers:
    def test_concatenate_sorts_pages_and_sets_range(self):
        docs = [Document(page_content="p3", metadata={"source": "a", "page": 3}),
                Document(page_content="p1", metadata={"source": "a", "page": 1}),
                Document(page_content="other", metadata={"source": "b"})]
        out = base._concatenate_document_pages(docs)
        assert len(out) == 2
        assert out[0].page_content.startswith("p1") and out[0].metadata["page_range"] == "1-3"
        assert out[1].page_content == "other"

    def test_truncate_leaves_short_docs_untouched(self):
        doc = Document(page_content="two words", metadata={})
        assert base._truncate_documents([doc], max_words=5)[0] is doc


# ---------------------------------------------------------------------------
# chunk_documents
# ---------------------------------------------------------------------------

class TestChunking:
    def test_respects_chunk_size(self):
        chunks = chunk_documents(["word " * 200], chunk_size=100, chunk_overlap=0)
        assert len(chunks) > 1
        assert all(len(c.page_content) <= 100 for c in chunks)

    def test_accepts_strings_and_documents(self):
        doc = Document(page_content="hello world", metadata={"source": "s"})
        assert chunk_documents(["hello world"])[0].page_content == "hello world"
        assert chunk_documents([doc])[0].metadata == {"source": "s"}

    def test_keep_full_document_skips_chunking(self):
        docs = [Document(page_content="x " * 2000, metadata={})]
        assert chunk_documents(docs, chunk_size=10, keep_full_document=True) == docs

    def test_preserve_paragraphs(self):
        chunks = chunk_documents(["Para one.\n\nPara two.\n\n" + "z" * 25],
                                 chunk_size=10, chunk_overlap=0, preserve_paragraphs=True)
        assert [c.page_content for c in chunks] == ["Para one.", "Para two.", "z" * 10, "z" * 10, "z" * 5]

    def test_tables_split_separately_and_kept_whole(self):
        table = Document(page_content="| a | b |\n" * 50, metadata={"table": True})
        text = Document(page_content="word " * 100, metadata={})
        chunks = chunk_documents([text, table], chunk_size=50, chunk_overlap=0,
                                 infer_table_structure=True)
        tables = [c for c in chunks if c.metadata.get("table")]
        assert len(tables) == 1 and len(tables[0].page_content) > 50

    def test_chunks_with_table_captions_removed(self):
        caption = "Table 1: Quarterly revenue by region."
        doc = Document(page_content=f"Intro.\n\n{caption} 1 2 3 4",
                       metadata={"table_captions": caption})
        chunks = chunk_documents([doc], chunk_size=1000)
        assert chunks == []

    def test_document_title_prepended(self):
        doc = Document(page_content="body", metadata={"document_title": "My Report"})
        chunk = chunk_documents([doc], extract_document_titles=True)[0]
        assert chunk.page_content.startswith('The content below is from a document titled, "My Report"')


# ---------------------------------------------------------------------------
# Folder loading
# ---------------------------------------------------------------------------

@pytest.fixture
def source_dir(tmp_path):
    d = tmp_path / "src"
    (d / "sub").mkdir(parents=True)
    (d / "a.txt").write_text("alpha " * 50)
    (d / "sub" / "b.md").write_text("beta beta")
    (d / "~$lockfile.txt").write_text("office lock file")
    (d / "ignore.xyz").write_text("unsupported")
    return d


def names(docs):
    return sorted(os.path.basename(d.metadata["source"]) for d in docs)


class TestLoadDocuments:
    def test_recurses_and_skips_lock_and_unsupported_files(self, source_dir):
        assert names(load_documents(str(source_dir), n_proc=1, verbose=False)) == ["a.txt", "b.md"]

    def test_ignored_files(self, source_dir):
        ignored = [os.path.abspath(source_dir / "a.txt")]
        assert names(load_documents(str(source_dir), ignored_files=ignored, n_proc=1)) == ["b.md"]

    def test_ignore_fn(self, source_dir):
        docs = load_documents(str(source_dir), ignore_fn=lambda p: p.endswith(".md"), n_proc=1)
        assert names(docs) == ["a.txt"]

    def test_kwargs_forwarded_to_load_single_document(self, source_dir):
        docs = list(load_documents(str(source_dir), n_proc=1, store_md5=True))
        assert all("md5" in d.metadata for d in docs)

    def test_extract_document_titles_uses_llm(self, source_dir, make_llm):
        llm = make_llm(['{"title": "Greek Letters"}'])
        docs = list(load_documents(str(source_dir), n_proc=1, llm=llm,
                                   extract_document_titles=True))
        assert {d.metadata["document_title"] for d in docs} == {"Greek Letters"}

    # Python 3.12+ warns on fork() whenever the process has other OS threads. Importing
    # numpy alone starts idle OpenBLAS worker threads, which are fork-safe, so the warning
    # is a false positive here.
    @pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
    def test_multiprocessing_path(self, source_dir):
        assert names(load_documents(str(source_dir), n_proc=2, verbose=False)) == ["a.txt", "b.md"]

    def test_empty_folder_raises(self, tmp_path):
        (tmp_path / "empty").mkdir()
        with pytest.raises(ValueError, match="empty"):
            list(load_documents(str(tmp_path / "empty"), n_proc=1))

    def test_process_folder_chunks(self, source_dir):
        chunks = list(process_folder(str(source_dir), chunk_size=50, chunk_overlap=0, n_proc=1))
        assert len(chunks) > 2 and all(len(c.page_content) <= 50 for c in chunks)


# ---------------------------------------------------------------------------
# Spreadsheets and web documents
# ---------------------------------------------------------------------------

class TestSpreadsheet:
    @pytest.fixture
    def csv_file(self, tmp_path):
        f = tmp_path / "rows.csv"
        f.write_text("text,author,year\nFirst row,Ada,2020\n,Nobody,2021\nThird row,,2022\n")
        return str(f)

    def test_rows_become_documents(self, csv_file):
        docs = load_spreadsheet_documents(csv_file, text_column="text")
        assert [d.page_content for d in docs] == ["First row", "Third row"]  # blank row skipped
        assert docs[0].metadata == {"source": csv_file, "row_number": 1, "text_column": "text",
                                    "author": "Ada", "year": 2020}
        assert docs[1].metadata["author"] is None
        assert type(docs[0].metadata["year"]) is int  # numpy scalar converted

    def test_metadata_columns_subset(self, csv_file):
        docs = load_spreadsheet_documents(csv_file, text_column="text", metadata_columns=["year"])
        assert "author" not in docs[0].metadata

    def test_errors(self, csv_file, tmp_path):
        with pytest.raises(ValueError, match="Text column"):
            load_spreadsheet_documents(csv_file, text_column="missing")
        with pytest.raises(ValueError, match="Metadata columns"):
            load_spreadsheet_documents(csv_file, text_column="text", metadata_columns=["nope"])
        with pytest.raises(FileNotFoundError):
            load_spreadsheet_documents(str(tmp_path / "none.csv"), text_column="text")
        (tmp_path / "x.json").write_text("{}")
        with pytest.raises(RuntimeError, match="Unsupported file format"):
            load_spreadsheet_documents(str(tmp_path / "x.json"), text_column="text")


class FakeResponse:
    def __init__(self, content=b"", content_type="text/html"):
        self.content = content
        self.headers = {"content-type": content_type}

    def raise_for_status(self):
        pass


class TestWebDocument:
    def test_downloads_and_sets_source(self, monkeypatch):
        # small body: regression test for reading the temp file before it was flushed
        monkeypatch.setattr("requests.get",
                            lambda url, **kw: FakeResponse(b"<html><p>Remote page</p></html>"))
        docs = load_web_document("https://example.com/page.html")
        assert docs[0].page_content == "Remote page"
        assert docs[0].metadata["source"] == "https://example.com/page.html"

    def test_large_download_and_source(self, monkeypatch):
        body = b"remote " * 5000  # larger than the default write buffer
        monkeypatch.setattr("requests.get", lambda url, **kw: FakeResponse(body, "text/plain"))
        docs = load_web_document("https://example.com/big.txt")
        assert docs[0].page_content == body.decode()
        assert docs[0].metadata["source"] == "https://example.com/big.txt"
        assert docs[0].metadata["original_source"] == "https://example.com/big.txt"

    def test_http_error_propagates_without_temp_file(self, monkeypatch, tmp_path):
        import requests
        import tempfile

        class ErrorResponse(FakeResponse):
            def raise_for_status(self):
                raise requests.HTTPError("404 Not Found")

        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        monkeypatch.setattr("requests.get", lambda url, **kw: ErrorResponse())
        with pytest.raises(requests.HTTPError):
            load_web_document("https://example.com/missing.html")
        assert list(tmp_path.iterdir()) == [tmp_path / "home"]  # no leftover temp files

    def test_extension_inferred_from_content_type(self, monkeypatch):
        seen = []
        real = base.load_single_document
        monkeypatch.setattr(base, "load_single_document",
                            lambda p, **kw: seen.append(p) or real(p, **kw))
        monkeypatch.setattr("requests.head",
                            lambda url, **kw: FakeResponse(content_type="application/pdf"))
        monkeypatch.setattr("requests.get", lambda url, **kw: FakeResponse(b"x" * 10_000))
        load_web_document("https://example.com/download")
        assert seen[0].endswith(".pdf")

    def test_temp_file_removed(self, monkeypatch):
        paths = []
        real = base.load_single_document
        monkeypatch.setattr(base, "load_single_document",
                            lambda p, **kw: paths.append(p) or real(p, **kw))
        monkeypatch.setattr("requests.get", lambda url, **kw: FakeResponse(b"<p>x</p>"))
        load_web_document("https://example.com/a.html")
        assert paths and not os.path.exists(paths[0])


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

class TestHelpers:
    @pytest.mark.parametrize("path,dot,expected", [
        ("a/b/File.PDF", False, "pdf"), ("x.tar.gz", True, ".gz"), ("noext", False, "noext"),
    ])
    def test_extract_extension(self, path, dot, expected):
        assert helpers.extract_extension(path, include_dot=dot) == expected

    def test_extract_files_filters_extensions(self, source_dir):
        found = helpers.extract_files(str(source_dir), extensions=["md"])
        assert [os.path.basename(f) for f in found] == ["b.md"]

    def test_md5sum(self, tmp_path):
        f = tmp_path / "x"
        f.write_bytes(b"abc")
        assert helpers.md5sum(str(f)) == "900150983cd24fb0d6963f7d28e17f72"

    def test_doc_dict_roundtrip(self):
        doc = Document(page_content="body", metadata={"source": "s", "custom": 1})
        assert helpers.doc_from_dict(helpers.dict_from_doc(doc)) == doc

    def test_create_document_filters_metadata(self):
        doc = helpers.create_document("x", source="s", table=True, junk="drop")
        assert doc.metadata == {"source": "s", "table": True}

    def test_clean_text(self):
        assert helpers.clean_text(b"  bytes\xff  ") == "bytes"
        assert helpers.clean_text("  str ") == "str"

    def test_paragraph_splitter(self):
        splitter = helpers.ParagraphTextSplitter(chunk_size=5)
        assert splitter.split_text("ab\n\n\n  \n\ncdefgh") == ["ab", "cdefg", "h"]


# ---------------------------------------------------------------------------
# Vector stores (real Chroma/Whoosh on disk, fake embeddings)
# ---------------------------------------------------------------------------

DOCS = [
    Document(page_content="cats purr softly on warm windowsills",
             metadata={"source": "/data/pets/cats.txt", "extension": "txt"}),
    Document(page_content="dogs bark loudly at the mail carrier",
             metadata={"source": "/data/pets/dogs.md", "extension": "md"}),
    Document(page_content="quarterly revenue grew in every region",
             metadata={"source": "/data/finance/report.txt", "extension": "txt"}),
]


@pytest.fixture
def whoosh(tmp_path, fake_embeddings):
    from onprem.ingest.stores import VectorStoreFactory
    store = VectorStoreFactory.create("whoosh", persist_location=str(tmp_path / "whoosh"))
    store.add_documents(DOCS, verbose=False)
    return store


@pytest.fixture
def chroma(tmp_path, fake_embeddings):
    pytest.importorskip("chromadb")
    from onprem.ingest.stores import VectorStoreFactory
    store = VectorStoreFactory.create("chroma", persist_location=str(tmp_path / "chroma"))
    store.add_documents(DOCS)
    return store


class TestFactory:
    def test_unknown_kind(self):
        from onprem.ingest.stores import VectorStoreFactory
        with pytest.raises(ValueError, match="Unknown store kind"):
            VectorStoreFactory.create("nope")

    def test_abstract_factories_cannot_be_instantiated(self):
        from onprem.ingest.stores.dense import DenseStore
        from onprem.ingest.stores.sparse import SparseStore
        with pytest.raises(TypeError):
            DenseStore()
        with pytest.raises(TypeError):
            SparseStore()

    def test_dual_store_paths(self, tmp_path, fake_embeddings):
        pytest.importorskip("chromadb")
        from onprem.ingest.stores import VectorStoreFactory
        store = VectorStoreFactory.create("chroma+whoosh", persist_location=str(tmp_path / "dual"))
        assert store.dense_store.persist_location == str(tmp_path / "dual" / "dense")
        assert store.sparse_store.persist_location == str(tmp_path / "dual" / "sparse")

    def test_openai_embeddings_need_no_torch(self, tmp_path):
        from onprem.ingest.stores import VectorStoreFactory
        store = VectorStoreFactory.create("whoosh", persist_location=str(tmp_path / "w"),
                                          embedding_model_name="openai/text-embedding-3-small")
        assert type(store.embeddings).__name__ == "OpenAIEmbeddings"
        assert store.embeddings.model == "text-embedding-3-small"


class TestWhooshStore:
    def test_size_and_exists(self, whoosh):
        assert whoosh.exists() and whoosh.get_size() == 3

    def test_keyword_search(self, whoosh):
        result = whoosh.search("revenue")
        assert result["total_hits"] == 1
        assert result["hits"][0]["source"] == "/data/finance/report.txt"

    def test_trailing_question_mark_ignored(self, whoosh):
        assert whoosh.search("revenue?")["total_hits"] == 1

    def test_filters(self, whoosh):
        hits = whoosh.search("*", filters={"extension": "md"})["hits"]
        assert [h["source"] for h in hits] == ["/data/pets/dogs.md"]

    def test_semantic_search_ranks_by_similarity(self, whoosh):
        docs = whoosh.semantic_search("cats purr softly", limit=1, verbose=False)
        assert docs[0].page_content.startswith("cats purr")
        assert 0 < docs[0].metadata["score"] <= 1

    def test_semantic_search_with_chunking(self, tmp_path, fake_embeddings):
        from onprem.ingest.stores.sparse import WhooshStore
        store = WhooshStore(persist_location=str(tmp_path / "chunked"),
                            chunk_for_semantic_search=True, chunk_size=40, chunk_overlap=0)
        long_doc = Document(page_content="filler words here. " * 10 + "zebras gallop across plains",
                            metadata={"source": "/z.txt"})
        store.add_documents([long_doc], verbose=False)
        best = store.semantic_search("zebras gallop", limit=1, verbose=False)[0]
        assert "zebras" in best.page_content and best.metadata["is_chunk"] is True

    def test_get_doc_and_update(self, whoosh):
        doc_id = whoosh.search("revenue")["hits"][0]["id"]
        whoosh.update_documents([{"id": doc_id, "page_content": "profits fell",
                                  "source": "/data/finance/report.txt"}])
        assert whoosh.get_doc(doc_id)["page_content"] == "profits fell"
        assert whoosh.get_size() == 3

    def test_remove_source_by_folder_prefix(self, whoosh):
        assert whoosh.remove_source("/data/pets") == 2
        assert whoosh.get_size() == 1

    def test_aggregations(self, whoosh):
        aggs = whoosh.get_aggregations(facets={"ext": {"type": "terms", "field": "extension"}})
        assert aggs == {"ext": {"txt": 2, "md": 1}}

    def test_erase(self, whoosh, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda msg: "n")
        assert whoosh.erase() is False and whoosh.get_size() == 3
        assert whoosh.erase(confirm=False) is True


class TestChromaStore:
    def test_size_and_exists(self, chroma):
        assert chroma.exists() and chroma.get_size() == 3

    def test_empty_store(self, tmp_path, fake_embeddings):
        pytest.importorskip("chromadb")
        from onprem.ingest.stores import VectorStoreFactory
        store = VectorStoreFactory.create("chroma", persist_location=str(tmp_path / "empty"))
        assert not store.exists() and store.get_size() == 0 and store.search("x") == []
        with pytest.raises(Exception, match="empty or does not yet exist"):
            store.check()

    def test_default_location_under_isolated_home(self, isolated_env, fake_embeddings):
        pytest.importorskip("chromadb")
        from onprem.ingest.stores import VectorStoreFactory
        store = VectorStoreFactory.create("chroma")
        assert store.persist_location.startswith(str(isolated_env))

    def test_semantic_search(self, chroma):
        docs = chroma.semantic_search("dogs bark loudly", limit=1)
        assert docs[0].metadata["source"] == "/data/pets/dogs.md"
        assert docs[0].metadata["score"] > 0.5

    def test_multiple_filters_use_and(self, chroma):
        docs = chroma.semantic_search("x", limit=5,
                                      filters={"extension": "txt", "source": "/data/finance/report.txt"})
        assert [d.metadata["source"] for d in docs] == ["/data/finance/report.txt"]

    def test_where_document(self, chroma):
        docs = chroma.semantic_search("x", limit=5, where_document={"$contains": "mail"})
        assert len(docs) == 1 and "mail" in docs[0].page_content

    def test_get_doc_update_and_remove(self, chroma):
        doc = next(d for d in chroma.get_all_docs() if d["extension"] == "md")
        chroma.update_documents([dict(doc, page_content="dogs nap quietly")])
        assert chroma.get_doc(doc["id"])["page_content"] == "dogs nap quietly"
        chroma.remove_document(doc["id"])
        assert chroma.get_doc(doc["id"]) is None

    def test_remove_source_by_folder_prefix(self, chroma):
        assert chroma.remove_source("/data/pets") == 2
        assert chroma.get_size() == 1


class TestIngest:
    def test_ingest_then_skip_already_ingested(self, tmp_path, source_dir, fake_embeddings):
        from onprem.ingest.stores import VectorStoreFactory
        store = VectorStoreFactory.create("whoosh", persist_location=str(tmp_path / "idx"))
        store.ingest(str(source_dir), chunk_size=100, chunk_overlap=0, n_proc=1)
        size = store.get_size()
        assert size > 2

        (source_dir / "new.txt").write_text("gamma")
        store.ingest(str(source_dir), n_proc=1)
        assert store.get_size() == size + 1  # only the new file is added

    def test_ingest_rejects_bad_paths(self, tmp_path, text_file, fake_embeddings):
        from onprem.ingest.stores import VectorStoreFactory
        store = VectorStoreFactory.create("whoosh", persist_location=str(tmp_path / "idx"))
        with pytest.raises(ValueError, match="does not exist"):
            store.ingest(str(tmp_path / "missing"))
        with pytest.raises(ValueError, match="must be a folder"):
            store.ingest(text_file)

    def test_llm_ingest_and_ask(self, tmp_path, source_dir, make_llm, fake_embeddings):
        llm = make_llm(["The answer is alpha."], store_type="sparse",
                       vectordb_path=str(tmp_path / "llmdb"))
        llm.ingest(str(source_dir), n_proc=1)
        result = llm.ask("What letter repeats? alpha", table_k=0)
        assert result["answer"] == "The answer is alpha."
        assert any("alpha" in d.page_content for d in result["source_documents"])
