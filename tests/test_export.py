import os
import sqlite3
import tempfile
import zipfile
from contextlib import closing

import pandas as pd
import pytest
from openpyxl import load_workbook

import camelot
from camelot.core import Table
from camelot.core import TableList


def _table(data, page=1, order=1):
    # Minimal parser-free Table: real cols/rows so Cell construction works,
    # plus the df / page / order the export paths read.
    cols = [(0, 100), (100, 200)]
    rows = [(200, 100), (100, 0)]
    t = Table(cols=cols, rows=rows)
    t.df = pd.DataFrame(data)
    t.page = page
    t.order = order
    t.shape = t.df.shape
    return t


@pytest.fixture
def tables():
    return TableList(
        [
            _table([["a", "b"], ["c", "d"]], page=1, order=1),
            _table([["e", "f"]], page=2, order=1),
        ]
    )


@pytest.mark.parametrize(
    "fmt,ext",
    [("csv", ".csv"), ("json", ".json"), ("html", ".html"), ("markdown", ".md")],
)
def test_export_textual_formats(tables, tmp_path, fmt, ext):
    tables.export(str(tmp_path / f"out{ext}"), f=fmt)
    # _write_file emits one file per table: "<root>-page-<n>-table-<m><ext>".
    assert list(tmp_path.glob(f"out-page-*{ext}"))


def test_export_excel(tables, tmp_path):
    out = tmp_path / "out.xlsx"
    tables.export(str(out), f="excel")
    assert out.exists()
    # Both tables land as separate sheets.
    assert set(pd.ExcelFile(out).sheet_names) == {"page-1-table-1", "page-2-table-1"}


def test_export_excel_omits_index_and_header(tables, tmp_path):
    # Regression for #634: the multi-table excel export (used by the CLI)
    # wrote pandas' positional index column and 0, 1, ... header row.
    out = tmp_path / "out.xlsx"
    tables.export(str(out), f="excel")
    sheets = pd.read_excel(out, sheet_name=None, header=None)
    assert sheets["page-1-table-1"].values.tolist() == [["a", "b"], ["c", "d"]]
    assert sheets["page-2-table-1"].values.tolist() == [["e", "f"]]


@pytest.mark.parametrize("fail_second", [False, True])
def test_export_sqlite_reuses_and_closes_connection(
    tables, tmp_path, monkeypatch, fail_second
):
    connections = []
    connect = sqlite3.connect

    def track_connection(path):
        conn = connect(path)
        connections.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", track_connection)
    out = str(tmp_path / "tables.sqlite")
    if fail_second:
        tables[1].df.columns = ["duplicate", "duplicate"]
        with pytest.raises(sqlite3.OperationalError, match="duplicate column"):
            tables.export(out, f="sqlite")
    else:
        tables.export(out, f="sqlite")

    assert len(connections) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connections[0].cursor()
    with closing(connect(out)) as conn:
        assert conn.execute('SELECT * FROM "page-1-table-1"').fetchall() == [
            ("a", "b"),
            ("c", "d"),
        ]


def test_export_sqlite(tables, tmp_path):
    out = tmp_path / "out.sqlite"
    tables.export(str(out), f="sqlite")
    assert out.exists()
    query = "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    with closing(sqlite3.connect(str(out))) as conn:
        rows = conn.execute(query).fetchall()
    assert rows == [("page-1-table-1",), ("page-2-table-1",)]


@pytest.mark.parametrize(
    "fmt,ext", [("csv", ".csv"), ("excel", ".xlsx"), ("sqlite", ".sqlite")]
)
def test_export_compress_makes_zip(tables, tmp_path, monkeypatch, fmt, ext):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    tables.export(str(tmp_path / f"out{ext}"), f=fmt, compress=True)

    archive = tmp_path / "out.zip"
    assert list(tmp_path.iterdir()) == [archive]
    with zipfile.ZipFile(archive) as z:
        assert z.namelist()
        assert z.testzip() is None


def test_compressed_export_cleans_up_on_archive_error(tables, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def failing_zipfile(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(zipfile, "ZipFile", failing_zipfile)

    with pytest.raises(OSError, match="disk full"):
        tables.export(str(tmp_path / "out.csv"), compress=True)

    assert not list(tmp_path.iterdir())


def test_table_to_excel_roundtrip(tmp_path):
    # Regression: Table.to_excel previously passed encoding= (removed in
    # pandas >= 2) and never closed the writer, so it raised / wrote an
    # empty file. It should now produce a readable workbook.
    t = _table([["x", "y"]])
    out = tmp_path / "t.xlsx"
    t.to_excel(str(out))
    assert out.exists()
    back = pd.read_excel(out, header=None)
    assert back.iloc[0, 0] == "x"
    assert back.iloc[0, 1] == "y"


def test_table_to_excel_custom_sheet_names(tmp_path):
    # Two source PDFs can have the same page and table numbers.
    out = tmp_path / "tables.xlsx"
    _table([["first", "row"]]).to_excel(out, sheet_name="January")
    _table([["second", "row"]]).to_excel(out, mode="a", sheet_name="February")

    sheets = pd.read_excel(out, sheet_name=None, header=None)
    assert list(sheets) == ["January", "February"]
    assert sheets["January"].values.tolist() == [["first", "row"]]
    assert sheets["February"].values.tolist() == [["second", "row"]]


@pytest.mark.parametrize("engine", ["openpyxl", "xlsxwriter"])
@pytest.mark.parametrize("method", ["to_excel", "export"])
def test_excel_keeps_text_as_text(tmp_path, engine, method):
    # Text that starts with "=" was written as a formula, and control
    # characters raised IllegalCharacterError (#42).
    pytest.importorskip(engine)
    out = tmp_path / "out.xlsx"
    # XlsxWriter drops links over Excel's URL limit, even when the text fits.
    url = "https://example.org/"
    long_url = url + "x" * 2100
    # Openpyxl recognizes literal error names as Excel errors.
    table = _table(
        [
            ["=1+1", "= see note"],
            ["a\x02b\ufffe", "c\nd"],
            [url, long_url],
            ["#DIV/0!", "#N/A"],
        ]
    )
    with pd.option_context("io.excel.xlsx.writer", engine):
        if method == "to_excel":
            table.to_excel(str(out))
        else:
            TableList([table]).export(str(out), f="excel")
    cells = [cell for row in load_workbook(out).worksheets[0] for cell in row]
    expected = ["=1+1", "= see note", "ab", "c\nd", url, long_url, "#DIV/0!", "#N/A"]
    assert [cell.value for cell in cells] == expected
    assert all(cell.hyperlink is None for cell in cells)
    assert {cell.data_type for cell in cells} == {"s"}


def test_export_excel_pdf_with_control_characters(testdir, tmp_path):
    out = tmp_path / "out.xlsx"
    tables = camelot.read_pdf(os.path.join(testdir, "tabula/offense.pdf"))
    assert "\x17" in tables[0].df.to_string()
    with pd.option_context("io.excel.xlsx.writer", "openpyxl"):
        tables.export(str(out), f="excel")
    assert pd.read_excel(out, header=None).shape == tables[0].shape


def test_table_to_excel_append_with_xlsxwriter_default(tmp_path):
    out = tmp_path / "tables.xlsx"
    _table([["first", "row"]], page=1).to_excel(str(out))

    # Simulate pandas' default when XlsxWriter is installed.
    with pd.option_context("io.excel.xlsx.writer", "xlsxwriter"):
        _table([["second", "row"]], page=2).to_excel(str(out), mode="a")

    sheets = pd.read_excel(out, sheet_name=None, header=None)
    assert sheets["page-1-table-1"].values.tolist() == [["first", "row"]]
    assert sheets["page-2-table-1"].values.tolist() == [["second", "row"]]


def test_table_to_sqlite(tmp_path):
    t = _table([["x", "y"]], page=3, order=2)
    out = tmp_path / "t.sqlite"
    t.to_sqlite(str(out))
    with closing(sqlite3.connect(str(out))) as conn:
        rows = conn.execute('SELECT * FROM "page-3-table-2"').fetchall()
    assert rows == [("x", "y")]


def test_to_sqlite_closes_connection_on_error(tmp_path, monkeypatch):
    table = _table([["x", "y"]])
    out = str(tmp_path / "t.sqlite")
    table.to_sqlite(out)

    with closing(sqlite3.connect(out)) as conn:
        monkeypatch.setattr(sqlite3, "connect", lambda path: conn)
        with pytest.raises(ValueError, match="already exists"):
            table.to_sqlite(out, if_exists="fail")

        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.cursor()


@pytest.mark.parametrize("fmt", ["xlsx", "CSV", "md", None])
def test_export_unknown_format(tmp_path, fmt):
    """An unknown format raises instead of writing nothing."""
    tables = TableList([_table([["a", "b"]])])
    with pytest.raises(ValueError, match="Unknown export format"):
        tables.export(str(tmp_path / "out.xlsx"), f=fmt)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["a", "at", "a+"])
def test_to_markdown_append_tables(tmp_path, mode):
    out = tmp_path / "tables.md"
    tables = [
        _table({"City": ["Lima"], "Qty": [7]}),
        _table({"Fruit": ["梨"], "Price": [4.5], "Lot": ["X42"]}),
        _table({"Name": ["Zoë"], "Score": [8]}),
    ]
    expected = []
    for table in tables:
        table.to_markdown(out, mode=mode, index=False, floatfmt=".2f")
        expected.append(table.df.to_markdown(index=False, floatfmt=".2f"))
        assert out.read_text(encoding="utf-8") == "\n\n".join(expected)


@pytest.mark.parametrize(
    "prefix, separator",
    [("", ""), ("表", "\n\n"), ("表\n", "\n"), ("表\n\n", ""), ("表\r\n\r\n", "")],
)
def test_to_markdown_append_after_text(tmp_path, prefix, separator):
    out = tmp_path / "tables.md"
    out.write_bytes(prefix.encode("utf-8"))
    table = _table([["a", "b"]])
    table.to_markdown(out, mode="a")
    suffix = (separator + table.df.to_markdown()).replace("\n", os.linesep)
    assert out.read_bytes() == (prefix + suffix).encode("utf-8")


def test_to_markdown_overwrite_and_empty_append(tmp_path):
    out = tmp_path / "tables.md"
    out.write_bytes(b"existing")
    table = _table([["a", "表"]])
    table.to_markdown(out)
    expected = table.df.to_markdown().replace("\n", os.linesep).encode("utf-8")
    assert out.read_bytes() == expected

    _table([]).to_markdown(out, mode="a", index=False)
    assert out.read_bytes() == expected


@pytest.mark.parametrize("kwargs", [{}, {"index": False}, {"tablefmt": "github"}])
def test_to_markdown_keeps_text(tmp_path, kwargs):
    # Text that looks like a number was rewritten, and a line break in a cell
    # started a new row.
    out = tmp_path / "out.md"
    data = [["1234567.89", "3.30", "c\nd"], ["12E4", "4.50", "e"]]
    _table(data).to_markdown(out, **kwargs)
    rows = [line.split("|")[-4:-1] for line in out.read_text("utf-8").splitlines()]
    assert [[cell.strip() for cell in row] for row in rows[2:]] == [
        ["1234567.89", "3.30", "c<br>d"],
        ["12E4", "4.50", "e"],
    ]


def test_to_markdown_escapes_pipes(tmp_path):
    out = tmp_path / "out.md"
    _table([["a|b", "c"]]).to_markdown(out)
    assert r"| a\|b | c " in out.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"floatfmt": ".1f"}, "1234567.9"),
        ({"disable_numparse": False}, "1.23457e+06"),
        ({"tablefmt": "grid"}, "| d "),
    ],
)
def test_to_markdown_user_options(tmp_path, kwargs, expected):
    out = tmp_path / "out.md"
    _table([["1234567.891", "c\nd"]]).to_markdown(out, index=False, **kwargs)
    assert expected in out.read_text(encoding="utf-8")


def test_to_html_selected_columns(tmp_path):
    out = tmp_path / "out.html"
    _table([["omit", "a\nb"]]).to_html(out, columns=[1])
    html = out.read_text(encoding="utf-8")
    assert "<td>a\nb</td>" in html
    assert "omit" not in html


def test_to_html_keeps_line_breaks(tmp_path):
    # A line break was written as the two characters "\n".
    out = tmp_path / "out.html"
    _table([["a\nb", "c & d"]]).to_html(out)
    html = out.read_text(encoding="utf-8")
    assert "<td>a\nb</td>" in html
    assert "<td>c &amp; d</td>" in html


def test_to_json_writes_utf8(tmp_path, monkeypatch):
    # With force_ascii=False the text is written as is, so the encoding must not
    # depend on the locale, such as cp1252 on Windows.
    def locale_open(file, mode="r", **kwargs):
        kwargs.setdefault("encoding", "cp1252")
        return open(file, mode, **kwargs)

    monkeypatch.setattr("camelot.core.open", locale_open, raising=False)
    out = tmp_path / "out.json"
    _table([["नाम", "表"]]).to_json(str(out), force_ascii=False)
    assert out.read_text(encoding="utf-8") == '[{"0":"नाम","1":"表"}]'


@pytest.mark.parametrize("fmt", ["csv", "excel", "html", "json", "markdown", "sqlite"])
@pytest.mark.parametrize("compress", [False, True])
def test_export_no_tables(tmp_path, fmt, compress):
    """Exporting an empty TableList writes no table file, whatever the format."""
    TableList([]).export(str(tmp_path / "out.dat"), f=fmt, compress=compress)
    names = sorted(p.name for p in tmp_path.iterdir())
    if compress:
        assert names == ["out.zip"]
        with zipfile.ZipFile(tmp_path / "out.zip") as z:
            assert z.namelist() == []
    else:
        assert names == []


@pytest.mark.parametrize("fmt", ["csv", "excel", "html", "json", "markdown", "sqlite"])
@pytest.mark.parametrize("compress", [False, True])
def test_export_creates_missing_directory(tmp_path, fmt, compress):
    """The directory of the output path is created when it does not exist."""
    ext = {"excel": ".xlsx", "sqlite": ".db"}.get(fmt, f".{fmt}")
    out = tmp_path / "new" / "dir" / f"out{ext}"
    TableList([_table([["a", "b"]])]).export(str(out), f=fmt, compress=compress)
    names = [p.name for p in out.parent.iterdir()]
    if compress:
        assert names == ["out.zip"]
    else:
        assert names
