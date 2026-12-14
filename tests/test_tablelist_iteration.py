"""TableList is a container of tables, not an iterator over them."""

from collections.abc import Iterator

import pytest

from camelot.core import Table
from camelot.core import TableList


def _table():
    # Iteration reads nothing off the table itself, so the smallest
    # well-formed geometry will do.
    return Table(cols=[(0, 1)], rows=[(1, 0)])


def test_table_list_iterates_in_order():
    first, second = _table(), _table()

    assert list(TableList([first, second])) == [first, second]


def test_table_list_can_be_iterated_more_than_once():
    tables = TableList([_table(), _table()])

    assert len(list(tables)) == 2
    assert len(list(tables)) == 2


def test_table_list_is_not_an_iterator():
    # It hands out a fresh iterator on every pass rather than consuming
    # itself, so advertising the iterator protocol would be a lie.
    assert not isinstance(TableList([_table()]), Iterator)


def test_next_on_a_table_list_says_it_is_not_an_iterator():
    tables = TableList([_table()])

    with pytest.raises(TypeError, match="not an iterator"):
        next(tables)
