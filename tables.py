"""Convert between rows of cells and OTSL, the table format PaddleOCR-VL writes."""
import re

# Merged cells: continues the cell to the left, the one above, or both
LEFT, UP, BOTH = object(), object(), object()
MARKS = {LEFT: '<lcel>', UP: '<ucel>', BOTH: '<xcel>'}
CELL = re.compile(r'(<[felux]cel>)(.*?)(?=<[felux]cel>|$)', re.S)


def draft(rows):
    """[['Name', 'Age'], ['Ann', '']] -> '<fcel>Name<fcel>Age<nl><fcel>Ann<ecel><nl>'"""
    def cell(value):
        if value in MARKS:
            return MARKS[value]
        return f'<fcel>{value}' if value else '<ecel>'

    return ''.join(''.join(map(cell, row)) + '<nl>' for row in rows)


def rows(text):
    """The reverse of draft()."""
    merged = {mark: value for value, mark in MARKS.items()}
    return [[merged.get(mark, value.strip()) for mark, value in CELL.findall(line)]
            for line in text.split('<nl>') if line.strip()]
