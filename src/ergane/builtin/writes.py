"""The tools that change files: `write_file` and `edit_file`.

Neither is read-only, so each asks before it runs, and the question can show the change
(`preview`): a diff, worked out without writing anything, which raises if the change
cannot be made, so that no one is asked about it. They run one at a time, after the calls
before them, so there is no lock.

Every path goes through `_paths.resolve`, and the path it returns is the one written.
A file is never written through a symbolic link: the path the model wrote must not be one,
a new file is created exclusively, and an existing one must be a regular file, opened
without following a link. A model is told one line of what was done; the diff is for the
user.
"""

import difflib
import os
import stat
from pathlib import Path
from typing import Annotated

from pydantic import Field

from ergane.builtin._edit import edit_text
from ergane.builtin._paths import (
    File,
    absolute_path,
    not_found,
    regular_size,
    resolve,
)
from ergane.tools import tool

# A file bigger than this is not edited: it is not source, and it is read whole.
_MAX_EDIT_BYTES = 10 * 1024 * 1024


def _target(path: str) -> Path:
    """The file a tool is to write, which every entry of this module starts from: the
    path the model wrote must not be a symbolic link (it would be written through, to
    somewhere else than the question named), it must be allowed (`resolve`), and it must
    not be a directory."""
    if absolute_path(path).is_symlink():
        raise ValueError(
            f"{path} is a symbolic link; write to the file it points to instead"
        )
    real = resolve(path)
    if real.is_dir():
        raise IsADirectoryError(f"{path} is a directory, not a file")
    return real


def _write(real: Path, content: str) -> bool:
    """Write `content` to `real`, making missing directories. Whether it existed."""
    real.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            real, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o666
        )
        existed = False
    except FileExistsError:
        if not stat.S_ISREG(os.lstat(real).st_mode):
            raise ValueError(f"Refusing to write: not a regular file: {real}") from None
        descriptor = os.open(real, os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW)
        existed = True
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
        handle.write(content)
    return existed


_BOM = "\ufeff"


def _keeping_bom(real: Path, content: str) -> str:
    """`content`, with the UTF-8 byte order mark that the file it replaces has, since the
    model never sees one and would drop it."""
    if content.startswith(_BOM) or not real.is_file():
        return content
    with real.open("rb") as handle:
        return _BOM + content if handle.read(3) == _BOM.encode() else content


def _read_text(real: Path, shown: str) -> str:
    """The text of a file that an edit may change: there, UTF-8, and not huge."""
    if not real.exists():
        raise FileNotFoundError(not_found(shown, real))
    if regular_size(real, shown) > _MAX_EDIT_BYTES:
        raise ValueError(f"{shown} is too large to edit")
    try:
        return real.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        # Writing it back would make the replacement characters permanent.
        raise ValueError(f"Refusing to edit: {shown} is not valid UTF-8 text") from None


def _diff(before: str, after: str, shown: str) -> str:
    """A unified diff of two texts, whole: the user asks to see what they are about to
    allow, and a part of it is not that. The file is named once, in a line that starts
    with `--- `, instead of by the `---` and `+++` pair: it is the same file on both
    sides."""
    lines = list(
        difflib.unified_diff(before.splitlines(), after.splitlines(), n=2, lineterm="")
    )
    if not lines:
        if before != after:
            return "No line changes: only line endings or the final newline differ"
        return "No change: the file already has this content"
    # The first two lines are the `---` and `+++` of no file names: left out.
    return "\n".join([f"--- {shown}", *lines[2:]])


def _plan_edit(
    path: str, old_text: str, new_text: str, replace_all: bool
) -> tuple[Path, str, str, int]:
    """What an edit would do, without doing it: the file, its text now, its text after,
    and how many places change. `edit_file` writes the result; the preview shows it, so
    that what the user is shown is what is done.

    Raises:
        EditError: If the edit cannot be made.
    """
    real = _target(path)
    before = _read_text(real, path)
    after, count = edit_text(before, old_text, new_text, replace_all, path)
    return real, before, after, count


def _preview_write(path: str, content: str) -> str:
    """What `write_file` would do: a diff for a file that exists, else the new one.

    Raises:
        ValueError: If the file cannot be written (see also `_target`).
    """
    real = _target(path)
    if real.exists() and not real.is_file():
        raise ValueError(f"Refusing to write: not a regular file: {path}")
    if real.is_file():
        size = real.stat().st_size
        if size > _MAX_EDIT_BYTES:
            return f"{path} is large; it would be overwritten ({size:,} bytes)"
        try:
            return _diff(
                real.read_bytes().decode("utf-8"), _keeping_bom(real, content), path
            )
        except UnicodeDecodeError:
            return (
                f"{path} is not text; it would be overwritten "
                f"({real.stat().st_size:,} bytes)"
            )
    lines = content.splitlines()
    added = "\n".join(f"+{line}" for line in lines)
    return f"New file {path} ({len(lines)} lines):\n{added}"


def _preview_edit(
    path: str, old_text: str, new_text: str, replace_all: bool = False
) -> str:
    """What `edit_file` would do, as a diff.

    Raises:
        EditError: If the edit cannot be made.
    """
    _, before, after, _ = _plan_edit(path, old_text, new_text, replace_all)
    return _diff(before, after, path)


@tool(read_only=False, preview=_preview_write, brief=("path",))
def write_file(
    path: File,
    content: Annotated[
        str, Field(description="The complete new contents of the file.")
    ],
) -> str:
    """Create a file or completely overwrite one, creating missing parent directories.
    Overwrites without warning; to change part of a file use edit_file. Only works
    inside the working directory and the system temp directory."""
    real = _target(path)
    existed = _write(real, _keeping_bom(real, content))
    lines = len(content.splitlines())
    return f"{'Overwrote' if existed else 'Created'} {path} ({lines} lines)"


@tool(read_only=False, preview=_preview_edit, brief=("path", "replace_all"))
def edit_file(
    path: File,
    old_text: Annotated[
        str, Field(description="The text to replace, copied exactly from the file.")
    ],
    new_text: Annotated[
        str, Field(description="What to put in its place; empty to delete the text.")
    ],
    replace_all: Annotated[
        bool,
        Field(
            description="Replace every place old_text is found, not only the one "
            "(default false)."
        ),
    ] = False,
) -> str:
    """Replace text in a file. old_text must match exactly one place (add surrounding
    lines to make it unique) unless replace_all is set. When there is no exact match,
    trailing whitespace and typographic quotes, dashes and spaces are ignored, line by
    line. Nothing is written if the edit cannot be made. Only works inside the working
    directory and the system temp directory."""
    real, _, after, count = _plan_edit(path, old_text, new_text, replace_all)
    _write(real, after)
    return f"Edited {path} ({count} replacement{'s' if count != 1 else ''})"
