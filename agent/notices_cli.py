"""``python -m agent notices ...``: list, dismiss and restore notices (#169).

Works offline without API keys, also while FRIDAY is running. Mute isn't
here, because it belongs to a running FRIDAY and is never saved.

Exit codes match :mod:`agent.memory_cli`: 0 for success, including an empty
list; 1 if a notice couldn't be changed or the database can't be used; 2 for
wrong usage, from argparse.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime

from agent.job_store import JobStore, JobStoreError, Notice, open_existing_job_store
from agent.notices import ALL, CURRENT, change_notices, notice_line


def build_notices_subparser(parent: argparse._SubParsersAction) -> None:
    """Add the ``notices`` command to ``parent``."""
    notices_p = parent.add_parser("notices", help="List, dismiss or restore notices.")
    subs = notices_p.add_subparsers(dest="notices_subcommand", required=True, metavar="SUBCOMMAND")

    list_p = subs.add_parser("list", help="List notices (newest first).")
    list_p.add_argument("--all", action="store_true", help="Include dismissed and expired ones.")
    list_p.add_argument("--format", choices=("text", "json"), default="text")

    for name, text in (
        ("dismiss", "Hide notices. Nothing is deleted."),
        ("restore", "Undo a dismissal."),
    ):
        change_p = subs.add_parser(name, help=text)
        change_p.add_argument("ids", type=int, nargs="+", metavar="ID", help="ID from the list.")


async def run_notices_cli(args: argparse.Namespace) -> int:
    """Run the parsed ``notices`` command and return its exit code."""
    try:
        store = await open_existing_job_store()
        if args.notices_subcommand == "list":
            return await _list(store, args)
        return await _change(store, args)
    except (JobStoreError, OSError) as exc:
        reason = str(exc) if isinstance(exc, JobStoreError) else type(exc).__name__
        print(f"error: can't use the notices database: {reason}.", file=sys.stderr)
        return 1


async def _list(store: JobStore | None, args: argparse.Namespace) -> int:
    notices = [] if store is None else await store.list_notices(ALL if args.all else CURRENT)
    notices.reverse()
    if args.format == "json":
        # ASCII only, so no control character reaches the terminal raw.
        print(json.dumps([_to_dict(notice) for notice in notices], indent=2))
    elif notices:
        print("\n".join(notice_line(notice) for notice in notices))
    else:
        print("No notices.", file=sys.stderr)
    return 0


async def _change(store: JobStore | None, args: argparse.Namespace) -> int:
    if store is None:
        print("There are no notices yet.", file=sys.stderr)
        return 1
    changes = await change_notices(store, args.notices_subcommand, args.ids, datetime.now(UTC))
    for change in changes:
        print(change.text, file=sys.stdout if change.ok else sys.stderr)
    return 0 if all(change.ok for change in changes) else 1


def _to_dict(notice: Notice) -> dict[str, object]:
    fields = asdict(notice)
    del fields["source_id"]
    fields["due_at"] = None if notice.due_at is None else notice.due_at.isoformat()
    return fields
