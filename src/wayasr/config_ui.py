"""Inline terminal controls and line-based input for redirected streams."""

from pathlib import Path
import sys

import click
from rich.markup import escape
from rich.table import Table


class Back(Exception):
    """The current control was cancelled without accepting a value."""


def interactive():
    return sys.stdin.isatty() and sys.stdout.isatty()


def choose(title, choices, index, *, header=None, footer="↑↓ Move   Enter Select   Esc Back"):
    from get_rich import Chooser

    _, selected = Chooser(
        title_text=title, header_text=header, choices=choices, selected_index=index, footer_text=footer,
        min_width=54, max_width=84, cancellable=True,
        styles={"border_style": "cyan", "selection_style": "bold white on dark_cyan",
                "selection_caret": "›", "footer_style": "dim"},
    ).run()
    return selected


def select_option(title, options, default):
    current = options.index(default) if default is not None else None
    if interactive():
        choices = [escape(label) + ("  [dim]✓[/dim]" if i == current else "")
                   for i, label in enumerate(options)]
        index = choose(title, choices, current)
        if index is None:
            raise Back
        return options[index]
    for i, label in enumerate(options):
        marker = " (current)" if i == current else ""
        click.echo(f"  {i + 1}  {label}{marker}")
    index = click.prompt(title, type=click.IntRange(1, len(options)),
                         default=current + 1 if current is not None else None)
    return options[index - 1]


def _edit_key(key, control):
    if key == "CTRL_U":
        control.value = ""
        return None
    return key


def prompt(label, default, *, param=None, convert=None):
    if not interactive():
        value = click.prompt(label, default=default, type=param)
        return convert(value) if convert else value

    from get_rich import Input

    def parse(value):
        if not value.strip():
            raise ValueError(f"{label} cannot be blank.")
        value = param.convert(value, None, None) if param else value.strip()
        return convert(value) if convert else value

    def validate(value):
        try:
            parse(value)
        except (click.BadParameter, ValueError) as error:
            return str(error)
        return True

    value = Input(title_text=label, default_value=str(default) if default is not None else "",
                  validators=validate, cancellable=True, on_key=_edit_key,
                  footer_text="Enter Accept   Ctrl+U Clear   Esc Back",
                  width=72, styles={"show_border": True, "border_style": "cyan"}).run()
    if value is None:
        raise Back
    return parse(value)


def edit_executable(current, resolved, validate):
    """Offer both direct entry and browsing, including for a missing executable."""
    if not interactive():
        return prompt("Server executable", current, convert=validate)

    from get_rich import FileChooser

    title = "Server executable" if resolved else "Executable not found or not runnable"
    while True:
        choice = choose(title, ["Enter path or command", "Browse files"], 0,
                        header=escape(resolved or current))
        if choice is None:
            raise Back
        try:
            if choice == 0:
                return prompt("Server executable", current, convert=validate)
            path = Path(resolved or current).expanduser()
            if not path.exists():
                path = path.parent if path.parent.is_dir() else Path.cwd()
            selected = FileChooser(title_text="Select server executable", initial_path=path,
                                   max_height=14, cancellable=True).run()
            if selected is not None:
                return validate(str(selected))
        except Back:
            continue


def discard():
    if not interactive():
        return click.confirm("Discard changes?")
    from get_rich import Confirm

    _, answer = Confirm(prompt="Discard changes?", choices=["Keep editing", "Discard"],
                        cancellable=True).run()
    return answer == 1


def menu(rows, advanced, focus):
    if interactive():
        labels = list(rows)
        width = max(map(len, labels)) + 3
        choices = [f"[bold]{label:<{width}}[/bold]{escape(str(value))}" for label, value in rows.items()]
        if advanced:
            labels.append("Back")
            choices.append("‹ Back")
        else:
            labels.extend(["Save", "Quit"])
            choices.extend(["[bold]Save configuration[/bold]", "Cancel"])
        title = "Advanced settings" if advanced else "WayASR configuration"
        footer = "↑↓ Move   Enter Select   Esc " + ("Back" if advanced else "Quit")
        selected = choose(title, choices, labels.index(focus) if focus in labels else 0, footer=footer)
        if selected is None:
            return "Back" if advanced else "Quit"
        return labels[selected]

    actions = "Enter back" if advanced else "Enter review · s save"
    while True:
        action = click.prompt(f"Edit [1-{len(rows)}] · {actions} · q quit", default="",
                              show_default=False, prompt_suffix=" > ").strip().lower()
        if action == "q":
            return "Quit"
        if not action:
            return "Back"
        if action == "s" and not advanced:
            return "Save"
        if action in map(str, range(1, len(rows) + 1)):
            return list(rows)[int(action) - 1]
        click.echo("Choose a listed number or action.")


def show(console, rows):
    if interactive():
        return
    table = Table.grid(padding=(0, 2))
    table.add_column(style="cyan", no_wrap=True)
    table.add_column(style="bold")
    table.add_column()
    for index, (label, value) in enumerate(rows.items(), 1):
        table.add_row(str(index), label, str(value))
    console.print(table)
