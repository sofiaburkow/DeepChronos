"""The documentation is complete: every option and every function is explained, and no text names an old option."""

import ast
import re
import shlex
from pathlib import Path

import pytest

from src.utils.settings import FLAGS, build_parser, get_arguments
from src.utils.variables import PATH_REPO

TEXTS = [PATH_REPO / name for name in (
    "README.md", "docs/options.md", "docs/history_settings.md", "docs/sharper_rules.md",
    "docs/datasets.md", "src/datasets/README.md",
    "src/models/deepchronos/programs/README.md")]
# The original code of the paper is left as it was
ORIGINAL = ("src/deepproblog", "src/baselines", "src/networks", "src/feature_engineering", "src/flow_processing",
            "src/models/deepproblog")
OPTION = re.compile(r"--(?:dataset|data|model|logic|train|output)\w*")


def code_files():
    """Our Python files, by their path in the repository."""
    files = [path.relative_to(PATH_REPO) for folder in ("src", "tools", "examples")
             for path in (PATH_REPO / folder).rglob("*.py")]
    return sorted(str(path) for path in files if not str(path).startswith(ORIGINAL))


def undocumented(tree: ast.Module):
    """Names of the classes, functions and methods without a docstring, and "module" for the file itself."""
    if tree.body and not ast.get_docstring(tree):
        yield "module"
    pending = [("", tree)]
    while pending:
        prefix, parent = pending.pop()
        for node in parent.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                if not ast.get_docstring(node):
                    yield prefix + node.name
                if isinstance(node, ast.ClassDef):
                    pending.append((f"{prefix}{node.name}.", node))


@pytest.mark.parametrize("path", code_files())
def test_every_class_and_function_has_a_docstring(path):
    assert list(undocumented(ast.parse((PATH_REPO / path).read_text()))) == []


def test_every_option_is_explained():
    page = (PATH_REPO / "docs/options.md").read_text()
    rows = {row.split("|")[1].strip(" `"): row for row in page.splitlines() if row.startswith("| `--")}
    for action in build_parser()._actions:
        if action.dest == "help":
            continue
        option = action.option_strings[0]
        assert action.help, f"{option} has no help"
        assert option in rows, f"{option} is not in docs/options.md"
        for value in action.choices or []:
            assert f"`{value}`" in page, f"docs/options.md does not explain {option} {value}"


@pytest.mark.parametrize("text", TEXTS, ids=lambda path: str(path.relative_to(PATH_REPO)))
def test_texts_name_only_options_that_exist(text):
    runners = "".join(path.read_text() for path in (PATH_REPO / "src/run").glob("*.py"))
    known = set(FLAGS.values()) | set(re.findall(r'add_argument\("(--\w+)"', runners))
    families = {"--data_", "--model_", "--logic_", "--train_", "--output_", "--data_history"}
    assert set(OPTION.findall(text.read_text())) - known - families == set()


@pytest.mark.parametrize("text", TEXTS, ids=lambda path: str(path.relative_to(PATH_REPO)))
def test_links_lead_somewhere(text):
    """Links to files, and to the sections of the same page."""
    content = text.read_text()
    sections = {re.sub(r"[^\w\- ]", "", title.lower()).strip().replace(" ", "-")
                for title in re.findall(r"^#+ (.*)$", content, re.MULTILINE)}
    for link in re.findall(r"\]\((?!https?://)([^)\s]+)\)", content):
        file, _, section = link.partition("#")
        assert (text.parent / file).exists() if file else section in sections, link


def test_example_commands_are_accepted():
    """The commands of src.run.train_and_test in the texts have options that go together."""
    commands = []
    for text in TEXTS:
        for block in re.findall(r"```bash\n(.*?)```", text.read_text(), re.DOTALL):
            lines = block.replace("\\\n", " ").splitlines()
            commands += [line.split("src.run.train_and_test", 1)[1] for line in lines if "src.run.train_and_test" in line]
    assert len(commands) >= 6
    for command in commands:
        get_arguments(shlex.split(command, comments=True))
