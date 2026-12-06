import shutil

from pathlib import Path
from typing import Literal

CLAUDE_CONFIG_DIRECTORY = ".claude"

Placement = Literal["copy", "link"]

CONCEPTS_DIRECTORY = "concepts"


def claude_skills_dir(root: Path) -> Path | None:
    """
    Return the skills directory Claude Code reads under ``root``, if it is configured there.

    The directory is returned only when ``root/.claude`` already exists. Nothing is written into a
    harness the user has not installed, so a machine without Claude Code gets nothing rather than a
    stray configuration tree.

    Parameters
    ----------
    root : Path
        Home directory for a user-scoped install, or a project directory for a project-scoped one.

    Returns
    -------
    skills_dir : Path or None
        Where skills belong, or None when Claude Code is not configured under ``root``.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.skills import claude_skills_dir

        target = claude_skills_dir(Path.home())
    """
    config = root / CLAUDE_CONFIG_DIRECTORY

    return config / "skills" if config.is_dir() else None


def install_skill(
    source: Path, target: Path, docs: Path | None = None, *, placement: Placement, force: bool = False
) -> str:
    """
    Place one skill, leaving anything already there alone unless ``force``.

    ``target`` is a directory holding each entry of the skill and a ``concepts/`` directory of the
    concept pages, each one either copied or linked back to its source. A link follows every edit
    to the source and suits a checkout. A copy keeps working when the package is upgraded or
    removed and suits an installed package.

    Parameters
    ----------
    source : Path
        The bundled skill directory to copy.
    target : Path
        Where the skill should land.
    docs : Path or None, optional
        Directory of concept pages to copy in, as :func:`climate_risk.skills.bundle.docs_source`
        returns. Default None, which installs the skill without them.
    placement : {"copy", "link"}
        Whether each file is copied or linked to its source.
    force : bool, optional
        Replace ``target`` if something is already there, discarding it. Default False.

    Returns
    -------
    report : str
        One line saying what happened, for printing.

    Examples
    --------
    Copy one skill and the concept pages into a project:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.skills import available_skills, docs_source, install_skill

        skill = available_skills()[0]
        target = Path("proj/.claude/skills") / skill.name
        print(install_skill(skill, target, docs=docs_source(), placement="copy"))
    """
    if target.exists() or target.is_symlink():
        if not force:
            return f"skip  {target.name}  (exists; pass --force to replace)"

        # A symlink is unlinked, never followed: rmtree through one deletes what it points at.
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        else:
            target.unlink()

    place = _link if placement == "link" else _copy
    target.mkdir(parents=True)
    for entry in sorted(source.iterdir()):
        place(entry, target / entry.name)

    if docs is None:
        return f"install  {target.name}  ({placement}, concept pages not found)"

    concepts = target / CONCEPTS_DIRECTORY
    concepts.mkdir(exist_ok=True)
    # Only the markdown pages. The toctree beside them is Sphinx plumbing, and carries directives
    # that mean nothing to a reader who is not a browser.
    pages = sorted(docs.glob("*.md"))
    for page in pages:
        place(page, concepts / page.name)

    return f"install  {target.name}  ({placement}, +{len(pages)} concept pages)"


def _copy(source: Path, target: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)


def _link(source: Path, target: Path) -> None:
    target.symlink_to(source.resolve())


def install_all(
    skills: list[Path], skills_dir: Path, docs: Path | None = None, *, placement: Placement, force: bool = False
) -> list[str]:
    """
    Install every skill into ``skills_dir``.

    Parameters
    ----------
    skills : list of Path
        The skill directories to install.
    skills_dir : Path
        Directory the skills are written into.
    docs : Path or None, optional
        Directory of concept pages to place in each skill. Default None.
    placement : {"copy", "link"}
        Whether each file is copied or linked to its source.
    force : bool, optional
        Replace entries that already exist. Default False.

    Returns
    -------
    reports : list of str
        One line per skill, in the order they were installed.

    Examples
    --------
    Copy every bundled skill into a project and print what happened to each:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.skills import available_skills, docs_source, install_all

        skills_dir = Path("proj/.claude/skills")
        for line in install_all(available_skills(), skills_dir, docs=docs_source(), placement="copy"):
            print(line)
    """
    return [
        install_skill(skill, skills_dir / skill.name, docs=docs, placement=placement, force=force) for skill in skills
    ]
