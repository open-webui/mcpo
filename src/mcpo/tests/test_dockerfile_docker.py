import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DOCKERFILE = REPO_ROOT / "Dockerfile"
DOCKER_CLI_DOCKERFILE = REPO_ROOT / "Dockerfile.docker"
README_PATH = REPO_ROOT / "README.md"


def _dockerfile_instructions(path: Path) -> list[str]:
    """Return non-empty, non-comment lines from a Dockerfile."""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_default_dockerfile_preserves_non_root_user():
    assert DEFAULT_DOCKERFILE.is_file()
    instructions = _dockerfile_instructions(DEFAULT_DOCKERFILE)

    from_lines = [line for line in instructions if line.upper().startswith("FROM ")]
    assert from_lines == ["FROM python:3.12-slim-bookworm"]

    user_lines = [line for line in instructions if line.upper().startswith("USER ")]
    assert user_lines, "Default Dockerfile must keep a non-root USER instruction"
    assert user_lines[-1] not in ("USER root", "USER 0")


def test_docker_cli_dockerfile_exists_and_uses_docker_cli_base():
    assert DOCKER_CLI_DOCKERFILE.is_file(), (
        "Expected a separate Dockerfile.docker for the Docker CLI variant"
    )
    instructions = _dockerfile_instructions(DOCKER_CLI_DOCKERFILE)

    from_lines = [line for line in instructions if line.upper().startswith("FROM ")]
    assert any(
        re.match(r"^FROM\s+docker:cli(?:\s+AS\s+\S+)?$", line, re.IGNORECASE)
        for line in from_lines
    ), f"Dockerfile.docker must be based on docker:cli, found: {from_lines}"


def test_docker_cli_dockerfile_installs_uv_python_node_git_and_mcpo():
    assert DOCKER_CLI_DOCKERFILE.is_file()
    content = DOCKER_CLI_DOCKERFILE.read_text(encoding="utf-8")

    # uv binary copied the same way as the main Dockerfile
    assert "ghcr.io/astral-sh/uv:latest" in content

    # Python installed via uv
    assert re.search(r"\buv\s+(?:python\s+install|venv\b.*--python)", content), (
        "Dockerfile.docker must install Python via uv"
    )

    # Node.js, npm, and git installed
    assert re.search(r"\bnodejs\b", content)
    assert re.search(r"\bnpm\b", content)
    assert re.search(r"\bgit\b", content)

    # mcpo installed via uv venv + uv sync --frozen --no-dev
    assert "ENV VIRTUAL_ENV=/app/.venv" in content
    assert "uv sync --frozen --no-dev" in content


def test_docker_cli_dockerfile_matches_default_entrypoint_cmd_and_port():
    assert DOCKER_CLI_DOCKERFILE.is_file()
    default_instructions = _dockerfile_instructions(DEFAULT_DOCKERFILE)
    variant_instructions = _dockerfile_instructions(DOCKER_CLI_DOCKERFILE)

    for directive in ("EXPOSE ", "ENTRYPOINT ", "CMD "):
        default_lines = [
            line for line in default_instructions if line.upper().startswith(directive)
        ]
        variant_lines = [
            line for line in variant_instructions if line.upper().startswith(directive)
        ]
        assert variant_lines == default_lines, (
            f"Expected {directive.strip()} in Dockerfile.docker ({variant_lines}) "
            f"to match Dockerfile ({default_lines})"
        )


def test_readme_documents_docker_cli_variant_and_socket_mount():
    readme = README_PATH.read_text(encoding="utf-8")

    assert "Dockerfile.docker" in readme
    assert "docker build -f Dockerfile.docker" in readme
    assert "/var/run/docker.sock:/var/run/docker.sock" in readme
    assert re.search(r"docker\s+daemon", readme, re.IGNORECASE), (
        "README.md should warn that mounting the Docker socket grants control "
        "over the host's Docker daemon"
    )
