"""Stirrup code-exec provider that runs in an instance image *as it is*.

Stirrup's stock `DockerCodeExecToolProvider` bind-mounts an empty host temp dir over
`working_dir`, which would hide the repo checkout baked into each SWE-Ristretto
instance image at /workspace/repo. This subclass starts the container with NO mount,
keeps the image's own filesystem, and implements the file primitives through
`docker exec` / `put_archive` instead of the host directory.

Requires the Stirrup venv (Python >= 3.12) with `stirrup[docker]` installed.
"""
from __future__ import annotations

import io
import logging
import posixpath
import tarfile

from anyio import to_thread
from stirrup.tools.code_backends.base import SHELL_TIMEOUT, CodeExecToolProvider, CommandResult
from stirrup.tools.code_backends.docker import DockerCodeExecToolProvider

import docker
from docker.errors import NotFound

logger = logging.getLogger(__name__)


class RepoDockerCodeExecToolProvider(DockerCodeExecToolProvider):
    """Run commands inside `image` with its working dir untouched (no bind mount)."""

    def __init__(
        self,
        image: str,
        *,
        working_dir: str = "/workspace/repo",
        setup_files: dict[str, bytes] | None = None,
        setup_cmds: list[str] | None = None,
        shell_timeout: int = SHELL_TIMEOUT,
    ) -> None:
        """
        Args:
            image: Image reference (pulled if not present locally).
            working_dir: Directory commands run in (the repo checkout).
            setup_files: {absolute container path: bytes} written right after start.
            setup_cmds: Shell commands run (in working_dir) after the files are written.
        """
        super().__init__(image, is_dockerfile=False, working_dir=working_dir, shell_timeout=shell_timeout)
        self._setup_files = setup_files or {}
        self._setup_cmds = setup_cmds or []

    async def __aenter__(self):
        self._client = await to_thread.run_sync(docker.from_env)
        client = self._client
        image = await self._prepare_image()
        self._container = await to_thread.run_sync(
            lambda: client.containers.run(
                image,
                command="tail -f /dev/null",
                detach=True,
                working_dir=self._working_dir,
                remove=False,
            )
        )
        logger.info("Started container: %s (image: %s)", self._container.short_id, image)
        for path, content in self._setup_files.items():
            await self.write_file_bytes(path, content)
        for cmd in self._setup_cmds:
            res = await self._run_command_unchecked(cmd, timeout=300)
            if res.exit_code != 0:
                logger.warning("setup command failed (rc=%s): %s\n%s", res.exit_code, cmd[:120], res.stderr[-500:])
        return self.get_code_exec_tool()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        container, self._container = self._container, None
        if container is not None:
            try:
                # force-remove kills PID 1 (tail ignores SIGTERM, so stop() would wait 10s).
                await to_thread.run_sync(lambda: container.remove(force=True))
            except NotFound:
                pass
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to remove container: %s", exc)
        client, self._client = self._client, None
        if client is not None:
            try:
                await to_thread.run_sync(client.close)
            except Exception:  # noqa: BLE001
                pass

    # ---- file primitives, via exec / put_archive (no host mount) -----------------

    def _abs(self, path: str) -> str:
        return path if path.startswith("/") else posixpath.join(self._working_dir, path)

    async def _exec(self, argv: list[str]) -> tuple[int, bytes, bytes]:
        if self._container is None:
            raise RuntimeError("ExecutionEnvironment not started.")
        container = self._container
        res = await to_thread.run_sync(
            lambda: container.exec_run(cmd=argv, workdir=self._working_dir, demux=True)
        )
        out, err = res.output
        return res.exit_code, out or b"", err or b""

    async def read_file_bytes(self, path: str) -> bytes:
        code, out, _ = await self._exec(["cat", "--", self._abs(path)])
        if code != 0:
            raise FileNotFoundError(f"File not found: {path}")
        return out

    async def write_file_bytes(self, path: str, content: bytes) -> None:
        if self._container is None:
            raise RuntimeError("ExecutionEnvironment not started.")
        container = self._container
        full = self._abs(path)
        parent, name = posixpath.split(full)
        await self._exec(["mkdir", "-p", parent])
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(content))
        data = buf.getvalue()
        await to_thread.run_sync(lambda: container.put_archive(parent, data))

    async def file_exists(self, path: str) -> bool:
        code, _, _ = await self._exec(["test", "-f", self._abs(path)])
        return code == 0

    async def is_directory(self, path: str) -> bool:
        code, _, _ = await self._exec(["test", "-d", self._abs(path)])
        return code == 0

    async def list_files(self, path: str) -> list[str]:
        code, out, _ = await self._exec(["bash", "-c", 'cd "$1" && find . -type f', "_", self._abs(path)])
        if code != 0:
            return []
        return [line[2:] for line in out.decode("utf-8", "replace").splitlines() if line.startswith("./")]

    # ---- transfer helpers: use the generic primitive-based versions --------------
    save_output_files = CodeExecToolProvider.save_output_files
    upload_files = CodeExecToolProvider.upload_files
    output_source_roots = CodeExecToolProvider.output_source_roots
    resolve_output_source = CodeExecToolProvider.resolve_output_source
    output_destination_identity = CodeExecToolProvider.output_destination_identity


__all__ = ["RepoDockerCodeExecToolProvider", "CommandResult"]
