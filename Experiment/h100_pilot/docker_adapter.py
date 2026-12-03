"""Run the pinned task image in a fresh offline local Docker container."""

from contextlib import contextmanager
import json
import subprocess
import time

from mini_adapter import checkout_task


@contextmanager
def offline_environment(image_uri, work):
    from minisweagent.environments.docker import DockerEnvironment

    image = image_uri.removeprefix("docker://")
    if not image.startswith(("swebench/", "python@sha256:")) or "@sha256:" not in image:
        raise ValueError("An official digest-pinned benchmark image is required")

    class OfflineDockerEnvironment(DockerEnvironment):
        def execute(self, action, cwd="", *, timeout=None):
            start = time.monotonic_ns()
            try:
                return super().execute(action, cwd, timeout=timeout)
            finally:
                with (work / "tools.jsonl").open("a") as stream:
                    print(json.dumps({"start_ns": start, "end_ns": time.monotonic_ns()}), file=stream)

        def cleanup(self):
            if self.container_id is not None:
                container_id = self.container_id
                self.container_id = None
                command = [self.config.executable, "stop", "--time", "1", container_id]
                stopped = subprocess.run(command, capture_output=True, text=True, timeout=15)
                if stopped.returncode and f"No such container: {container_id}" not in stopped.stderr:
                    raise subprocess.CalledProcessError(stopped.returncode, command, stopped.stdout, stopped.stderr)

    env = OfflineDockerEnvironment(
        image=image, cwd="/testbed", timeout=60, executable="docker", container_timeout="30m",
        env={"PAGER": "cat", "MANPAGER": "cat"},
        run_args=["--rm", "--pull=never", "--platform=linux/amd64", "--network=none",
                  "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=128", "--cpus=2",
                  "--memory=4g", "--entrypoint=/usr/bin/env"],
    )
    try:
        isolation = env.execute({"command": 'test "$(wc -l </proc/net/route)" -eq 1'})
        if isolation["returncode"]:
            raise RuntimeError("The Docker task container failed the offline route check")
        yield env
    finally:
        env.cleanup()


@contextmanager
def docker_environment(image_uri, work, base_commit, *, agent_view=False):
    if not image_uri.startswith("docker://swebench/"):
        raise ValueError("Expected a SWE-bench evaluation image")
    with offline_environment(image_uri, work) as env:
        checkout_task(env, base_commit)
        if agent_view:
            # The evaluation image may contain branches beyond the registered issue.
            baseline = env.execute({"command": (
                "git ls-files -z >/tmp/registered-files && rm -rf .git && git init -q && "
                "xargs -0 git add -f -- </tmp/registered-files && "
                "git -c user.name=Benchmark -c user.email=benchmark@localhost "
                "-c core.hooksPath=/dev/null commit -qm 'Registered base tree'"
            )})
            if baseline["returncode"]:
                raise RuntimeError("Could not isolate the agent-visible repository history")
        yield env
