"""Run the pinned task image in a fresh offline local Docker container."""

from contextlib import contextmanager
import json
import subprocess
import time

from mini_adapter import checkout_task


@contextmanager
def docker_environment(image_uri, work, base_commit):
    from minisweagent.environments.docker import DockerEnvironment

    image = image_uri.removeprefix("docker://")
    if not image.startswith("swebench/") or "@sha256:" not in image:
        raise ValueError("An official digest-pinned SWE-bench image is required")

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
                subprocess.run([self.config.executable, "stop", "--time", "1", container_id],
                               capture_output=True, timeout=15, check=True)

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
        checkout_task(env, base_commit)
        yield env
    finally:
        env.cleanup()
