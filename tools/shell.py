import subprocess


def run_command(command):
    result = subprocess.run(
        command,
        shell=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    output = result.stdout.strip()
    error = result.stderr.strip()

    if result.returncode != 0:
        return error or f"Command failed with exit code {result.returncode}"

    return output
