import json
import os
from pathlib import Path
import shutil
import subprocess


def test_container_wrapper_chooses_scratch_python_and_preserves_gpu_request(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cluster = tmp_path/"cluster"
    (cluster/"images").mkdir(parents=True)
    shutil.copy(root/"cluster/run_container.sh", cluster/"run_container.sh")
    (cluster/"images/port.sif").touch()
    binary = tmp_path/"bin"
    binary.mkdir()
    mock = binary/"singularity"
    mock.write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys
pathlib.Path(os.environ["MOCK_CONTAINER_LOG"]).write_text(json.dumps({
    "args": sys.argv[1:],
    "library": os.environ.get("SINGULARITYENV_LD_LIBRARY_PATH"),
    "pythonpath": os.environ.get("SINGULARITYENV_PYTHONPATH")}))
''')
    mock.chmod(0o755)
    log = tmp_path/"container.json"
    env = dict(os.environ, PATH=str(binary)+os.pathsep+os.environ["PATH"],
               MOCK_CONTAINER_LOG=str(log), COMPOSITE_JOB_TMP=str(tmp_path/"jobtmp"))
    command = ["bash", str(cluster/"run_container.sh"), "port"]
    subprocess.run([*command, "-c", "print(1)"], env=env, check=True)
    data = json.loads(log.read_text())
    assert data["args"][-3:] == ["python", "-c", "print(1)"]
    assert "--nv" not in data["args"]
    (tmp_path/".runtime").mkdir()
    (tmp_path/".runtime/base-images").touch()
    result = subprocess.run([*command, "-c", "print(1)"], env=env, capture_output=True)
    assert result.returncode == 2
    venv = tmp_path/".venv-cluster-port/bin"
    venv.mkdir(parents=True)
    # Container-created venv links do not resolve in the host filesystem.
    (venv/"python").symlink_to(tmp_path/"container-only/usr/local/bin/python3.12")
    assert (venv/"python").is_symlink()
    assert not (venv/"python").exists()
    (tmp_path/".runtime/port.ready").touch()
    subprocess.run([*command, "--gpu", "-u", "scripts/train.py"], env=env, check=True)
    data = json.loads(log.read_text())
    assert "--nv" in data["args"]
    assert data["args"][-3:] == ["/project/.venv-cluster-port/bin/python", "-u", "scripts/train.py"]
    assert "/.singularity.d/libs" in data["library"]
    assert "/project/src" in data["pythonpath"]


def test_installer_requires_allocated_compute_session(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cluster = tmp_path/"cluster"
    cluster.mkdir()
    shutil.copy(root/"cluster/setup_base_runtime.sh", cluster/"setup_base_runtime.sh")
    env = dict(os.environ)
    env.pop("SLURM_JOB_ID", None)
    result = subprocess.run(["bash", str(cluster/"setup_base_runtime.sh"), "port"],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 2
    assert "allocated CPU compute" in result.stdout
