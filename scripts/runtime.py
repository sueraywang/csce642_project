"""Set process-local native library paths before any simulator import."""
import os
from pathlib import Path
import sys
import sysconfig


def bootstrap(backend="ovphysx", legacy=False):
    root = Path(__file__).resolve().parents[1]
    paths = []
    if sys.platform == "linux" and Path("/usr/lib/wsl/lib").exists():
        # WSL exposes libcuda.so here, while ldconfig usually lists only .so.1.
        # PhysX opens the unversioned name; the path must exist at process start.
        paths.append("/usr/lib/wsl/lib")
    if backend == "isaac":
        paths += [str(root/".native/usr/lib/x86_64-linux-gnu"), str(root/".native-conda/lib")]
    additions = {}
    if legacy:
        nvrtc = Path(sysconfig.get_paths()["purelib"])/"nvidia/cuda_nvrtc/lib"
        if not nvrtc.exists():
            nvrtc = root/".venv-legacy/lib/python3.8/site-packages/nvidia/cuda_nvrtc/lib"
        paths = [str(nvrtc), str(Path(sys.base_prefix)/"lib"), *paths]
        compiler = nvrtc/"libnvrtc.so.11.2"
        if compiler.exists():
            additions["LD_PRELOAD"] = str(compiler)
        additions["PATH"] = str(Path(sys.executable).parent)+os.pathsep+os.environ.get("PATH", "")
        additions["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    existing = os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    merged = list(dict.fromkeys([p for p in paths+existing if p]))
    if merged:
        additions["LD_LIBRARY_PATH"] = os.pathsep.join(merged)
    changed = any(os.environ.get(k) != v for k, v in additions.items())
    if changed and os.environ.get("COMPOSITE_RUNTIME_READY") != "1":
        environment = dict(os.environ, **additions, COMPOSITE_RUNTIME_READY="1")
        os.execve(sys.executable, [sys.executable, *sys.argv], environment)
