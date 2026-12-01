#!/usr/bin/env python3
"""Make an isolated upstream copy with syntax-only PyTorch 1.12 compatibility."""
import hashlib
import json
from pathlib import Path
import re
import shutil


def main():
    source = Path("third_party/CompositeMotion").resolve()
    output = Path("third_party/CompositeMotion_legacy").resolve()
    output.mkdir(parents=True, exist_ok=True)
    changes = {}
    for path in [*source.glob("*.py"), source/"LICENSE"]:
        text = path.read_text()
        modified, count = re.subn(r"@torch\.no_grad\s*\n", "@torch.no_grad()\n", text)
        index_fixes = modified.count(".to(torch.int)") if path.name == "ref_motion.py" else 0
        if path.name == "ref_motion.py":
            modified = modified.replace(".to(torch.int)", ".to(torch.long)")
        (output/path.name).write_text(modified)
        changes[path.name] = {"no_grad_decorator_fixes": count, "index_dtype_fixes": index_fixes,
            "original_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "patched_sha256": hashlib.sha256(modified.encode()).hexdigest()}
    for name in ("assets", "config"):
        target = output/name
        if not target.exists():
            target.symlink_to(source/name, target_is_directory=True)
    (output/"compatibility.json").write_text(json.dumps(changes, indent=2)+"\n")
    print(output)


if __name__ == "__main__":
    main()
