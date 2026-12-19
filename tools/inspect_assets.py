"""Dump physics-relevant Unity asset data from the Chess On Ice build.

Usage: python -I tools/inspect_assets.py "<path to .app>/Contents/Resources/Data"

Prints the PhysicsManager settings, the TimeManager fixed timestep, and every
Rigidbody / SphereCollider / PhysicMaterial found (with their GameObject names),
so the engine's physics replica can be checked against the real values.
"""
import sys
from pathlib import Path

import UnityPy

INTERESTING = {"PhysicsManager", "TimeManager", "Rigidbody", "SphereCollider",
               "CapsuleCollider", "MeshCollider", "BoxCollider", "PhysicMaterial"}


def owner_name(obj):
    try:
        go = obj.m_GameObject.read()
        return go.m_Name
    except Exception:
        return "?"


def main(data_dir: str) -> None:
    data = Path(data_dir)
    files = [data / n for n in ("globalgamemanagers", "globalgamemanagers.assets",
                                "resources.assets", "sharedassets0.assets", "level0")]
    for f in files:
        if not f.exists():
            continue
        env = UnityPy.load(str(f))
        for obj in env.objects:
            t = obj.type.name
            if t not in INTERESTING:
                continue
            tree = obj.read_typetree()
            name = tree.get("m_Name") or ""
            if t in ("Rigidbody", "SphereCollider", "CapsuleCollider", "MeshCollider", "BoxCollider"):
                name = owner_name(obj.read())
            keep = {k: v for k, v in tree.items()
                    if not isinstance(v, (list, dict)) or k in ("m_Gravity", "m_Center", "m_Material")}
            print(f"[{f.name}] {t} '{name}': {keep}")


if __name__ == "__main__":
    main(sys.argv[1])
