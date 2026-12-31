import hashlib
import io
import os
import sys
import tarfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import unpack_roto as U


def _clip(**k):
    n = 5; d = dict(fps=np.array([50.0]), joint_pos=np.zeros((n, 29), np.float32), body_pos_w=np.zeros((n, 1, 3), np.float32), body_quat_w=np.tile(np.float32([1, 0, 0, 0]), (n, 1, 1))); d.update(k); b = io.BytesIO(); np.savez(b, **d); return b.getvalue()


def _tar(p, files, link=None):
    with tarfile.open(p, "w") as t:
        for n, b in files.items():
            i = tarfile.TarInfo(n); i.size = len(b); t.addfile(i, io.BytesIO(b))
        if link:
            i = tarfile.TarInfo(link); i.type = tarfile.SYMTYPE; i.linkname = "/etc/passwd"; t.addfile(i)
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


BASE = {f"r/lists/{x}.txt": b"a\n" for x in ("all", "t3", "t4", "holdout")} | {"r/README.md": b"x"}


def test_good(tmp_path):
    s = _tar(tmp_path / "x.tar", {"r/clips/a.npz": _clip(), **BASE}); U.main([str(tmp_path / "x.tar"), "--sha256", s, "--out", str(tmp_path / "o")])
    assert (tmp_path / "o/.done").exists() and (tmp_path / "o/lib_t4/a.npz").resolve() == (tmp_path / "o/clips/a.npz").resolve()


@pytest.mark.parametrize("extra,link", [({"r/clips/b.sh": b"x"}, None), ({"r/../../b.npz": b"x"}, None), ({"r/clips/b.npz": _clip(joint_pos=np.array([print], dtype=object))}, None), ({"r/clips/b.npz": _clip(joint_pos=np.full((5, 29), np.nan, np.float32))}, None), ({}, "r/clips/b.npz"), ({"r/lists/t4.txt": b"a\nzz\n"}, None)])
def test_bad(tmp_path, extra, link):
    s = _tar(tmp_path / "x.tar", {"r/clips/a.npz": _clip(), **BASE, **extra}, link)
    with pytest.raises(SystemExit):
        U.main([str(tmp_path / "x.tar"), "--sha256", s, "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()


def test_wrong_hash(tmp_path):
    _tar(tmp_path / "x.tar", {"r/clips/a.npz": _clip(), **BASE})
    with pytest.raises(SystemExit):
        U.main([str(tmp_path / "x.tar"), "--sha256", "0" * 64, "--out", str(tmp_path / "o")])
