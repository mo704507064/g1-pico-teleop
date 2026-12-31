import hashlib, io, os, sys, tarfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import unpack_motion_set as U


def clip(n=60, **k):
    b = io.BytesIO(); q = np.zeros((n, 1, 4), "f4"); q[..., 0] = 1; np.savez(b, **{**dict(fps=np.array([50.0]), joint_pos=np.zeros((n, 29), "f4"), body_pos_w=np.zeros((n, 1, 3), "f4"), body_quat_w=q), **k}); return b.getvalue()


def pack(p, files, link=None):
    with tarfile.open(p, "w") as t:
        for n, b in files.items():
            i = tarfile.TarInfo(n); i.size = len(b); t.addfile(i, io.BytesIO(b))
        if link:
            i = tarfile.TarInfo(link); i.type = tarfile.SYMTYPE; i.linkname = "/etc/passwd"; t.addfile(i)
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_good_pack_and_clips_already_there(tmp_path):
    s = pack(tmp_path / "a.tar", {"motion_set/lists/policy.txt": "x\ny\n".encode(), "motion_set/README.md": b"hi", "motion_set/table.csv": b"", "motion_set/extra/x.npz": clip()}); (tmp_path / "r" / "clips").mkdir(parents=True); (tmp_path / "r" / "clips" / "y.npz").write_bytes(clip())
    U.main([str(tmp_path / "a.tar"), "--sha256", s, "--roto", str(tmp_path / "r"), "--out", str(tmp_path / "o")]); assert sorted(os.listdir(tmp_path / "o" / "policy")) == ["x.npz", "y.npz"] and np.load(tmp_path / "o" / "policy" / "x.npz")["joint_pos"].shape == (60, 29)


@pytest.mark.parametrize("files,link", [({"motion_set/run.sh": b"x"}, None), ({"motion_set/extra/../../x.npz": b""}, None), ({"motion_set/extra/x.npz": clip(joint_pos=np.full((60, 29), np.nan, "f4"))}, None), ({}, "motion_set/extra/x.npz"), ({}, None), ({"motion_set/lists/policy.txt": b"x\nz\n", "motion_set/extra/x.npz": clip()}, None)])
def test_bad_packs_leave_nothing_to_train_on(tmp_path, files, link):
    s = pack(tmp_path / "a.tar", files, link)
    with pytest.raises(SystemExit):
        U.main([str(tmp_path / "a.tar"), "--sha256", s, "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists() and not (tmp_path / "o.part").exists()


def test_wrong_checksum(tmp_path):
    pack(tmp_path / "a.tar", {"motion_set/lists/policy.txt": b"x\n"})
    with pytest.raises(SystemExit):
        U.main([str(tmp_path / "a.tar"), "--sha256", "0" * 64, "--out", str(tmp_path / "o")])
