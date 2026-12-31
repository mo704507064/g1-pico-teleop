"""MimicLite 相关的测试共用：把源码目录加进 sys.path。没有这些目录时相应的测试跳过。

    MIMICLITE_DIR            mimic-lite 源码（test_mimiclite_future_head 需要打过 future_head.patch 的那一份）
    ACTIVE_ADAPTATION_DIR    active-adaptation 源码
    ANY4HDMI_DIR             any4hdmi 的 src 目录（已安装成包时不用给）
    MIMICLITE_ORIG_DIR       没打补丁的 mimic-lite（可选：核对开关关闭时与原版逐位相同）
在已经装好 MimicLite 的训练环境里，这几个变量都不用给。
"""
import os
import sys
import types


def add_paths():
    for var in ("MIMICLITE_DIR", "ACTIVE_ADAPTATION_DIR", "ANY4HDMI_DIR"):
        d = os.environ.get(var)
        if d and d not in sys.path:
            sys.path.insert(0, d)


def stub_mjhub_if_missing():
    """mjhub 只在加载机器人模型时用到；没装时放一个空壳，让 MimicLite 的任务代码能导入。"""
    try:
        import mjhub  # noqa: F401
    except ImportError:
        m = types.ModuleType("mjhub")

        class _Ref(str):
            pass
        m.AssetReference = m.MjcfReference = _Ref
        m.resolve_asset_reference = m.resolve_mjcf_reference = lambda ref, *a, **k: (_ for _ in ()).throw(FileNotFoundError(ref))
        sys.modules["mjhub"] = m
