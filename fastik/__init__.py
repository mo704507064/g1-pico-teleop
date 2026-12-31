"""fastik：用阻尼最小二乘直接求解 GMR 的那个重定向优化问题，代替 mink + 二次规划的逐步迭代。只依赖 numpy 和 mujoco。"""
from .solver import FastIK, SolveInfo  # noqa: F401
