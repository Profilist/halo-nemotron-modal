
# Step-1 expert co-selection (pairs/pair_counts.py), appended to job_driver.USERCUSTOMIZE. With
# RECORD_PAIR_COUNTS=<dir> set, once halo.distributed.expert_parallel.moe_layer.balancing_bias has executed,
# pair_counts.install() wraps its EPBalancingBiasMixin._record_expert_load. pair_counts.py loads from PAIR_COUNTS_SRC
# (default /job/pairs/pair_counts.py) by path, so sys.path is left alone. If the install fails, the launch runs without
# pairs and says so.
import os as _pc_os, sys as _pc_sys
if _pc_os.environ.get("RECORD_PAIR_COUNTS"):
    import importlib.abc as _pc_abc, importlib.util as _pc_util

    class _PairCountsHook(_pc_abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "halo.distributed.expert_parallel.moe_layer.balancing_bias":
                return None
            _pc_sys.meta_path.remove(self)
            spec = _pc_util.find_spec(name)
            if spec is None or spec.loader is None:
                return None
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                try:
                    source = _pc_os.environ.get("PAIR_COUNTS_SRC", "/job/pairs/pair_counts.py")
                    found = _pc_util.spec_from_file_location("pair_counts", source)
                    pair_counts = _pc_util.module_from_spec(found)
                    _pc_sys.modules["pair_counts"] = pair_counts
                    found.loader.exec_module(pair_counts)
                    pair_counts.install(module, _pc_os.environ["RECORD_PAIR_COUNTS"])
                except Exception as error:  # noqa: BLE001
                    print(f"[pair_counts] not installed, running without pairs: {type(error).__name__}: {error}",
                          file=_pc_sys.stderr, flush=True)

            spec.loader.exec_module = exec_module
            return spec

    _pc_sys.meta_path.insert(0, _PairCountsHook())
