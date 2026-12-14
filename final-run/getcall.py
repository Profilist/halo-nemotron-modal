"""python getcall.py <call_id> [timeout_s]: wait for a spawned call and print its result (or its error)."""
import sys, time, modal
call = modal.FunctionCall.from_id(sys.argv[1])
try:
    print("RESULT", call.get(timeout=float(sys.argv[2]) if len(sys.argv) > 2 else None), flush=True)
except Exception as e:  # noqa: BLE001
    print("ERROR", type(e).__name__, e, flush=True); sys.exit(1)
