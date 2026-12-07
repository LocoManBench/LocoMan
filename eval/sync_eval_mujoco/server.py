"""Close the model subprocess owned by this evaluator."""
import ctypes
import os
import signal
import subprocess


def set_parent_death_signal(owner_pid, signum):
    """Tie a managed Linux child to the parent that launched it."""
    if owner_pid is None:
        return
    if ctypes.CDLL(None, use_errno=True).prctl(1, signum, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "Cannot set parent-death signal")
    # Also cover the interval between spawning this process and arming the signal.
    if os.getppid() != int(owner_pid):
        raise SystemExit("Evaluation parent exited before child startup")


class ManagedServer:
    """Only own this newly created process group; never stop an existing server."""
    def __init__(self, args, output):
        self.process = None
        self.log = (output / "gr00t.log").open("w")
        self.args = args

    def close(self):
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
        self.log.close()
