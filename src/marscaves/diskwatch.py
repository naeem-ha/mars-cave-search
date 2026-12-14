"""Watch the Windows System log for trouble on the USB data drive (resets and retried I/O).

The E: SSD logged USB resets (UASPStor 129) and retried I/O (disk 153) on 2026-12-06 under load, so every
step that touches it checks this log and stops at the first new reset.
"""
import re
import subprocess
from datetime import datetime, timezone

QUERY = ("*[System[TimeCreated[@SystemTime>'{ts}'] and "
         "((Provider[@Name='UASPStor'] and EventID=129) or "
         "(Provider[@Name='disk'] and (EventID=153 or EventID=7 or EventID=11 or EventID=51)))]]")


def now_utc():
    return datetime.now(timezone.utc)


def usb_events_since(t_utc, disk_number=2):
    """Count resets and disk warnings logged after t_utc. Disk warnings are limited to the given disk."""
    ts = t_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    r = subprocess.run(["wevtutil", "qe", "System", "/q:" + QUERY.format(ts=ts), "/f:text"],
                       capture_output=True, text=True, timeout=60)
    events = [e for e in r.stdout.split("Event[") if "Source:" in e]
    resets = sum(1 for e in events if re.search(r"Source:\s*UASPStor", e))
    disk = [e for e in events if re.search(r"Source:\s*disk", e) and f"Disk {disk_number} " in e]
    retries = sum(1 for e in disk if re.search(r"Event ID:\s*153", e))
    errors = len(disk) - retries
    return {"resets": resets, "retries": retries, "errors": errors}


class DiskWatch:
    """Raise if the drive logs a reset, a hard disk error, or more than max_retries retried operations."""

    def __init__(self, max_retries=5, disk_number=2):
        self.t0 = now_utc()
        self.max_retries = max_retries
        self.disk_number = disk_number
        self.last = {"resets": 0, "retries": 0, "errors": 0}

    def check(self, where=""):
        ev = usb_events_since(self.t0, self.disk_number)
        self.last = ev
        if ev["resets"] or ev["errors"] or ev["retries"] > self.max_retries:
            raise DriveTrouble(f"E: drive trouble {where}: {ev}")
        return ev


class DriveTrouble(RuntimeError):
    pass
