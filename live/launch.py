"""Start work on the deployed app. Everything runs on Modal, so it survives this machine disconnecting.
Relaunching resumes: finished instances are skipped.

modal deploy live/modal_app.py                       # once, and after every change to live/ or src/
python live/launch.py run verified 8 16 [tag] [component]   # one benchmark (sharded)
python live/launch.py smoke [n]                      # each component on the first n Verified instances (tags smoke_*)
python live/launch.py queue <name>                   # a named queue in QUEUES (live/modal_app.py), both lanes
modal volume get --force cs593-runs _queue_status.json .    # queue progress
"""

import sys

import modal


def fn(name):
    return modal.Function.from_name("cs593-codescout", name)


cmd = sys.argv[1]
if cmd == "run":
    bench, shards, workers = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    tag = sys.argv[5] if len(sys.argv) > 5 else f"codescout4b_{bench}"
    component = sys.argv[6] if len(sys.argv) > 6 else ""
    call = fn("run_sharded").spawn(bench, tag, shards, workers, component)
elif cmd == "smoke":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    for comp in ("retry", "annotate", "outline"):
        call = fn("run_sharded").spawn("verified", f"smoke_{comp}", 1, n, comp, n)
        print(f"spawned smoke_{comp}: {call.object_id}")
    sys.exit(0)
elif cmd == "queue":
    call = fn("run_queue").spawn(sys.argv[2])
else:
    sys.exit(__doc__)
print(f"spawned {cmd}: {call.object_id}")
