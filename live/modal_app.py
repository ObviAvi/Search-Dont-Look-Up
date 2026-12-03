"""Live CodeScout eval on Modal: vLLM on one GPU + CodeScout's own eval harness on CPU.

Reproduces the released CodeScout-4B runs (Verified function F1 36.78) with the authors' setup:
  harness   github.com/adityasoni9998/benchmarks @ 7cf83b8 (branch agentic_code_search), OpenHands SDK @ 85ecfd9
  prompts   system_prompt_custom_finish_6turns.j2 + file_module_custom_finish.j2 (matches the released trajectories)
  tools     terminal, localization_finish; --max-iterations 15; no reminder
  sampling  temperature 0.7, top-k 20, top-p 0.8 (paper section 4.2; also the model's generation_config)
  serving   vLLM 0.10.2 (the fork's pin), hermes tool parser, 131072 max context (paper: 132K)
  cap       2048 output tokens per response (ours; released responses max 375, so it only cuts runaways)

One change to the harness: repos are cloned from bare mirrors in a Modal volume (`git clone --shared
--no-checkout`, then the same `git checkout <base_commit>`) instead of from GitHub per instance. The agent sees
the same tree at the same path pattern (/tmp/testbed/<uuid>/<owner>_<repo>_<instance_id>).

modal run --detach live/modal_app.py --bench verified --n 10    # smoke test on 10 sampled instances
Long runs: `modal deploy live/modal_app.py`, then `python live/launch.py verified 8 16` (8 shards x 16 episodes;
vLLM scales out to up to 8 GPUs at 16 requests each). A `modal run` app is cancelled when the local client loses its connection,
even with --detach; a spawned call on a deployed app isn't.
Outputs land in the `cs593-runs` volume (modal volume get cs593-runs <tag> data/live/). Reruns with the same tag
resume: the harness skips instances already in output.jsonl.
"""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

MODEL = "OpenHands/CodeScout-4B"
SERVED = "codescout-4b"
GPU = "L40S"
FORK = "https://github.com/adityasoni9998/benchmarks.git"
FORK_SHA = "7cf83b841010d1cc939745a155dc53d99ff8bf22"
DATASETS = {"verified": "adityasoni17/SWE-bench_Verified-code-search",
            "pro": "adityasoni17/SWE-bench_Pro-code-search"}
REPOS = ["django/django", "sympy/sympy", "sphinx-doc/sphinx", "matplotlib/matplotlib", "scikit-learn/scikit-learn",
         "astropy/astropy", "pydata/xarray", "pytest-dev/pytest", "pylint-dev/pylint", "psf/requests",
         "mwaskom/seaborn", "pallets/flask", "ansible/ansible", "internetarchive/openlibrary",
         "qutebrowser/qutebrowser"]
ACS = "/root/oh-benchmarks/benchmarks/agentic_code_search"

app = modal.App("cs593-codescout")
hf_cache = modal.Volume.from_name("cs593-hf-cache", create_if_missing=True)
repos_vol = modal.Volume.from_name("cs593-repos", create_if_missing=True)
runs_vol = modal.Volume.from_name("cs593-runs", create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.10.2", "transformers==4.57.3", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


def _patch_clone():
    p = Path(f"{ACS}/run_infer.py")
    src = p.read_text()
    old_url = 'repo_url = f"https://github.com/{repo_name}.git"'
    old_cmd = 'f"git clone {repo_url} {repo_dir}"'
    assert src.count(old_url) == 1 and src.count(old_cmd) == 1
    src = src.replace(old_url, "repo_url = f\"/repos/{repo_name.replace('/', '__')}.git\"")
    src = src.replace(old_cmd, 'f"git clone --shared --no-checkout {repo_url} {repo_dir}"')
    p.write_text(src)


def _patch_components():
    p = Path(f"{ACS}/run_infer.py")
    src = p.read_text()
    anchor = "register_tool(LocalizationFinishTool.name, LocalizationFinishTool)\n"
    assert src.count(anchor) == 1
    p.write_text(src.replace(anchor, anchor + "import cs593_components  # noqa: E402,F401  (CS593_COMPONENT)\n"))


harness_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "tmux", "curl", "ca-certificates")
    .run_commands(
        "curl -sL https://github.com/BurntSushi/ripgrep/releases/download/15.1.0/"
        "ripgrep-15.1.0-x86_64-unknown-linux-musl.tar.gz | tar xz -C /tmp"
        " && mv /tmp/ripgrep-15.1.0-x86_64-unknown-linux-musl/rg /usr/local/bin/rg && rg --version",
        "pip install uv==0.8.13",
        f"git clone -q {FORK} /root/oh-benchmarks && cd /root/oh-benchmarks && git checkout -q {FORK_SHA}"
        " && git submodule update --init --recursive -q",
        "cd /root/oh-benchmarks && uv sync --frozen",
    )
    .run_function(_patch_clone)
    .run_function(_patch_components)
    # Part C components (live/cs593_components.py) and our checker, imported by the patched run_infer.py.
    .add_local_dir(Path(__file__).resolve().parent.parent / "src", "/root/cs593/src", copy=True,
                   ignore=["__pycache__"])
    .add_local_file(Path(__file__).resolve().parent / "cs593_components.py", "/root/cs593/cs593_components.py",
                    copy=True)
    .add_local_dir(Path(__file__).resolve().parent / "prompts", "/root/cs593/prompts", copy=True)
)


@app.function(image=vllm_image, gpu=GPU, volumes={"/root/.cache/huggingface": hf_cache},
              scaledown_window=5 * 60, timeout=24 * 3600, max_containers=10)  # account GPU limit is 10
# Hard cap on in-flight requests per GPU. At up to 48 per L40S, ~24% of episodes got malformed tool calls
# (vs <1% at 16), likely from KV-cache pressure; Modal adds replicas (up to max_containers) instead.
@modal.concurrent(max_inputs=12)
@modal.web_server(port=8000, startup_timeout=30 * 60)
def serve():
    subprocess.Popen(_vllm_cmd(MODEL, SERVED))


def _vllm_cmd(model: str, served: str) -> list[str]:
    return ["vllm", "serve", model, "--served-model-name", served, "--host", "0.0.0.0", "--port", "8000",
            "--max-model-len", "131072", "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
            "--gpu-memory-utilization", "0.92"]


# Base model for the generalization runs: Qwen3-4B-Instruct-2507, CodeScout-4B's starting point. Same size, GPU,
# per-GPU cap, prompt (6 turns) and sampling as in the released `qwen3_4b_instruct` runs.
@app.function(image=vllm_image, gpu=GPU, volumes={"/root/.cache/huggingface": hf_cache},
              scaledown_window=5 * 60, timeout=24 * 3600, max_containers=10)
@modal.concurrent(max_inputs=12)
@modal.web_server(port=8000, startup_timeout=30 * 60)
def serve_qwen4b():
    subprocess.Popen(_vllm_cmd("Qwen/Qwen3-4B-Instruct-2507", "qwen3-4b"))


# model key -> (vLLM web function, served model name)
MODELS = {"codescout4b": (serve, SERVED), "qwen4b": (serve_qwen4b, "qwen3-4b")}


@app.function(image=harness_image, volumes={"/repos": repos_vol}, timeout=3 * 3600, cpu=4)
def mirror_repos():
    for r in REPOS:
        dest = Path(f"/repos/{r.replace('/', '__')}.git")
        if not dest.exists():
            subprocess.run(["git", "clone", "-q", "--bare", f"https://github.com/{r}.git", str(dest)], check=True)
            repos_vol.commit()
            print("mirrored", r)


def _wait_ready(url: str, timeout: int = 30 * 60):
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=30) as r:
                if r.status == 200:
                    print(f"vLLM ready after {time.time() - t0:.0f}s")
                    return
        except Exception:
            time.sleep(15)
    raise TimeoutError("vLLM server did not come up")


@app.function(image=harness_image, volumes={"/repos": repos_vol, "/runs": runs_vol},
              cpu=16, memory=32768, timeout=3600)  # bounds a hung shard; relaunching resumes it
def run_eval(bench: str, tag: str, n: int, workers: int, max_iterations: int = 15,
             ids: list[str] | None = None, shard: str = "", component: str = "", model: str = "codescout4b"):
    """One harness process. With `ids`, runs only those instances, writing under /runs/<tag>/<shard>/.
    `component` selects a Part C component (live/cs593_components.py); "" = baseline. `model` is a MODELS key."""
    server, served = MODELS[model]
    url = server.get_web_url()
    _wait_ready(url)
    cfg = {"model": f"openai/{served}", "base_url": f"{url}/v1", "api_key": "EMPTY",
           "temperature": 0.7, "top_p": 0.8, "litellm_extra_body": {"top_k": 20},
           "native_tool_calling": True, "caching_prompt": False, "timeout": 300,
           # Released CodeScout-4B Verified responses never exceed 375 tokens; the cap only stops runaway generations.
           "max_output_tokens": 2048}
    Path("/root/llm.json").write_text(json.dumps(cfg))
    out = f"/runs/{tag}/{shard}" if shard else f"/runs/{tag}"
    system_prompt = ("/root/cs593/prompts/system_prompt_recall.j2" if "recall" in component.split("+")
                     else f"{ACS}/prompts/system_prompt_custom_finish_6turns.j2")
    cmd = ["/root/oh-benchmarks/.venv/bin/python", "-m", "benchmarks.agentic_code_search.run_infer",
           "--dataset", DATASETS[bench], "--llm-config-path", "/root/llm.json",
           "--system_prompt_file", system_prompt,
           "--user_prompt_file", f"{ACS}/prompts/file_module_custom_finish.j2",
           "--tools", "terminal", "localization_finish",
           "--max-iterations", str(max_iterations), "--num-workers", str(workers),
           "--output-dir", out, "--n-limit", str(n), "--runtime", "local", "--workspace_base_dir", "/tmp/testbed/"]
    if ids:
        Path("/root/select.txt").write_text("\n".join(ids) + "\n")
        cmd += ["--select", "/root/select.txt"]
    t0 = time.time()
    # rich 14.3.1 (the SDK's console logger) loops forever wrapping some issue texts with zero-width spaces at
    # the default 80 columns (26 Django instances). A wide console only changes the log printout, not the prompt.
    env = {**os.environ, "COLUMNS": "100000", "CS593_COMPONENT": component, "PYTHONPATH": "/root/cs593"}
    try:
        subprocess.run(cmd, cwd="/root/oh-benchmarks", check=True, env=env)
    finally:
        runs_vol.commit()
    print(f"run_eval {tag}/{shard} [{component or 'baseline'}]: {(time.time() - t0) / 60:.1f} min")


def _done_ids(tag: str) -> set[str]:
    done = set()
    for f in Path(f"/runs/{tag}").rglob("output*.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["instance_id"])
    return done


def _bench_ids(bench: str) -> list[str]:
    return subprocess.run(
        ["/root/oh-benchmarks/.venv/bin/python", "-c",
         f"from datasets import load_dataset; print('\\n'.join(load_dataset('{DATASETS[bench]}', split='test')['instance_id']))"],
        capture_output=True, text=True, check=True).stdout.split()


@app.function(image=harness_image, volumes={"/runs": runs_vol}, cpu=1, timeout=24 * 3600)
def run_sharded(bench: str, tag: str, shards: int = 4, workers: int = 16, component: str = "",
                limit: int = -1, model: str = "codescout4b") -> tuple[int, int]:
    """Split the not-yet-done instances of `bench` (first `limit` of them, sorted, if limit > 0) across `shards`
    run_eval containers and wait for all. Returns (done, total) for the instances in scope."""
    ids = sorted(_bench_ids(bench))
    if limit > 0:
        ids = ids[:limit]
    runs_vol.reload()
    todo = sorted(set(ids) - _done_ids(tag))
    print(f"{tag} [{model}, {component or 'baseline'}]: {len(ids)} instances, {len(ids) - len(todo)} done, "
          f"{len(todo)} to run over {shards} shards")
    if todo:
        stamp = time.strftime("%H%M%S")
        parts = [todo[i::shards] for i in range(shards)]
        args = [(bench, tag, -1, workers, 15, p, f"shard{i}_{stamp}", component, model)
                for i, p in enumerate(parts) if p]
        for r in run_eval.starmap(args, return_exceptions=True):
            print("shard result:", r)
        runs_vol.reload()
    done = len(_done_ids(tag) & set(ids))
    print(f"{tag}: {done} / {len(ids)} done")
    return done, len(ids)


# Named queues; each is {bench: [(tag, component[, model]), ...]} and runs as parallel lanes (one per bench).
# model defaults to codescout4b.
QUEUES = {
    # 2026-12-02 overnight: Pro baseline, each component on Verified and Pro; best-of-N = 4 extra baseline
    # samples per benchmark (sample 1 is the baseline run itself).
    "overnight1": {
        "verified": [("codescout4b_verified_retry", "retry"), ("codescout4b_verified_annotate", "annotate"),
                     ("codescout4b_verified_outline", "outline")]
                    + [(f"codescout4b_verified_s{k}", "") for k in (2, 3, 4, 5)],
        "pro": [("codescout4b_pro", ""), ("codescout4b_pro_retry", "retry"),
                ("codescout4b_pro_annotate", "annotate"), ("codescout4b_pro_outline", "outline")]
               + [(f"codescout4b_pro_s{k}", "") for k in (2, 3, 4, 5)],
    },
    # Round 2: 2 more annotate samples (best-of-N on top of annotate) and 3 samples of the recall prompt with
    # annotate on (live/prompts/system_prompt_recall.j2).
    "round2": {
        b: [(f"codescout4b_{b}_annotate_s{k}", "annotate") for k in (2, 3)]
           + [(f"codescout4b_{b}_recall", "annotate+recall")]
           + [(f"codescout4b_{b}_recall_s{k}", "annotate+recall") for k in (2, 3)]
        for b in ("verified", "pro")
    },
    # Generalization: base Qwen3-4B-Instruct-2507 (no RL), 3 baseline samples + 1 annotate per benchmark.
    "qwen4b": {
        b: [(f"qwen4b_{b}", "", "qwen4b"), (f"qwen4b_{b}_s2", "", "qwen4b"), (f"qwen4b_{b}_s3", "", "qwen4b"),
            (f"qwen4b_{b}_annotate", "annotate", "qwen4b")]
        for b in ("verified", "pro")
    },
    # Final ablation: recall prompt without annotate on CodeScout-4B (the "- annotate" row of the full harness),
    # and 2 more annotate runs on base Qwen (annotate + best-of-3 on the base model).
    "final": {
        b: [(f"codescout4b_{b}_recallonly", "recall"), (f"codescout4b_{b}_recallonly_s2", "recall"),
            (f"codescout4b_{b}_recallonly_s3", "recall"),
            (f"qwen4b_{b}_annotate_s2", "annotate", "qwen4b"), (f"qwen4b_{b}_annotate_s3", "annotate", "qwen4b")]
        for b in ("verified", "pro")
    },
}


def _write_status(status: dict):
    runs_vol.reload()
    path = Path("/runs/_queue_status.json")
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur.update(status)
    path.write_text(json.dumps(cur, indent=1))
    runs_vol.commit()


@app.function(image=harness_image, volumes={"/runs": runs_vol}, cpu=1, timeout=24 * 3600)
def run_lane(queue: str, bench: str, shards: int, workers: int, attempts: int = 3):
    """Run QUEUES[queue][bench] in order. Each job is retried (resuming) until complete or `attempts` is used up."""
    for tag, component, *rest in QUEUES[queue][bench]:
        model = rest[0] if rest else "codescout4b"
        for a in range(1, attempts + 1):
            _write_status({tag: {"component": component, "state": f"running (attempt {a})",
                                 "updated": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}})
            try:
                done, total = run_sharded.remote(bench, tag, shards, workers, component, -1, model)
            except Exception as e:  # noqa: BLE001
                print(f"{tag}: attempt {a} raised {e!r}")
                done, total = -1, -1
            if done == total:
                break
        _write_status({tag: {"component": component, "state": f"done {done}/{total}",
                             "updated": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}})


@app.function(image=harness_image, cpu=1, timeout=24 * 3600)
def run_queue(queue: str, shards: int = 8, workers: int = 7):
    """Both lanes in parallel: 2 x 8 x 7 = 112 concurrent episodes, within the account's 10 GPUs x 12 requests.
    Requests beyond available GPUs would queue at Modal; they never overload a GPU."""
    lanes = [(queue, b, shards, workers) for b in QUEUES[queue]]
    for r in run_lane.starmap(lanes, return_exceptions=True):
        print("lane result:", r)


@app.local_entrypoint()
def main(bench: str = "verified", n: int = 10, workers: int = 16, tag: str = ""):
    tag = tag or f"codescout4b_{bench}_{'all' if n < 0 else f'n{n}'}"
    mirror_repos.remote()
    run_eval.remote(bench, tag, n, workers)
    dest = Path(__file__).resolve().parent.parent / "data" / "live"
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["modal", "volume", "get", "--force", "cs593-runs", tag, str(dest)], check=True)
    print(f"downloaded to {dest / tag}")
