"""Live CodeScout eval on Modal: vLLM on one GPU + CodeScout's own eval harness on CPU.

Reproduces the released CodeScout-4B runs (Verified function F1 36.78) with the authors' setup:
  harness   github.com/adityasoni9998/benchmarks @ 7cf83b8 (branch agentic_code_search), OpenHands SDK @ 85ecfd9
  prompts   system_prompt_custom_finish_6turns.j2 + file_module_custom_finish.j2 (matches the released trajectories)
  tools     terminal, localization_finish; --max-iterations 15; no reminder
  sampling  temperature 0.7, top-k 20, top-p 0.8 (paper section 4.2; also the model's generation_config)
  serving   vLLM 0.10.2 (the fork's pin), hermes tool parser, 131072 max context (paper: 132K)

One change to the harness: repos are cloned from bare mirrors in a Modal volume (`git clone --shared
--no-checkout`, then the same `git checkout <base_commit>`) instead of from GitHub per instance. The agent sees
the same tree at the same path pattern (/tmp/testbed/<uuid>/<owner>_<repo>_<instance_id>).

modal run --detach live/modal_app.py --bench verified --n 10    # smoke test on 10 sampled instances
modal run --detach live/modal_app.py --bench verified --n -1    # full run (500)
Outputs land in the `cs593-runs` volume and are downloaded to data/live/<tag>/ when the local client survives;
otherwise: modal volume get cs593-runs <tag> data/live/
"""

import json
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
)


@app.function(image=vllm_image, gpu=GPU, volumes={"/root/.cache/huggingface": hf_cache},
              scaledown_window=10 * 60, timeout=24 * 3600, max_containers=1)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8000, startup_timeout=30 * 60)
def serve():
    subprocess.Popen(
        ["vllm", "serve", MODEL, "--served-model-name", SERVED, "--host", "0.0.0.0", "--port", "8000",
         "--max-model-len", "131072", "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
         "--gpu-memory-utilization", "0.92"])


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
              cpu=16, memory=32768, timeout=24 * 3600)
def run_eval(bench: str, tag: str, n: int, workers: int, max_iterations: int = 15):
    url = serve.get_web_url()
    _wait_ready(url)
    cfg = {"model": f"openai/{SERVED}", "base_url": f"{url}/v1", "api_key": "EMPTY",
           "temperature": 0.7, "top_p": 0.8, "litellm_extra_body": {"top_k": 20},
           "native_tool_calling": True, "caching_prompt": False, "timeout": 900}
    Path("/root/llm.json").write_text(json.dumps(cfg))
    out = f"/runs/{tag}"
    cmd = ["/root/oh-benchmarks/.venv/bin/python", "-m", "benchmarks.agentic_code_search.run_infer",
           "--dataset", DATASETS[bench], "--llm-config-path", "/root/llm.json",
           "--system_prompt_file", f"{ACS}/prompts/system_prompt_custom_finish_6turns.j2",
           "--user_prompt_file", f"{ACS}/prompts/file_module_custom_finish.j2",
           "--tools", "terminal", "localization_finish",
           "--max-iterations", str(max_iterations), "--num-workers", str(workers),
           "--output-dir", out, "--n-limit", str(n), "--runtime", "local", "--workspace_base_dir", "/tmp/testbed/"]
    t0 = time.time()
    try:
        subprocess.run(cmd, cwd="/root/oh-benchmarks", check=True)
    finally:
        runs_vol.commit()
    print(f"run_eval {tag}: {(time.time() - t0) / 60:.1f} min")


@app.local_entrypoint()
def main(bench: str = "verified", n: int = 10, workers: int = 16, tag: str = ""):
    tag = tag or f"codescout4b_{bench}_{'all' if n < 0 else f'n{n}'}"
    mirror_repos.remote()
    run_eval.remote(bench, tag, n, workers)
    dest = Path(__file__).resolve().parent.parent / "data" / "live"
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["modal", "volume", "get", "--force", "cs593-runs", tag, str(dest)], check=True)
    print(f"downloaded to {dest / tag}")
