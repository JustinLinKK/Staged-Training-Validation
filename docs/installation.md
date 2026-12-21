# Installation

Install this repository, not the unrelated public PyPI package named `model-preflight`.
Use Python 3.10+ on Linux or WSL2. The package imports as `model_preflight` and installs the
`model-preflight` command. Candidate startup uses a separate CPU worker by default.
Install candidate libraries and stage real resources in the intended execution environment.

```bash
git clone https://github.com/JustinLinKK/Staged-Training-Validation.git
cd Staged-Training-Validation
# Pin the framework-approved commit before production use.
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
model-preflight --version
```

An existing compatible environment can be used instead of creating a virtual environment.
For CPU-only installations, install the CPU PyTorch build before installing the checker:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
```

The checker never downloads candidate dependencies or substitutes datasets during a check.
Install optional candidate dependencies in the interpreter that executes the shared hooks.
For explicit Triton operators install `python -m pip install -e '.[triton]'` on the worker.
To require namespace isolation, set `MODEL_PREFLIGHT_ISOLATION=bubblewrap`, install the
`bubblewrap` package and enable user namespaces. Failed isolation blocks the check.

## Verify the current worker

```bash
python -m pip install numpy  # dependency of this demonstration
python examples/shared_startup/prepare.py --output /tmp/preflight-demo/manifest.json
model-preflight check /tmp/preflight-demo/manifest.json --report /tmp/preflight-demo/report.json
model-preflight check /tmp/preflight-demo/manifest.json --format events
```

The two commands perform independent demonstrations of synchronous and asynchronous interfaces.
Use one interface per real candidate. This example uses synthetic rows solely to verify setup;
it provides no corpus, model-quality or GPU evidence. Regenerate the worker-bound manifest when
changing interpreter or environment.

## Pinning and package distribution

A production requirements file should use an immutable checker commit:

```text
model-preflight @ git+https://github.com/JustinLinKK/Staged-Training-Validation.git@<commit-sha>
```

Build a wheel/source archive with `python -m build`. Install the resulting wheel with pip after
provisioning candidate dependencies. Schemas, profiles and runtime modules are packaged in the
wheel; examples, tests and guides also ship in the source archive. The historical `v0.2.1` tag
remains available for paper reproduction and does not provide the current admission workflow.

Continue with [agent integration](agent-integration.md), [security](security.md) and
[development verification](development.md).
