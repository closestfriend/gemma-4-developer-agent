#!/usr/bin/env python3
"""Push a generated notebook to Kaggle, where it runs top to bottom (Save & Run All).

Why this exists instead of `kaggle kernels push` (checked against CLI 1.8.2):

* The CLI rejects the model source string Kaggle's own metadata uses
  (`owner/model/framework/variation/version`); it only accepts `owner/model`.
* The CLI never sends `machine_shape`, so a run would land on the default GPU rather
  than the L4 machine the official notebook uses.

This builds the same `ApiSaveKernelRequest` the CLI builds, from the official SDK, with
those two fields passed through. Inputs, docker image and machine shape are read from
evidence/official-kernel-metadata.json so they are the official notebook's, not retyped.
Delete this script once the CLI handles both.

A push spends GPU quota. Use --dry-run to see the request without sending it.

Usage:
    python3 scripts/push_notebook.py notebook/gemma4-dev-smoke.ipynb \
        --title "Gemma4 Dev Smoke" --timeout 3600
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFICIAL_METADATA = os.path.join(ROOT, "evidence", "official-kernel-metadata.json")

# CLI 1.8.2 crashes on import when it finds ~/.kaggle/access_token without this variable:
# it deletes KAGGLE_API_TOKEN after authenticating, whether or not it was set. Pointing
# the variable at the file is a form the SDK supports, and keeps the token out of argv.
_TOKEN_FILE = os.path.expanduser("~/.kaggle/access_token")
if "KAGGLE_API_TOKEN" not in os.environ and os.path.exists(_TOKEN_FILE):
    os.environ["KAGGLE_API_TOKEN"] = _TOKEN_FILE


def notebook_text(path: str) -> str:
    """The notebook as the server expects it: no outputs, each source a single string."""
    with open(path, encoding="utf-8") as fh:
        nb = json.load(fh)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
        if isinstance(cell.get("source"), list):
            cell["source"] = "".join(cell["source"])
    return json.dumps(nb)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("notebook", help="path to a generated .ipynb")
    ap.add_argument("--title", required=True, help='Kaggle title, e.g. "Gemma4 Dev Smoke"')
    ap.add_argument("--timeout", type=int, required=True,
                    help="hard cap on the session in seconds, so a hang cannot drain quota")
    ap.add_argument("--cpu", action="store_true",
                    help="no GPU (e.g. the gold-patch control); same image, inputs and offline setting")
    ap.add_argument("--metadata", default=OFFICIAL_METADATA,
                    help="Kaggle kernel metadata supplying inputs, image and accelerator profile")
    ap.add_argument("--dry-run", action="store_true", help="print the request and stop")
    args = ap.parse_args()

    with open(args.metadata, encoding="utf-8") as fh:
        official = json.load(fh)

    from kaggle import api
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest

    owner = api.config_values[api.CONFIG_NAME_USER]
    slug = re.sub(r"[^a-z0-9]+", "-", args.title.lower()).strip("-")

    request = ApiSaveKernelRequest()
    request.slug = f"{owner}/{slug}"
    request.new_title = args.title
    request.text = notebook_text(args.notebook)
    request.language = "python"
    request.kernel_type = "notebook"
    request.is_private = True
    request.enable_gpu = not args.cpu
    request.enable_tpu = False
    request.enable_internet = False
    request.competition_data_sources = official["competition_sources"]
    request.dataset_data_sources = official["dataset_sources"]
    request.model_data_sources = official["model_sources"]
    request.kernel_data_sources = []
    request.category_ids = official["keywords"]
    request.docker_image = official["docker_image"]
    if not args.cpu:
        request.machine_shape = official["machine_shape"]
    request.session_timeout_seconds = args.timeout

    print(f"kernel   : {request.slug}  (private, GPU {'off' if args.cpu else 'on'}, internet off)")
    print(f"notebook : {os.path.relpath(args.notebook, ROOT)}  ({len(request.text):,} chars)")
    print(f"inputs   : {official['competition_sources']} {official['dataset_sources']} {official['model_sources']}")
    print(f"machine  : {'default CPU' if args.cpu else request.machine_shape}   image: ...{request.docker_image[-12:]}")
    print(f"timeout  : {args.timeout}s")
    if args.dry_run:
        print("dry run: nothing sent.")
        return 0

    with api.build_kaggle_client() as kaggle:
        response = kaggle.kernels.kernels_api_client.save_kernel(request)
    for field in ("ref", "url", "version_number", "error", "invalid_tags",
                  "invalid_dataset_sources", "invalid_competition_sources",
                  "invalid_kernel_sources", "invalid_model_sources"):
        value = getattr(response, field, None)
        if value:
            print(f"{field:28s}: {value}")
    return 1 if getattr(response, "error", None) else 0


if __name__ == "__main__":
    sys.exit(main())
