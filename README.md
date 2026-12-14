# Modal jobs for Nemotron 3.5 Lightning on Halo

These are the Modal scripts behind my Halo Competition entry, [Training Nemotron 3.5 Lightning 4.26x faster on Halo](https://huggingface.co/spaces/LarrisX/halo-nemotron-lightning). The code being measured is on the public fork, [Profilist/halo, branch opt-nemotron](https://github.com/Profilist/halo/tree/opt-nemotron).

Every GPU number in the writeup came from these jobs: the final scored run, the ablations, the B200 and H100 checks, and the cold-start check. They all run Halo's public 1.3.0 images (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` and `hopper-1.3.0`), which is the same environment the judges rerun in.

The scripts are kept as they ran, which is why paths still point at the cloud computers and the `halo-runs` volume they were launched from. They're a record of what ran, not a packaged library.

## Usage

From Dec 1 to Dec 13, 2026, the workspace's Halo apps billed **$2,174**, from `modal billing report`:

| Resource | Billed |
|---|---|
| B200 | $1,656 |
| H100 | $40 |
| CPU | $291 |
| Memory | $188 |

That's across 363 apps, including the early profiles and research rounds not listed below.

## The jobs

| Folder | What it ran | GPUs | Launches | Billed |
|---|---|---|---|---|
| [final-run/](final-run/) | The scored result: `relaxed_repeats.py preview run` of ced0053d against the base db5cca3f, 1 repeat a side over 11 points (Dec 11) | 8x B200 | 51 (22 measured, 2 warm-ups, 27 largest-batch probes) | $158.18 |
| [ablations-dec13/](ablations-dec13/) | One switch off at a time on the submitted commit, with head launches before and after each point's arms (Dec 13) | 8x B200 | 25 | $71.18 |
| [run2-run3/](run2-run3/) | The big pre-freeze sweeps: head, base, knobs and one unmerged branch per arm, interleaved in one container (Dec 8–9) | 8x B200 | 114 + 65 | ~$282 + ~$286 |
| [b200-check/](b200-check/) | The cleanup branch against the pre-cleanup candidate, plus 2-GPU tests (Dec 10) | 8x B200, 2x B200 | 22 | $65.50 |
| [h100-check/](h100-check/) | The frozen training code against the base on Hopper (Dec 10) | 8x H100 | 13 | $34.87 |
| [cold-start/](cold-start/) | Launches of the submitted commit with every compile cache empty, each in a fresh container, then a warm repeat in the same container, plus the DeepEP precompile GPU test (Dec 11). The base and "before" arms hung on a harness bug (socket paths on the volume), so only the submitted commit was measured | 8x B200, 2x B200 | 4 + test | $64.28 |
| [cpu-jobs/](cpu-jobs/) | CPU-only runs of Halo's test suite in its image, and the Dec 10 three-repeat plan for the final run (`final_modal.py`), replaced when the organizers allowed 1 repeat | CPU | – | – |
| [first-profiles/](first-profiles/) | Caching the weights and data on the volume, a single-Mamba-block bench, the first base profile (per-block share of step time), and the first 8-GPU base-against-head check (Dec 1–4) | 8x B200, 1x B200 | – | – |

## How the jobs are built

Most of these files exist to keep long 8-GPU jobs safe and cheap to restart:

- **Calls outlive the laptop.** Each job is deployed and then spawned (`launch.py`). `modal run --detach` dies with its launching client, so these jobs don't use it. A watcher (`watch.py`, `chain.sh`) polls the call and the app's bill, and stops the app before the bill passes the cap.
- **Measured from a clean checkout.** The code ships into the container as a git bundle (`make_bundle.sh`) and is cloned fresh. The job refuses to start if the tree is dirty, if HEAD isn't the frozen commit, or if the benchmark kit differs from the base's.
- **Nothing lost on a restart.** Every launch writes its recording to the volume and commits it straight away, with one line per launch in `summary.jsonl`. A restarted call resumes after the launches that already finished. The time budget lives in `budget.json`, so all attempts share it and a restart can't spend the cap twice. I added this after run3, where Modal restarted the call and each attempt got its own timeout.
- **One cache for everyone.** The model weights, the reference data, and the Triton, DeepEP and quack caches live on the `halo-runs` volume. Containers don't re-download 60 GB or recompile at every launch, except in the cold-start check, which points every cache at an empty directory on purpose.
- **Settings go into the image.** The container re-imports the script, so values set on the client, like tags and caps, are baked into the image's environment. Otherwise they silently fall back to the defaults.

The final run's script is the competition branch's `competition/relaxed_repeats.py`, saved outside the checkout. `final-run/relaxed_repeats.commit` and `.sha256` pin the exact copy; the file itself is in [whitecircle/halo](https://github.com/whitecircle/halo/tree/competition).

## Other platforms

NVIDIA Brev ran an earlier 8x H100 check on Dec 8 through Brev's own CLI, not these scripts. The writeup's Platforms used section has the full list.

## License

Apache-2.0, as the competition's terms give for code that's separate from Halo.
