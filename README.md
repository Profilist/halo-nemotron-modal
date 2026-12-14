<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/halo-dark.png">
    <img src="assets/halo-light.png" height="44" alt="Halo">
  </picture>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/modal-dark.svg">
    <img src="assets/modal-light.svg" height="40" alt="Modal">
  </picture>
</p>

<h1 align="center">Modal jobs for Nemotron on Halo</h1>

<p align="center">
  The Modal jobs behind <a href="https://huggingface.co/spaces/LarrisX/halo-nemotron-lightning">Training Nemotron 3.5 Lightning 4.26x faster on Halo</a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/LarrisX/halo-nemotron-lightning"><strong>Writeup</strong></a> ·
  <a href="https://github.com/Profilist/halo/tree/opt-nemotron"><strong>Code</strong></a> ·
  <a href="https://huggingface.co/datasets/LarrisX/halo-nemotron-trajectories"><strong>Trajectories</strong></a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/LarrisX/halo-nemotron-lightning">
    <img src="assets/writeup.png" width="720" alt="The writeup's front page">
  </a>
</p>

For the Halo Competition, I made NVIDIA's Nemotron 3.5 Lightning train 4.26x faster on Halo, from 8,996 to 38,326 tokens/s per GPU on 8x B200. Every GPU number in the writeup came from one of the jobs in this repo, run on Modal with Halo's own public 1.3.0 images, the same environment the judges rerun in.

## Usage

From Dec 1 to 13, the Halo work billed $2,174 on Modal across 363 apps:

| Resource | Billed |
|---|---|
| B200 | $1,656 |
| H100 | $40 |
| CPU | $291 |
| Memory | $188 |

## Jobs

| Job | What it ran | GPUs | Launches | Billed |
|---|---|---|---|---|
| [final-run](final-run/) | The scored result, the base against my commit, 1 launch a side over 11 points | 8x B200 | 51 | $158 |
| [ablations-dec13](ablations-dec13/) | Each optimization switched off one at a time on the submitted commit | 8x B200 | 25 | $71 |
| [run2-run3](run2-run3/) | The two big sweeps before the freeze, every candidate branch against the base | 8x B200 | 114 + 65 | ~$568 |
| [b200-check](b200-check/) | The cleaned-up branch against the one before it, plus 2-GPU tests | 8x B200 | 22 | $66 |
| [h100-check](h100-check/) | The same training code against the base on Hopper | 8x H100 | 13 | $35 |
| [cold-start](cold-start/) | Launches with every compile cache empty, each in a fresh container | 8x B200 | 4 | $64 |
| [cpu-jobs](cpu-jobs/) | Halo's CPU test suite in its own image | CPU | – | – |
| [first-profiles](first-profiles/) | Caching the weights and data, the first Mamba-2 bench and base profile | 8x B200 | – | – |

The final run's 51 launches are 22 measured, 2 warm-ups, and 27 probes for the base's largest batch at each length.

## How a job runs

Most jobs are a detached Modal function that runs a queue of benchmark launches in one 8-GPU container, up to 114 of them for run2. That skips a fresh container start for every launch and keeps the compile caches warm.

- `launch.py` deploys the app and spawns the call, so it keeps running after my laptop closes
- the code goes in as a git bundle and is cloned fresh, and the job refuses to start if the tree is dirty or the benchmark kit differs from the base's
- every launch saves to a shared Volume as soon as it finishes, so a restarted call picks up after the last finished launch
- the time budget is shared by every attempt, so a restart can't spend it twice (run3 taught me this one)
- [`watch.py`](final-run/watch.py) reads the app's bill while it runs and stops it before it goes over the cap

The weights, the reference data and the Triton, DeepEP and quack caches all live on that same Volume, except in the cold-start job, which points every cache at an empty folder on purpose.

## Notes

The scripts are kept as they ran, so paths still point at the cloud computers and the `halo-runs` Volume they were launched from. The final run used the competition branch's `relaxed_repeats.py`, pinned by commit and sha256 in [final-run](final-run/). NVIDIA Brev ran an earlier 8x H100 check through its own CLI, not these scripts.

## License

Apache-2.0
