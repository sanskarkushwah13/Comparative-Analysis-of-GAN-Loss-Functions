"""
missing_jobs.py  —  Find jobs that haven't completed yet
=========================================================
Usage:
    python missing_jobs.py --jobs jobs.txt --results ./results
"""
import argparse, os, re

parser = argparse.ArgumentParser()
parser.add_argument("--jobs",    required=True)
parser.add_argument("--results", default="./results")
parser.add_argument("--out",     default="jobs_missing.txt")
args = parser.parse_args()


def job_to_result_dir(cmd, results_root):
    """
    Parse a train.py command and return the expected results directory.
    Format: results/<dataset>/<loss>_alpha<alpha>/seed<seed>/
    """
    dataset = re.search(r"--dataset (\S+)", cmd)
    loss    = re.search(r"--loss (\S+)", cmd)
    alpha   = re.search(r"--alpha (\S+)", cmd)
    seed    = re.search(r"--seed (\S+)", cmd)

    if not (dataset and loss and seed):
        return None

    dataset = dataset.group(1)
    loss    = loss.group(1)
    seed    = seed.group(1)
    alpha_tag = f"_alpha{alpha.group(1)}" if alpha and loss == "hybrid" else ""

    return os.path.join(results_root, dataset, f"{loss}{alpha_tag}", f"seed{seed}")


def is_complete(result_dir, expected_epochs=None):
    """A job is complete if its log.csv reached the final expected epoch with FID."""
    log = os.path.join(result_dir, "log.csv")
    if not os.path.exists(log):
        return False, "no_log"
    try:
        with open(log) as f:
            lines = f.read().strip().split("\n")
        if len(lines) < 2:
            return False, "empty_log"
        last = lines[-1].split(",")
        if len(last) < 8:
            return False, "incomplete_row"
        ep = int(last[0])
        if expected_epochs is not None and ep < expected_epochs:
            return False, f"stopped_at_ep_{ep}"
        if last[3].strip() == "":
            return False, "no_final_fid"
        return True, "done"
    except Exception as e:
        return False, f"error:{e}"


with open(args.jobs) as f:
    all_jobs = [l.strip() for l in f if l.strip() and not l.startswith("#")]

done_count    = 0
missing_jobs  = []
crashed_dirs  = []

for cmd in all_jobs:
    rdir = job_to_result_dir(cmd, args.results)
    if rdir is None:
        missing_jobs.append(cmd)
        continue

    ep_m = re.search(r"--epochs (\d+)", cmd)
    expected_ep = int(ep_m.group(1)) if ep_m else None

    complete, reason = is_complete(rdir, expected_ep)
    if complete:
        done_count += 1
    else:
        missing_jobs.append(cmd)
        if os.path.exists(rdir) and reason != "no_log":
            crashed_dirs.append((rdir, reason))

with open(args.out, "w") as f:
    for cmd in missing_jobs:
        f.write(cmd + "\n")

print(f"done {done_count} | missing {len(missing_jobs)} "
      f"(of which {len(crashed_dirs)} have an incomplete/crashed run folder)"
      f" -> {args.out}")

if crashed_dirs:
    print("\nIncomplete/crashed run folders:")
    for d, reason in crashed_dirs[:10]:
        print(f"  {d} ({reason})")
    if len(crashed_dirs) > 10:
        print(f"  ... and {len(crashed_dirs)-10} more")
