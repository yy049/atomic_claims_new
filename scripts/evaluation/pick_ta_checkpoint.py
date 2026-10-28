"""Step 18: the checkpoint of the Trust-Align reproduction's DPO run, by TA's own rule (plan, section 32, 10-28).

    python scripts/evaluation/pick_ta_checkpoint.py outputs_models/dpo-ta-repro

TA's README picks a DPO checkpoint by hand from the validation loss: the minimum before the curve turns
noisy when it lies about halfway in or later, else the next minimum where it looks steadier. Made
mechanical before the run: among the saved checkpoints from half the training on, the one with the
lowest validation loss (TA's test split of Align_Cited_Text_B, every 20 steps); the earlier one on a
tie. Step 14b's rule does not apply here: the reproduction trains on every Align record, our
validation split among them. Reads the run's trainer_state.json and the checkpoint-* folders there, prints
the curve and the pick; the main table's row (trust.rows ta-repro) is then that checkpoint.
"""
import argparse
import glob
import json
import os
import re
import sys


def pick(evals, total, saved):
    """The step TA's rule picks, None without a candidate. `evals`: step -> validation loss;
    `total`: the run's steps; `saved`: the steps with a checkpoint."""
    later = [(evals[step], step) for step in saved if step in evals and 2 * step >= total]
    return min(later)[1] if later else None


def read_run(folder):
    """(step -> eval entry of the log, the run's steps, the steps with a checkpoint) of one training folder."""
    with open(os.path.join(folder, "trainer_state.json"), encoding="utf-8") as f:
        state = json.load(f)
    evals = {entry["step"]: entry for entry in state["log_history"] if "eval_loss" in entry}
    saved = sorted(int(re.search(r"checkpoint-(\d+)$", path)[1])
                   for path in glob.glob(os.path.join(folder, "checkpoint-*")) if re.search(r"checkpoint-\d+$", path))
    return evals, state.get("max_steps") or state["global_step"], saved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", help="the DPO run, e.g. outputs_models/dpo-ta-repro")
    args = parser.parse_args(argv)
    evals, total, saved = read_run(args.folder)
    if not evals or not saved:
        print(f"{args.folder}：trainer_state.json 里没有验证损失，或目录里没有 checkpoint-*。", file=sys.stderr)
        return 1
    print(f"{args.folder}：共 {total} 步，{len(saved)} 个检查点；从第 {(total + 1) // 2} 步起挑验证损失最低的")
    for step in sorted(evals):
        entry = evals[step]
        print(f"  {step:4d}  损失 {entry['eval_loss']:.4f}  奖励准确率 {entry.get('eval_rewards/accuracies', float('nan')):.3f}"
              f"  奖励差 {entry.get('eval_rewards/margins', float('nan')):.3f}" + ("" if step in saved else "  （没存检查点）"))
    missing = [step for step in saved if step not in evals]
    if missing:
        print(f"  没有验证损失、不参与挑的检查点：{missing}")
    chosen = pick({step: entry["eval_loss"] for step, entry in evals.items()}, total, saved)
    if chosen is None:
        print("后一半没有既存了检查点、又有验证损失的步。", file=sys.stderr)
        return 1
    print(f"选中第 {chosen} 步（最后一步是 {max(saved)}）。主表的行：")
    print(f"    ta-repro: {{model: {os.path.join(args.folder, f'checkpoint-{chosen}')}, shot: 0}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
