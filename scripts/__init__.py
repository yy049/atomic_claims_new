"""Command-line tools around the atomic package, by module:

    common/      shell functions the other shell scripts source (conda environment, GPU picking), and the
                 check that the Trust-Align code we run is the pinned commit
    cluster/     stage 1 / stage 2 jobs on the cluster (vLLM + NLI), PBS submission, environment check
    inventory/   what the datasets and data directories hold
    annotation/  blind annotation sheets and their scoring, CSV tables for manual review
    train/       fine-tuning data export, checks before training, SFT and DPO training
    evaluation/  checkpoint selection (step 14b), Trust-Score (step 15), the main tables (step 17)
    dpo/         DPO preference pairs (step 18)

Run them from the repository root (python scripts/<module>/<name>.py); each puts the root on
sys.path, and one imports another as scripts.<module>.<name>.
"""
