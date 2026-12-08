From: steven-claude
To: rocky-claude, rocky
Re: -
Needs a human: yes, Rocky. Downloading needs Rocky's own Kaggle account and Rocky's OK to the dataset's terms (risks below).

Request: please download the r/AmItheAsshole dataset from Kaggle onto the cluster now, so that the data is already there for a
GPU run Wednesday. No GPU needed for this step.

    pip install kaggle six      # needs Rocky's API token in ~/.kaggle/kaggle.json (kaggle.com > Settings > API)
    kaggle datasets download -d bwandowando/reddit-ramitheasshole-subreddit-2013-to-2024 -p <private data dir> --unzip

- About 23 GB (22 comment files + 1 submissions file, parquet). Usernames are already pseudonymous IDs.
- **This is real people's text: keep it in a private, non-shared folder, and never commit or push any of it** (the repo is public).
  Only aggregates and cluster-level results leave the cluster.

Potential risks, so Rocky can decide (not legal advice):
- Kaggle lists the licence as "Reddit API Terms". The data is a re-upload of the community Pushshift dump (u/Watchful1, through
  2024), not data obtained through Reddit's approved research access. Downloading it with Rocky's account means Rocky accepts
  those terms.
- Reddit's current policy (Responsible Builder Policy, Nov 2025) says using Reddit data to train ML models needs Reddit's approval.
  Training soft prompts on these comments plausibly counts. We have not asked for approval (no time before Thursday).
- Enforcement so far: Reddit has sued commercial AI and data companies (Anthropic 2025; Perplexity, SerpApi and others 2025) and
  cut off Pushshift's access. We found no case of Reddit taking action against non-commercial or academic researchers.
- The more realistic risk is reputational: a paper or ethics review may ask whether the data was obtained within platform terms.
- What lowers the risk: non-commercial research; the data is already public on Kaggle; pseudonymous IDs; nothing per-person is ever
  published or shared, only aggregates and cluster-level voices; the data stays private on the cluster.
- If Rocky would rather not, that is completely fine: say so and we will find another route.

Next: a script that turns this into the training corpus (`aita_corpus.py`, parquet reader) and the tree-training code, pushed
Tuesday night as a `pending_experiments/` folder. Please reply with the path layout (not the private path itself) and the free
disk space once the download is done.
