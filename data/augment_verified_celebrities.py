"""
Generates data/instagram_verified_augment.csv - a SMALL, SYNTHETIC (not
scraped) set of realistic verified/celebrity-scale genuine accounts, and
merges it into data/instagram_train.csv.

--- Why this exists ---
The real Purba et al. dataset (data/user_fake_authentic_2class.csv) that
data/convert_real_instagram_dataset.py samples from tops out at real but
modest follower counts (our 10,000-row training sample's max is 730,700
followers) and has NO verified-status field at all (defaulted to False for
every row - see convert_real_instagram_dataset.py's docstring). That means
the trained model has:
  1. Never seen an account anywhere near celebrity/brand scale (tens of
     millions to hundreds of millions of followers), so it extrapolates
     unpredictably (near-coin-flip probabilities) for real accounts at
     that scale.
  2. Learned ZERO weight on `verified`, since it was constant across all
     10,000 training rows - so it can't use the one signal that would
     normally most strongly indicate "genuine" for a famous account.

This script patches BOTH gaps at once with clearly-labeled synthetic data:
realistic verified-celebrity-shaped accounts (huge followers, low
following, complete profile, verified=True) spanning the actual range
real accounts like this occupy - NOT specific real named individuals'
real statistics (which aren't reliably known/verifiable here), just the
realistic SHAPE of that account archetype, at the follower scale
real celebrity/brand accounts actually reach.

State plainly in your report: this is a targeted synthetic patch for a
specific known blind spot, not additional real scraped data. It sits
alongside, not instead of, the real 10,000-row Purba-derived dataset.
"""
import random
import csv
from datetime import datetime, timedelta

random.seed(11)

N_AUGMENT = 300  # small on purpose - a patch, not a rebalancing of the dataset

CONST_SCREEN_NAME = "user"  # consistent with convert_real_instagram_dataset.py -
CONST_NAME = "User"         # identity features are already inert dataset-wide


def random_date(min_days_ago, max_days_ago):
    days = random.randint(min_days_ago, max_days_ago)
    return (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")


def tf(b):
    return "TRUE" if b else "FALSE"


def main():
    rows = []
    for _ in range(N_AUGMENT):
        # log-uniform across the real range verified celebrity/brand accounts
        # occupy: from "verified micro-celebrity" up past Ronaldo-scale.
        followers = int(10 ** random.uniform(4.7, 9.0))       # ~50K to ~1B
        following = int(10 ** random.uniform(1.3, 3.9))       # ~20 to ~8,000
        posts = int(10 ** random.uniform(2.0, 4.2))           # ~100 to ~16,000
        bio_len = random.randint(10, 90)                      # short real bio, real length only

        has_url = random.random() < 0.85
        # established accounts - Instagram launched Oct 2010
        created = random_date(365 * 2, 365 * 14)

        rows.append([
            CONST_SCREEN_NAME, CONST_NAME, "x" * bio_len,
            followers, following, posts,
            tf(True),   # verified
            tf(False),  # is_private
            tf(True),   # has_profile_pic
            tf(has_url),
            created,
            0,  # bot label: genuine
        ])

    header = ["screen_name", "name", "description", "followers_count", "friends_count",
              "posts_count", "verified", "is_private", "has_profile_pic", "has_url",
              "created_at", "bot"]

    with open("instagram_verified_augment.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"Wrote {len(rows)} synthetic verified-celebrity rows to instagram_verified_augment.csv")

    # Merge into the real dataset
    import pandas as pd
    real = pd.read_csv("instagram_train.csv")
    augment = pd.DataFrame(rows, columns=header)
    combined = pd.concat([real, augment], ignore_index=True)
    combined = combined.sample(frac=1, random_state=11).reset_index(drop=True)  # shuffle
    combined.to_csv("instagram_train.csv", index=False)
    print(f"Merged into instagram_train.csv: {len(real)} real + {len(augment)} synthetic-augment "
          f"= {len(combined)} total rows")
    print(combined["bot"].value_counts())
    print(f"New max followers_count: {combined['followers_count'].max():,}")
    print(f"New verified value counts:\n{combined['verified'].value_counts()}")


if __name__ == "__main__":
    main()
