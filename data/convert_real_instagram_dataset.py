"""
Fast-path converter: maps the REAL Instagram dataset
(krpurba/fakeauthentic-user-instagram, user_fake_authentic_2class.csv -
65,326 real, human-labeled Instagram accounts) into the raw column schema
`engineer_features_instagram()` in train_model.py expects:

    screen_name, name, description, followers_count, friends_count,
    posts_count, verified, is_private, has_profile_pic, has_url,
    created_at, bot

Source columns (Purba et al., "Classification of Instagram fake users
using supervised machine learning algorithms", IJECE 2020):
    pos  - number of posts            -> posts_count
    flw  - number of followers        -> followers_count
    flg  - number of following        -> friends_count
    bl   - bio length (chars)         -> used to build a placeholder
                                          description of the SAME length,
                                          so desc_len/has_description carry
                                          real signal even without real text
    pic  - has profile picture (0/1)  -> has_profile_pic
    lin  - has external link (0/1)    -> has_url
    class ('f'=fake, 'r'=real)        -> bot (1/0)

Columns this real dataset does NOT provide, and what happens to them
(fast-path choice - see conversation):
    verified       - not collected by Purba et al. -> defaulted FALSE for
                      every row (feature becomes constant/uninformative)
    is_private     - not collected                 -> defaulted FALSE
    created_at     - not collected                 -> defaulted to a single
                      constant date for every row, so account_age_days ends
                      up constant too and posts_per_day collapses to being
                      directly proportional to posts_count (still real
                      signal, just not independently informative)
    screen_name/name - no real usernames in this anonymized dataset -> a
                      constant placeholder is used for every row, so all
                      username/name-derived identity features
                      (screen_name_len, digit_ratio, bot_word flags,
                      numeric-suffix flag, name_len) become constant across
                      the dataset, i.e. carry NO signal. This is an honest
                      trade-off of the fast-path: the model will lean more
                      heavily on the (real) follower/following/posts/pic/
                      url/bio-length features than it did on the synthetic
                      set, and identity-pattern features are inert here.

This drops 11 of Purba's 17 real columns (cl, cz, ni, erl, erc, lt, hc,
pr, fo, cs, pi) that have NO equivalent field in the existing schema -
see README for the "full path" alternative that would use them.

SUBSAMPLING: the full dataset is 65,326 rows. train_model.py's k-NN
similarity-graph step computes networkx closeness_centrality over every
TRAINING row, which scales roughly quadratically (~90s at 10k nodes,
which is already ~5-10 minutes+ at 52k nodes for the full set's 80% train
split) - impractical for interactive retraining. We subsample to a
balanced N_PER_CLASS*2 rows (still real, still far above the 3,000-row
synthetic baseline) so training stays fast. Raise N_PER_CLASS if you have
time to let training run longer, or see the README for scaling notes.
"""
import pandas as pd

SRC = "user_fake_authentic_2class.csv"
DST = "instagram_train.csv"
SEED = 42
N_PER_CLASS = 5000  # -> 10,000 rows total, balanced. Full set has 32,460/32,866.

CONST_CREATED_AT = "2022-01-01"  # placeholder, same for every row (see docstring)
CONST_SCREEN_NAME = "user"       # placeholder, same for every row
CONST_NAME = "User"              # placeholder, same for every row


def main():
    df = pd.read_csv(SRC)
    df.columns = [c.strip() for c in df.columns]

    fake = df[df["class"] == "f"].sample(n=N_PER_CLASS, random_state=SEED)
    real = df[df["class"] == "r"].sample(n=N_PER_CLASS, random_state=SEED)
    df = pd.concat([fake, real]).sample(frac=1, random_state=SEED).reset_index(drop=True)

    out = pd.DataFrame(index=df.index)
    out["screen_name"] = CONST_SCREEN_NAME
    out["name"] = CONST_NAME
    # Preserve real bio-length signal without inventing real bio text:
    out["description"] = df["bl"].fillna(0).astype(int).apply(lambda n: "x" * max(n, 0))
    out["followers_count"] = pd.to_numeric(df["flw"], errors="coerce").fillna(0).astype(int)
    out["friends_count"] = pd.to_numeric(df["flg"], errors="coerce").fillna(0).astype(int)
    out["posts_count"] = pd.to_numeric(df["pos"], errors="coerce").fillna(0).astype(int)
    out["verified"] = "FALSE"
    out["is_private"] = "FALSE"
    out["has_profile_pic"] = df["pic"].apply(lambda v: "TRUE" if v == 1 else "FALSE")
    out["has_url"] = df["lin"].apply(lambda v: "TRUE" if v == 1 else "FALSE")
    out["created_at"] = CONST_CREATED_AT
    out["bot"] = df["class"].map({"f": 1, "r": 0})

    before = len(out)
    out = out.dropna(subset=["bot"])
    out["bot"] = out["bot"].astype(int)
    dropped = before - len(out)

    out.to_csv(DST, index=False)
    print(f"Wrote {len(out)} rows to {DST} (dropped {dropped} rows with unmapped class label)")
    print(out["bot"].value_counts())


if __name__ == "__main__":
    main()
