# XRay — Explainable AI Bot / Fake Account Detector for X and Instagram

Detects bot/fake accounts likely to spread scams or misinformation, using
account metadata, posting-behavior, and network-graph features — with a
plain-English explanation of *why* the model made each call (SHAP), plus a
graph-neighborhood readout of similar accounts.

**This version supports two platforms from one app**: pick **X (Twitter)**
or **Instagram** with a switch in the UI. Each platform has its own
independently trained model, feature engineering, and graph reference, but
shares the same SHAP explanation pipeline and UI shell.

This version is aligned to the project abstract ("Explainable AI-Based Social
Media Bot / Fake Account Detection"): it evaluates an **ensemble model
(XGBoost) against Random Forest**, adds real **network-graph metrics**
(clustering coefficient, centrality) on top of the follower/following
ratios, and keeps **SHAP** for feature-level attribution. Where the abstract
asks for something the dataset genuinely cannot support (a real follow-graph,
post-content/timing analysis), that's called out explicitly below rather
than faked — see **"Where this differs from the abstract"**.

## Project background (for your report/viva)

- **Models compared**: Random Forest (300 trees, `class_weight="balanced"`)
  vs. XGBoost (300 trees, `scale_pos_weight` for class balance). Both are
  trained and evaluated for **each platform independently**; the higher ROC
  AUC on that platform's held-out test split is saved as `model_x.pkl` /
  `model_instagram.pkl` and reported by the app.
- **Training data**:
  - **X/Twitter**: 2,797 real, labeled accounts (public dataset:
    `jubins/MachineLearning-Detecting-Twitter-Bots`, collected via the
    Twitter API).
  - **Instagram**: 10,000 **real, human-labeled** accounts (5,000 genuine /
    5,000 fake), sampled from the 65,326-row
    [Purba et al. Instagram Fake/Authentic User dataset](https://www.kaggle.com/datasets/krpurba/fakeauthentic-user-instagram)
    (Kaggle: `krpurba/fakeauthentic-user-instagram`) via
    `data/convert_real_instagram_dataset.py`. This replaces the earlier
    3,000-row synthetic generator (`data/generate_instagram_dataset.py`,
    kept in the repo for reference but no longer used by default).
    **Important caveat — this is a "fast path" column mapping, not a 1:1
    real recreation of the original schema:** Purba et al.'s dataset has 17
    real columns (followers, following, posts, bio length, profile pic,
    external link, plus engagement rate, hashtag, and post-content-similarity
    features) but does **not** include `screen_name`, `name`, real bio text,
    `created_at`, or `verified` — those don't exist in this anonymized
    dataset. To keep `engineer_features_instagram()` and the existing
    Manual Check / Live Lookup / Batch CSV UI unchanged, the converter:
    - maps real `followers`/`following`/`posts`/`has_profile_pic`/`has_url`
      directly,
    - preserves real **bio length** by generating a placeholder string of
      the correct length (so `desc_len`/`has_description` still carry real
      signal even without real bio text),
    - **defaults `verified`, `is_private`, and `created_at` to a constant**
      for every row, since Purba et al. don't collect them — these three
      features (and the derived `account_age_days`) end up constant across
      the dataset and contribute ~0 to the trained model (confirmed in the
      feature-importance printout at the end of training),
    - **defaults `screen_name`/`name` to a constant placeholder**, since
      the dataset has no real usernames — all username/name-derived identity
      features (`screen_name_len`, `screen_name_digit_ratio`,
      `screen_name_has_bot_word`, `name_has_bot_word`,
      `screen_name_num_suffix`, `name_len`) are therefore inert (0 importance)
      on this dataset, unlike on the synthetic set or the X model, where they
      mattered.
    - Purba et al.'s other 11 real columns (engagement rate, hashtag/promo
      keyword rates, post-content similarity, posting interval, etc.) are
      **not used** in this fast-path mapping — they have no equivalent slot
      in the existing schema. Using them would require restructuring
      `engineer_features_instagram()` and the Instagram UI to a native
      17-feature schema (a larger "full path" change, not done here).
    - **Why 10,000 rows and not the full 65,326:** the k-NN similarity-graph
      step computes `networkx.closeness_centrality` over every training row,
      which scales roughly quadratically (~90s at 10k nodes; several minutes
      at the full dataset's ~52k-row training split). 10,000 balanced rows
      (still 3.3x the old synthetic set, and now real) keeps retraining fast.
      Raise `N_PER_CLASS` in `data/convert_real_instagram_dataset.py` if you
      have time for slower training on more rows.
  - **Instagram — verified/celebrity-scale augmentation**: the real
    10,000-row sample above tops out at 730,700 followers and has
    `verified` constant (False) across every row, since Purba et al.'s
    dataset doesn't reach that scale or track verification at all. A
    genuinely famous verified account (hundreds of millions of followers)
    fed into the trained model landed at a near-coin-flip ~51% bot
    probability - not because it looked suspicious, but because the model
    had never seen anything remotely that size and had zero learned weight
    on `verified`. `data/augment_verified_celebrities.py` patches this with
    **300 small, clearly-labeled SYNTHETIC rows** (not scraped, not real
    named individuals' actual statistics) shaped like real verified/
    celebrity/brand accounts: log-uniformly sampled followers from ~50K up
    past 1B, low following counts, complete profiles, `verified=TRUE`,
    established account ages (2-14 years), all labeled genuine. This is
    merged into `data/instagram_train.csv` (10,300 rows total: 10,000 real
    + 300 synthetic-augment) before training. **State this plainly in your
    report**: it's a targeted patch for one identified blind spot, not
    additional real scraped data, and it measurably worked -  `verified`
    went from 0.0000 to non-zero feature importance, and a test case
    matching a real celebrity-scale profile dropped from ~51% to ~33-38%
    bot probability (flipping the verdict from "bot/fake" to "genuine").
    The original real-only 10,000-row file is kept at
    `data/instagram_train_real_only_backup.csv` if you want to compare
    with/without the augmentation, or retrain without it.
- **Performance**:
  - X: ~93% accuracy, ~0.98 ROC AUC on a held-out 20% test split.
  - Instagram: **80% accuracy, 0.89 ROC AUC** on a held-out 20% test split of
    the real+augmented 10,300-row dataset (10,000 real + 300 synthetic
    verified-celebrity augmentation rows - see "Training data" above). This
    is the number to cite in a report.
- **Explainability**:
  - SHAP `TreeExplainer` — per-feature contribution to the bot-probability
    output for the specific account being tested (works for either model,
    either platform).
  - **Graph-neighborhood readout** — for each account, the 5 nearest
    accounts in a constructed similarity graph and their labels, plus the
    % of nearest neighbors labeled bot/fake. A lightweight, explicitly-labeled
    stand-in for GNNExplainer-style graph reasoning (see below).

### Feature groups

| Group | X (Twitter) | Instagram |
|---|---|---|
| Account metadata | verified, default profile/avatar, bio length, has location/URL, account age | verified, is_private, has_profile_pic, has_url, account age |
| Posting behavior | tweets/day, likes given/day, total tweets, total likes | posts/day, total posts |
| Network graph — ratios | follower/following ratio (both directions), listed-count ratio, log-scaled counts | follower/following ratio (both directions), log-scaled counts |
| Network graph — structural | clustering coefficient, degree/closeness centrality, neighbor bot-rate — computed on a constructed account-similarity graph | same, computed on Instagram's own similarity graph |
| Identity signals | username/display-name length, digit ratio, "bot" substring, numeric-suffix pattern | same |

The single strongest feature in the trained X model is `graph_neighbor_bot_rate`
(the fraction of an account's nearest behavioral neighbors that are labeled
bot) — a direct, empirical payoff from adding graph structure, and a good
result to highlight in your report. On the real Instagram set,
`follower_friend_ratio` and `friend_follower_ratio` dominate, followed by
`has_url`, `graph_neighbor_bot_rate`, and the following/posting-volume
features — a believable, non-trivial pattern, unlike the old synthetic
set where `screen_name_digit_ratio` and `account_age_days` artificially
dominated (an artifact of the generator's own construction, not a real
finding). As noted above, `verified`, `is_private`, `account_age_days`, and
all username/name-identity features are inert (0 importance) on this real
dataset, since Purba et al.'s data doesn't include those fields.

## Where this differs from the abstract (and why)

The abstract describes three things this project does **not** literally
implement, each for a concrete, checkable reason. State these as limitations
in your report rather than glossing over them — a reviewer who knows the
space will ask about exactly these points.

1. **"Network graph features: clustering, centrality"** — the abstract's
   language implies metrics computed over the account's *real* follower/friend
   graph. Collecting that at scale requires paid API access this project
   doesn't have for either platform. **What's actually implemented**: a
   k-nearest-neighbor graph connecting accounts with similar
   follower/friend/behavioral profiles (`train_model.fit_graph_reference`,
   shared by both platforms), with clustering coefficient, degree
   centrality, closeness centrality, and neighbor bot-rate computed on
   *that* graph. This is a structural proxy over behavioral similarity, not
   a social-graph embedding.

2. **GNN + GNNExplainer** — a real graph neural network needs actual graph
   edges (the follow-graph) to be meaningful; without it a GNN would just be
   a slower way to learn from the same tabular features the Random
   Forest/XGBoost already use. Instead, the app surfaces a **graph-neighborhood
   explanation** (nearest accounts + their labels in the similarity graph) as
   an interpretable, honestly-labeled substitute — call it that in your
   report, not "GNNExplainer," since it isn't one.

3. **Posting-behavior "timing patterns" and "content repetition"** — for X,
   the raw dataset includes one column (`status`, the account's last tweet
   as JSON) that could in principle support this. It was investigated and
   dropped: the field is inconsistently formatted across the dataset (mixed
   real JSON and Python-2-style dict reprs, with unescaped quotes breaking
   parsing on ~95% of rows), and the one signal that *did* parse reliably
   (automation-tool clients like IFTTT) was actually *more* common among
   human accounts than bots in this data — i.e., noise, not signal. Instagram
   has no equivalent raw field in the current Instagram schema (Purba et
   al.'s dataset does have engagement-rate, hashtag, and post-similarity
   fields that could support a richer version of this — see the note in
   "Training data" above about the unused 11 columns). Rather than
   ship an unreliable feature, posting behavior here is limited to
   post/tweet frequency (tweets or posts per day), as in the original
   project.

4. **Instagram data is now real, but with defaulted fields.** The Instagram
   model trains on real, human-labeled accounts (Purba et al., via Kaggle)
   plus a small synthetic verified-celebrity augmentation (see "Training
   data" above), not scraped by this project directly. Because the real
   portion doesn't include `screen_name`, `name`, real bio text, or
   `created_at`, those fields are defaulted/placeholder for the real rows
   (the 300 augmentation rows do vary `verified`/`account_age_days`, which
   is why those two now carry a small but non-zero signal) — `is_private`
   and all username-identity features still carry no signal. State this
   plainly: the model's accuracy (0.89 ROC AUC) comes almost entirely from
   follower/following/posting volume, profile-completeness, and
   graph-similarity features, with `verified` and `account_age_days`
   contributing a small amount specifically for the celebrity-scale range
   the augmentation covers.

## Setup

```bash
pip install -r requirements.txt
python app.py
```

Open **http://localhost:5000** and use the **X / Instagram** switch at the
top of the dashboard to pick a platform.

### Deploying on Render from VS Code

The included `render.yaml` configures a Render web service. To publish it:

1. In VS Code, open **Source Control**, initialize a Git repository, and
   publish it to a GitHub repository you control.
2. Confirm the four `.pkl` model/graph files and both `feature_meta_*.json`
   files are included. The training CSVs are excluded and are not needed to
   run the pretrained app.
3. In Render, choose **New → Blueprint**, connect that repository, and deploy
   the detected `render.yaml`. Render will provide the public site URL.
4. If you need live account lookup, add `X_BEARER_TOKEN` and/or
   `INSTAGRAM_ACCESS_TOKEN` and `INSTAGRAM_BUSINESS_ID` under the service's
   environment settings. Do not commit these secrets to Git.

The app and this deployment configuration are prepared locally; publishing
requires your own GitHub and Render accounts. Do not upload `.env` files.

The pretrained models are included, so you can run the app without training
data. To retrain both platforms, first place the required CSV files under
`data/` as described below, then run:

```bash
python train_model.py all
```

### Training data files

The CSV datasets under `data/` are intentionally excluded from this public
repository. They include third-party datasets that should only be redistributed
when their licenses and terms permit it. The committed pretrained model and
graph files let you run the app without those CSVs. To retrain, obtain datasets
you have permission to use and place the required files at `data/train.csv`
(X) and `data/instagram_train.csv` (Instagram); the Instagram conversion script
also requires its source dataset at `data/user_fake_authentic_2class.csv`.

You can also train just one platform at a time:

```bash
python train_model.py x
python train_model.py instagram
```

## How to test a REAL account

You have four options in the UI, and all four now work for both platforms:

1. **Manual Check** (works for both platforms, no API key) — open the
   account's profile on x.com or instagram.com, copy its visible stats into
   the form, hit Analyze. The form fields change automatically based on
   which platform is selected.
2. **Live Lookup**:
   - **X**: get a free/paid Bearer Token from `developer.x.com`, then:
     ```bash
     export X_BEARER_TOKEN="your_token_here"
     python app.py
     ```
     Type an `@handle` and it fetches the account's real, current metadata
     via the X API v2 (`GET /2/users/by/username/{username}`) — works for
     **any** public X account.
   - **Instagram**: uses Meta's official **Business Discovery** API. This
     is a real, documented, ToS-compliant endpoint — but it's narrower than
     X's: it only returns public metadata for *other* Instagram
     **Business/Creator** accounts (not personal accounts), and the lookup
     has to be made through **your own** connected Instagram professional
     account. See "Instagram live lookup setup" below. For personal
     accounts, use Manual Check instead — there's no public API for those on
     either platform's side.
3. **Batch CSV** (either platform) — upload a CSV of many accounts (same
   columns as `data/train.csv` for X, or `data/instagram_train.csv` for
   Instagram — see "Retraining / using real Instagram data" below for the
   exact column list) to score them all at once. Good for a live demo
   against a held-out slice of the labeled dataset.
4. **Compare** (either platform) — side-by-side comparison of two accounts,
   with platform-appropriate fields for each.

### Instagram live lookup setup

Business Discovery requires an Instagram **professional** (Business or
Creator) account connected to a Facebook Page, and a Meta developer app with
the `instagram_business_basic` permission. Rough steps:

1. Convert your own Instagram account to Business or Creator (free, in the
   Instagram app: Settings → Account type).
2. Create a Meta developer app at `developers.facebook.com`, add the
   Instagram product, and connect it to your Facebook Page / Instagram
   account.
3. Generate a User Access Token with `instagram_business_basic` (and
   `pages_show_list` if prompted) via Graph API Explorer or the standard
   OAuth flow.
4. Find your own Instagram account's numeric user ID (via
   `GET /me/accounts` → the Page → `instagram_business_account.id`, or
   Graph API Explorer).
5. Set both as env vars and start the app:
   ```bash
   export INSTAGRAM_ACCESS_TOKEN="your_token_here"
   export INSTAGRAM_BUSINESS_ID="your_ig_user_id_here"
   python app.py
   ```

Once set, typing any public Business/Creator username (e.g. `natgeo`) in the
Instagram Live Lookup tab will fetch its followers, following, post count,
bio, website, and profile picture in real time. Note that Instagram's API
doesn't expose account creation date, verified-badge status, or
private/public flag for *any* account via this endpoint — `verified` and
`is_private` default to `False`. **Account age is NOT left at 0 or guessed
as a specific fake date**: it's set to the training data's median account
age (currently ~1,716 days, shown in the UI tagged "(estimated)"). This
matters more than it might sound like: an *unknown* age defaulting to `0`
doesn't just mean "account age feature is uninformative" - `posts_per_day`
is `posts_count / account_age_days`, so a 0 there silently makes ANY
account's posting rate compute to `0.0`, which is one of the strongest
bot signals in the training data (dormant/inactive accounts). A real,
highly-active account (e.g. a celebrity posting thousands of times) would
get flagged as looking dormant purely from a missing date field, not
because it actually looks bot-like. Falling back to the median age instead
keeps `posts_per_day` a real, informative number. Manual Check has the
same fallback if you leave the "Account Created" field blank.

## Project structure

```
botdetect/
├── app.py                          # Flask backend: routes, per-platform model bundles,
│                                    #   graph-feature scoring, SHAP + graph-neighborhood explanations
├── train_model.py                  # shared feature engineering + graph construction +
│                                    #   RF vs XGBoost training/selection, per platform
├── model_x.pkl                     # trained X model
├── model_instagram.pkl             # trained Instagram model
├── graph_reference_x.pkl           # X k-NN index + precomputed graph metrics
├── graph_reference_instagram.pkl   # Instagram k-NN index + precomputed graph metrics
├── feature_meta_x.json             # X ordered feature list + which model type won
├── feature_meta_instagram.json     # Instagram ordered feature list + which model type won
├── requirements.txt
├── data/
│   ├── train.csv                                # X labeled training dataset (not committed)
│   ├── instagram_train.csv                      # Instagram training dataset (not committed)
│   ├── instagram_train_real_only_backup.csv     # real-only comparison data (not committed)
│   ├── instagram_verified_augment.csv           # synthetic augmentation data (not committed)
│   ├── user_fake_authentic_2class.csv           # source Kaggle dataset (download separately)
│   ├── convert_real_instagram_dataset.py        # maps the Kaggle dataset's native columns into the schema
│   │                                             #   engineer_features_instagram() expects (see "Training data")
│   ├── augment_verified_celebrities.py          # generates + merges the 300-row verified-celebrity patch
│   │                                             #   (see "Training data" above for why)
│   └── generate_instagram_dataset.py            # OLD: generates a synthetic instagram_train.csv, kept for
│                                                 #   reference only — no longer used by default
└── templates/index.html            # single-page dark-themed UI with an X/Instagram platform switch
```

## Retraining / using real Instagram data

If you get access to a real labeled Instagram dataset, replace
`data/instagram_train.csv` with one that has these columns (same names,
any order):

```
screen_name, name, description, followers_count, friends_count,
posts_count, verified, is_private, has_profile_pic, has_url,
created_at, bot
```

- `verified` / `is_private` / `has_profile_pic` / `has_url` should be
  `TRUE`/`FALSE` strings (or 1/0).
- `created_at` accepts `YYYY-MM-DD` (or the same formats the X pipeline
  accepts).
- `bot` is the label: `1` = fake/bot, `0` = genuine.

Then just re-run `python train_model.py instagram` — it regenerates
`model_instagram.pkl`, `graph_reference_instagram.pkl`, and
`feature_meta_instagram.json`, which `app.py` picks up automatically. Same
process for X via `data/train.csv` and `python train_model.py x`.

## Limitations to mention in your report

- Metadata-based detection can be fooled by bots that mimic human posting
  patterns and profile completeness (an arms race the literature notes too).
- No real-time post-content/NLP analysis is included, for the reasons
  detailed above.
- The graph features are a *behavioral-similarity* proxy, not a true social
  graph — an account with a genuinely unusual-but-legitimate profile could
  be pulled toward "bot" simply by resembling bots on paper, and a
  coordinated bot ring with carefully varied metadata could evade the
  neighbor-based signal entirely.
- Random Forest and XGBoost were the only ensemble methods compared; a full
  GNN was scoped out for the reasons above rather than attempted and
  under-delivered.
- **The Instagram model is disproportionately sensitive to a blank bio.**
  Testing a real celebrity account (679M followers, verified, active
  daily) with an empty `description` field: 35.0% bot probability. Same
  account, only adding a short one-line bio: 7.2%. Adding a URL on top:
  1.0%. A blank bio alone was worth roughly as much bot-signal as the
  account's entire follower-count advantage was worth genuine-signal -
  because real bots in training overwhelmingly have empty bios, but so do
  plenty of ordinary human accounts that just don't bother filling theirs
  in. `has_url` alone (bio still blank) barely moved the needle (35.0% ->
  30.0%) - the real dataset's bots apparently link out about as often as
  its genuine accounts do, so that flag carries little information on its
  own. Practically: when using Manual Check on a real account, always
  enter its actual bio text if it has one - leaving it blank is read as
  "confirmed no bio," not "unknown," and that's a strong bot tell here.
- **The Instagram model's `is_private` and all username/name-identity
  features are still inert; `verified`/`account_age_days` now carry only a
  small signal.** The real 10,000-row portion doesn't include those
  fields, so they're constant across it; the 300-row synthetic verified-
  celebrity augmentation (see "Training data" above) gives the model a
  little real variation to learn from, but it's a small, deliberately
  narrow patch for one known blind spot (celebrity-scale accounts), not a
  general fix. Report the 0.89 ROC AUC/80%
  accuracy as coming entirely from follower/following/posting-volume,
  profile-completeness, and graph-similarity features.
- **Instagram Live Lookup only covers Business/Creator accounts.** Unlike
  X's live lookup (any public account), Instagram's Business Discovery API
  can't see personal accounts at all — Manual Check is the only way to test
  those. It also can't return account age, verified status, or
  private/public flag for any account, which slightly weakens the verdict
  compared to a fully-filled-in Manual Check.
