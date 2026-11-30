"""
Generates data/instagram_train.csv - a synthetic, labeled Instagram
account dataset (3,000 rows, balanced) shaped to match the raw columns
`engineer_features_instagram()` in train_model.py expects:

    screen_name, name, description, followers_count, friends_count,
    posts_count, verified, is_private, has_profile_pic, has_url,
    created_at, bot

This mirrors real-account patterns documented in the bot-detection
literature (high following/low followers, sparse bios, missing profile
pictures, recent join dates for fake/bot accounts) but is NOT scraped
real data. Treat it as training/pipeline-development data; validate
final numbers against a real public dataset before reporting results.
"""
import random
import string
import csv
from datetime import datetime, timedelta

random.seed(7)

N_PER_CLASS = 1500

FIRST_NAMES = ["Aarav","Priya","Rohan","Ananya","Vikram","Neha","Arjun","Diya","Karan","Ishita",
               "Aditya","Sneha","Rahul","Pooja","Amit","Kavya","Sanjay","Meera","Varun","Riya",
               "James","Emma","Liam","Olivia","Noah","Ava","Ethan","Sophia","Mason","Isabella"]
LAST_NAMES = ["Sharma","Patel","Kumar","Singh","Nair","Reddy","Iyer","Gupta","Das","Menon",
              "Smith","Johnson","Brown","Taylor","Wilson","Clark","Lewis","Walker","Hall","Young"]

BIO_REAL = [
    "Coffee lover | Traveler", "Photographer | based in the city",
    "Living my best life", "Student", "Foodie | Dog mom",
    "Software engineer", "Fitness enthusiast", "Artist | Dreamer",
    "Wife, mother, entrepreneur", "Music is life", "Just here for the vibes",
    "Blogger", "", "Nature lover | Hiker"
]
BIO_FAKE = [
    "", "Follow for follow", "Check my bio link", "Make money fast",
    "DM for promo", "Click link below", "Get free followers here",
    "Crypto trading tips", "Best deals click now", "Free gift inside"
]

def random_username(is_fake):
    base = random.choice(FIRST_NAMES).lower() + random.choice(LAST_NAMES).lower()
    if is_fake:
        style = random.choice(["digits", "random", "underscore"])
        if style == "digits":
            return base + str(random.randint(1000, 999999))
        elif style == "random":
            return ''.join(random.choices(string.ascii_lowercase, k=4)) + str(random.randint(100, 9999))
        else:
            return base + "_" + str(random.randint(10, 99)) + "_" + str(random.randint(10, 99))
    else:
        if random.random() < 0.3:
            return base + str(random.randint(1, 99))
        return base

def random_date(min_days_ago, max_days_ago):
    days = random.randint(min_days_ago, max_days_ago)
    return (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

def tf(b):
    return "TRUE" if b else "FALSE"

rows = []

# ---- genuine accounts ----
for _ in range(N_PER_CLASS):
    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    name = f"{first} {last}"
    username = random_username(False)
    followers = int(random.lognormvariate(5.5, 1.3))
    following = int(random.lognormvariate(4.8, 0.8))
    posts = int(max(0, random.lognormvariate(3.2, 1.1)))
    bio = random.choice(BIO_REAL)
    has_pic = random.random() < 0.94
    has_url = random.random() < 0.15
    created = random_date(60, 3000)
    verified = random.random() < 0.02
    private = random.random() < 0.45

    rows.append([username, name, bio, followers, following, posts,
                 tf(verified), tf(private), tf(has_pic), tf(has_url), created, 0])

# ---- fake / bot accounts ----
for _ in range(N_PER_CLASS):
    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    name = random.choice([f"{first} {last}", first, f"{first}{random.randint(1,999)}",
                           "User" + str(random.randint(1000, 9999))])
    username = random_username(True)
    pattern = random.choice(["mass_follow", "dormant", "spam_promo"])
    if pattern == "mass_follow":
        following = int(random.lognormvariate(7.0, 0.5))
        followers = int(random.lognormvariate(2.5, 1.0))
        posts = int(max(0, random.lognormvariate(0.8, 1.0)))
    elif pattern == "dormant":
        following = int(random.lognormvariate(3.0, 1.0))
        followers = int(random.lognormvariate(1.5, 1.0))
        posts = 0
    else:
        following = int(random.lognormvariate(4.0, 1.0))
        followers = int(random.lognormvariate(3.5, 1.5))
        posts = int(max(0, random.lognormvariate(1.5, 1.0)))

    bio = random.choice(BIO_FAKE)
    has_pic = random.random() < 0.55
    has_url = random.random() < 0.5
    created = random_date(1, 365)
    verified = False
    private = random.random() < 0.2

    rows.append([username, name, bio, followers, following, posts,
                 tf(verified), tf(private), tf(has_pic), tf(has_url), created, 1])

random.shuffle(rows)

header = ["screen_name", "name", "description", "followers_count", "friends_count",
          "posts_count", "verified", "is_private", "has_profile_pic", "has_url",
          "created_at", "bot"]

with open("data/instagram_train.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows)

print(f"Wrote {len(rows)} rows to data/instagram_train.csv")
