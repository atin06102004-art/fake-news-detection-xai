"""Creates a SMALL SYNTHETIC demo dataset (True.csv / Fake.csv) so the pipeline can be run
without downloading Kaggle data. It is for smoke-testing only. Results on it mean nothing;
use the real Kaggle dataset for the numbers in the report."""
import os
import random

import pandas as pd

random.seed(0)
os.makedirs("data/raw", exist_ok=True)

real_open = ["WASHINGTON (Reuters) -", "LONDON (Reuters) -", "NEW DELHI (Reuters) -"]
real_body = [
    "The government said on Tuesday that the committee will review the proposed budget next week, officials told reporters.",
    "Lawmakers voted on the bill after a lengthy debate, and a spokesman said the measure would be sent to the senate.",
    "The central bank said it would keep interest rates unchanged, citing stable inflation and steady economic growth.",
    "Officials said the minister will meet counterparts from several countries to discuss trade and security cooperation.",
]
fake_open = ["BREAKING:", "SHOCKING VIDEO:", "You won't believe this!!!"]
fake_body = [
    "The media is hiding the truth from you and they do not want you to see this video of what really happened!!!",
    "Hillary and Obama exposed in huge scandal, share this before it gets deleted by the liberal elites on Twitter!",
    "WOW this is insane, patriots are going crazy after what he just said, like and share if you agree!!!",
    "The mainstream media will never tell you the REAL story, wake up America, the truth is finally out!!!",
]


def make(opens, bodies, n):
    rows = []
    for _ in range(n):
        title = random.choice(opens) + " " + random.choice(bodies).split(",")[0][:60]
        text = " ".join(random.choice(bodies) for _ in range(random.randint(3, 8)))
        rows.append({"title": title, "text": text, "subject": "news", "date": "January 1, 2017"})
    return pd.DataFrame(rows)


make(real_open, real_body, 400).to_csv("data/raw/True.csv", index=False)
make(fake_open, fake_body, 400).to_csv("data/raw/Fake.csv", index=False)
print("Wrote synthetic demo data to data/raw/ (True.csv, Fake.csv)")
