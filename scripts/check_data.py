import pandas as pd

df = pd.read_csv("data/nfl_historical_stats.csv")

# NFL regular seasons were 16 games through 2020
# and 17 games beginning in 2021.
df["Expected_Games"] = df["Season"].apply(
    lambda year: 17 if year >= 2021 else 16
)

invalid = df[
    df["Games"] != df["Expected_Games"]
]

print("Total team-season records:", len(df))
print("Records with unexpected game counts:", len(invalid))

if not invalid.empty:
    print(
        invalid[
            ["Season", "Team", "Games", "Expected_Games"]
        ].to_string(index=False)
    )
else:
    print("All team-season game counts match regular-season lengths.")
