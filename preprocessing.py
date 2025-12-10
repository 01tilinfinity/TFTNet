import json
import pandas as pd
from sklearn.model_selection import train_test_split


def load_tft_dataset(
    input_file_path: str = "data/challenger_match_infos.json",
    test_size: float = 0.2,
    random_state: int = 42,
):
    with open(input_file_path, "r") as json_file:
        challenger_match_infos = json.load(json_file)

    matches = []
    for match in challenger_match_infos:
        if "info" in match and "participants" in match["info"]:
            for participant in match["info"]["participants"]:
                data = {
                    "placement": participant["placement"],
                    "level": participant["level"],
                    "gold_left": participant["gold_left"],
                    "players_eliminated": participant["players_eliminated"],
                    "total_damage_to_players": participant["total_damage_to_players"],
                    "augments": "|".join(participant["augments"]),
                    "traits": "|".join([trait["name"] for trait in participant["traits"]]),
                }
                matches.append(data)

    df = pd.DataFrame(matches)
    df["win"] = df["placement"] <= 4
    df = df.drop(columns=["placement"])
    df = pd.get_dummies(df, columns=["augments", "traits"], drop_first=True)

    X = df.drop(columns=["win"])
    y = df["win"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print(f'size of x_train,x_test,y_train,y_test: {X_train.shape}, {X_test.shape}, {y_train.shape}, {y_test.shape}')
    return X_train, X_test, y_train, y_test

def main():
    load_tft_dataset()

if __name__ == "__main__":
    main()
